"""Open-loop path coverage vs. the number of obstacles K (Sec. 7.2.2).

For K single-mode obstacles placed in a slalom along the start-goal diagonal, the regions are calibrated with four
strategies (naive, joint, Bonferroni per obstacle, Bonferroni per obstacle and timestep `bonferroni_kt`), a trajectory
is planned against the forward-propagated tubes (Sec. 5.4.3), and the fraction of N_REALIZATIONS fresh realizations
that the fixed trajectory avoids is measured. Test realizations start at the nominal pose the tube is anchored at;
only the process noise is random. Infeasible trials are counted separately.

Every finished (K, trial) is appended to a checkpoint; seeds depend only on (K, trial), so runs can be resumed and
split into array tasks (`cluster/run_expB_nominal_array.sh`). Results go to `outputs/path_coverage_experiment_nominal/`.

    python -m examples.toy_example.run_path_coverage_experiment --validate
    python -m examples.toy_example.run_path_coverage_experiment --resume
    python -m examples.toy_example.run_path_coverage_experiment --k 8 --block 3 --n-blocks 10   # one array task
    python -m examples.toy_example.run_path_coverage_experiment --merge    # results + figures after all tasks
    python -m examples.toy_example.run_path_coverage_experiment --replot
    python -m examples.toy_example.run_path_coverage_experiment --from-log slurm-<jobid>.out
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from conformal_region_designer.clustering import MeanShiftClustering
from conformal_region_designer.utils import conformalized_quantile

from conformal_gcs.config import CalibrationConfig, Mode, ScenarioConfig
from conformal_gcs.conformal.calibration import TimeSeriesCalibrator
from conformal_gcs.conformal.interval_calibration import fit_interval_beta, pooled_score, raw_timestep_scores
from conformal_gcs.conformal.pipeline import _finish_pipeline_forward_only, _fit_predictor_and_calibrator
from conformal_gcs.conformal.spacetime_obstacle import SpacetimeSlab
from conformal_gcs.planning.gcs_backend import AugmentedGCSPlanner, PlannedTrajectory, placeholder_straight_line
from conformal_gcs.trajectory_generator import _simulate_one
from conformal_gcs.visualization import palette as pal
from conformal_gcs.visualization.coverage_plots import plot_path_coverage_vs_k
from conformal_gcs.visualization.labels import example_title
from conformal_gcs.visualization.spacetime_plot_3d import render_spacetime_plot, trajectory_arrival_time

from .run_common import DEFAULT_PLANNER_KWARGS
from .scenario import (
    FIELD_BOUNDS,
    GOAL,
    L_FWD,
    OBSTACLE_INITIAL_HEADING,
    OBSTACLE_INITIAL_POSITION,
    OBSTACLE_VERTICES_LOCAL,
    START,
)

OUTPUT_DIR = Path(__file__).resolve().parents[2] / "outputs" / "path_coverage_experiment_nominal"
RESULTS_PATH = OUTPUT_DIR / "results.json"
# one JSON line per finished (K, trial)
TRIALS_PATH = OUTPUT_DIR / "trials.jsonl"
# joblib backend of the mean-shift fits: "threading" (robust, slower) or "loky" (8 worker processes per fit)
FIT_BACKEND = "threading"
# printed at start-up so that --from-log accepts only logs of this protocol
PROTOCOL_MARKER = ("path-coverage protocol: nominal start pose, clipped speed, rho-dilated bridging slab, "
                   "evaluated until goal arrival (v4)")
FAILED_DIR = OUTPUT_DIR / "failed"

DELTA = 0.1
K_VALUES = [1, 2, 4, 8]
# independent calibration draws per K
N_TRIALS = 50

# held-out realizations per (K, strategy, trial); cheap, the plan is fixed
N_REALIZATIONS = 2000

# Dcal,2 large enough that Bonferroni does not saturate at K = 8 (needs n_cal >= 79)
DCAL1_SIZE = 30
DCAL2_SIZE = 200
N_TRAJECTORIES_PER_MODE = DCAL1_SIZE + DCAL2_SIZE
CAL_SPLIT_FRACTION = DCAL1_SIZE / N_TRAJECTORIES_PER_MODE
N_TRAIN_PER_MODE = 60

DT_COARSE = 1.6
N_FUTURE_COARSE = 3
FINE_SUBSTEPS = 32
T_HORIZON = DT_COARSE * N_FUTURE_COARSE  # horizon 4.8 s

LEFT_MODE = Mode("left", omega=0.35)
N_FACETS = 4

# bonferroni_kt: Bonferroni over (obstacle, timestep) on the raw scores at level delta / (K |T|); with |T| = 2 and
# DCAL2_SIZE = 200 the level stays <= 1 up to K = 8
STRATEGIES = ["naive", "joint", "bonferroni", "bonferroni_kt"]

SPEED = 1.6
HEADING_NOISE_STD = 0.05
SPEED_NOISE_STD = 0.08
SPEED_MAX = L_FWD  # speed is clipped to it, so L_FWD is a valid rate bound
START_POSITION_JITTER_STD = 0.5
START_HEADING_JITTER_STD = np.deg2rad(8.0)

# fixed mean-shift bandwidth: the automatic estimate split the single mode into two clusters
CLUSTERING_BANDWIDTH = 2.0

_DIAGONAL = GOAL - START
_DIAGONAL_UNIT = _DIAGONAL / np.linalg.norm(_DIAGONAL)
_PERP_UNIT = np.array([-_DIAGONAL_UNIT[1], _DIAGONAL_UNIT[0]])
_SLALOM_OFFSET = 2.5  # units either side of the diagonal


def _slalom_position_and_heading(k: int, i: int) -> Tuple[np.ndarray, float]:
    """Nominal (position, heading) of obstacle `i` of `k`: staggered along the start-goal diagonal, alternating left
    and right of it. For k = 1 the original single-obstacle pose."""
    if k == 1:
        return OBSTACLE_INITIAL_POSITION.copy(), OBSTACLE_INITIAL_HEADING

    frac = float(np.linspace(0.3, 0.7, k)[i])
    center_on_diagonal = START + frac * _DIAGONAL
    sign = 1.0 if i % 2 == 0 else -1.0
    position = center_on_diagonal + sign * _SLALOM_OFFSET * _PERP_UNIT
    # head toward the obstacle's point on the diagonal, i.e. toward the robot's direct route
    to_diagonal = center_on_diagonal - position
    heading = float(np.arctan2(to_diagonal[1], to_diagonal[0]))
    return position, heading


def _make_obstacle_configs(k: int, trial_seed: int) -> List[Tuple[ScenarioConfig, CalibrationConfig]]:
    configs = []
    for i in range(k):
        position, heading = _slalom_position_and_heading(k, i)
        scenario = ScenarioConfig(
            field_bounds=FIELD_BOUNDS, start=START, goal=GOAL,
            obstacle_vertices_local=OBSTACLE_VERTICES_LOCAL,
            obstacle_initial_position=position, obstacle_initial_heading=heading,
            modes=[LEFT_MODE],  # left mode only
            speed=SPEED, heading_noise_std=HEADING_NOISE_STD, speed_noise_std=SPEED_NOISE_STD, speed_max=SPEED_MAX,
            dt_coarse=DT_COARSE, n_future_coarse=N_FUTURE_COARSE, fine_substeps=FINE_SUBSTEPS,
            start_position_jitter_std=START_POSITION_JITTER_STD,
            start_heading_jitter_std=START_HEADING_JITTER_STD,
        )
        cal_cfg = CalibrationConfig(
            delta=DELTA, n_trajectories_per_mode=N_TRAJECTORIES_PER_MODE, n_train_per_mode=N_TRAIN_PER_MODE,
            cal_split_fraction=CAL_SPLIT_FRACTION,
            seed=trial_seed * 1000 + i,
            clustering=MeanShiftClustering(bandwidth=CLUSTERING_BANDWIDTH),
        )
        configs.append((scenario, cal_cfg))
    return configs


def _strategy_targets(
    strategy: str, cal_scores_list: List[np.ndarray], k: int, raw_cal_list: List[np.ndarray] = None,
) -> Tuple[list, bool]:
    """Per-obstacle target scores of one strategy and a `saturated` flag (Bonferroni). `bonferroni_kt` returns one
    threshold per timestep on the raw scores (`raw_cal_list`); `_build_planning_slabs` then uses beta = 1."""
    n_cal = cal_scores_list[0].shape[0]
    coverage_level = 1.0 - DELTA
    if strategy == "bonferroni_kt":
        n_t = raw_cal_list[0].shape[1]
        raw_conf_delta = conformalized_quantile(n_cal, 1.0 - DELTA / (k * n_t))
        level = min(1.0, raw_conf_delta)
        return [np.quantile(r, level, axis=0) for r in raw_cal_list], bool(raw_conf_delta > 1.0)
    if strategy == "naive":
        conf_delta = conformalized_quantile(n_cal, coverage_level)
        return [float(np.quantile(cs, conf_delta)) for cs in cal_scores_list], False
    if strategy == "joint":
        conf_delta = conformalized_quantile(n_cal, coverage_level)
        real_scores = np.maximum.reduce(cal_scores_list)
        target = float(np.quantile(real_scores, conf_delta))
        return [target] * k, False
    if strategy == "bonferroni":
        raw_conf_delta = conformalized_quantile(n_cal, 1.0 - DELTA / k)
        conf_delta = min(1.0, raw_conf_delta)
        return [float(np.quantile(cs, conf_delta)) for cs in cal_scores_list], bool(raw_conf_delta > 1.0)
    raise ValueError(strategy)


def _build_planning_slabs(
    fitted: List[Tuple[object, TimeSeriesCalibrator, np.ndarray]],
    targets: List[float], configs: List[Tuple[ScenarioConfig, CalibrationConfig]],
) -> List[SpacetimeSlab]:
    """Calibrated geometry of every obstacle for one strategy's target score, through the forward-only pipeline
    (`pipeline._finish_pipeline_forward_only`). The fits are shared across strategies."""
    all_slabs: List[SpacetimeSlab] = []
    for (predictor, calibrator, beta), target, (scenario, _cal_cfg) in zip(fitted, targets, configs):
        if np.ndim(target) > 0:  # bonferroni_kt: one raw-score threshold per timestep, no pooling weights
            beta = np.ones_like(beta)
        _shapes, _reg, _bridging, slabs = _finish_pipeline_forward_only(
            scenario, predictor, calibrator, target, beta,
            scenario.n_future_coarse - 1, L_FWD, N_FACETS, False,
        )
        all_slabs.extend(slabs)
    return all_slabs


def _sample_world_realization(rng: np.random.Generator, scenario: ScenarioConfig) -> np.ndarray:
    """(n_future_fine+1, 2) world-frame centroid trajectory of one test realization, started at the nominal pose."""
    position = np.asarray(scenario.obstacle_initial_position, dtype=float)
    heading = float(scenario.obstacle_initial_heading)
    return _simulate_one(rng, scenario, scenario.modes[0], position, heading)


def _monte_carlo_path_coverage(
    trajectory: PlannedTrajectory, configs: List[Tuple[ScenarioConfig, CalibrationConfig]], seed: int,
) -> float:
    """Fraction of `N_REALIZATIONS` joint draws of all obstacles in which `trajectory` never comes within the
    circumradius of an obstacle centroid, up to the robot's arrival at the goal. The circle test matches the
    Minkowski dilation (5.24)."""
    rng = np.random.default_rng(seed)
    fine_times = configs[0][0].dt_fine * np.arange(configs[0][0].n_future_fine + 1)
    eval_times = evaluation_times(fine_times, trajectory, configs[0][0].goal)
    robot_xy = np.stack([np.interp(eval_times, trajectory.times, trajectory.positions[:, i]) for i in (0, 1)], axis=1)

    n_safe = 0
    for _ in range(N_REALIZATIONS):
        collided = False
        for scenario, _cal_cfg in configs:
            world_fine = _sample_world_realization(rng, scenario)
            world_traj = np.stack([np.interp(eval_times, fine_times, world_fine[:, i]) for i in (0, 1)], axis=1)
            dist = np.linalg.norm(robot_xy - world_traj, axis=1)
            if np.any(dist <= scenario.obstacle_circumradius):
                collided = True
                break
        if not collided:
            n_safe += 1
    return n_safe / N_REALIZATIONS


def evaluation_times(fine_times: np.ndarray, trajectory, goal) -> np.ndarray:
    """The fine time grid cut at the robot's arrival at the goal (the end of the open-loop guarantee), with the
    arrival instant appended. Without arrival: the trajectory's own duration."""
    t_a = min(float(trajectory_arrival_time(trajectory, goal)), float(fine_times[-1]))
    return np.r_[fine_times[fine_times < t_a - 1e-9], t_a]


def _planner_kwargs(output_dir: Path) -> dict:
    kwargs = dict(DEFAULT_PLANNER_KWARGS)
    kwargs["partition_by_interval"] = True
    kwargs["debug_free_space_snapshots"] = False
    kwargs["debug_output_dir"] = str(output_dir / "free_space_debug")
    return kwargs


def _threaded_fits():
    """Context manager that runs joblib on threads instead of loky worker processes (the toolbox's MeanShift uses
    `n_jobs=8`; respawning workers every trial crashed a cluster run)."""
    if FIT_BACKEND == "loky":
        return contextlib.nullcontext()
    try:
        from joblib import parallel_config
    except ImportError:  # joblib < 1.3
        from joblib import parallel_backend as parallel_config
    return parallel_config(backend="threading")


def _run_one_trial(k: int, trial: int, strategies: List[str] = STRATEGIES) -> Dict[str, dict]:
    """Runs `strategies` for one (k, trial), sharing the obstacle fits. Returns `{strategy: {"feasible",
    "path_coverage", "bonferroni_saturated"}}`."""
    trial_seed = k * 100_000 + trial
    configs = _make_obstacle_configs(k, trial_seed)
    n_intervals = N_FUTURE_COARSE - 1
    coverage_level = 1.0 - DELTA
    with _threaded_fits():
        raw_fitted = [_fit_predictor_and_calibrator(scenario, cal_cfg, False) for scenario, cal_cfg in configs]
    fitted = []
    cal_scores_list = []
    raw_cal_list = []
    for predictor, calibrator, Z1_by_mode, Z2_by_mode, mode_names in raw_fitted:
        Z1 = Z1_by_mode[mode_names[0]]
        # per-timestep scores (5.7)-(5.9); forward-only propagation needs no mode alignment across timesteps
        beta = fit_interval_beta(raw_timestep_scores(calibrator, n_intervals, Z1), coverage_level)
        fitted.append((predictor, calibrator, beta))
        R2 = raw_timestep_scores(calibrator, n_intervals, Z2_by_mode[mode_names[0]])
        raw_cal_list.append(R2)
        cal_scores_list.append(pooled_score(R2, beta))

    out: Dict[str, dict] = {}
    for strategy in strategies:
        targets, saturated = _strategy_targets(strategy, cal_scores_list, k, raw_cal_list)
        slabs = _build_planning_slabs(fitted, targets, configs)

        scenario0 = configs[0][0]
        output_dir = OUTPUT_DIR / f"K{k}" / strategy / f"trial{trial}"
        output_dir.mkdir(parents=True, exist_ok=True)
        planner = AugmentedGCSPlanner(**_planner_kwargs(output_dir))
        try:
            trajectory = planner.plan(scenario0.start, scenario0.goal, scenario0.field_bounds, slabs, T_HORIZON)
        except RuntimeError as exc:
            print(f"    K={k} strategy={strategy} trial={trial}: INFEASIBLE ({exc})")
            FAILED_DIR.mkdir(parents=True, exist_ok=True)
            fail_path = FAILED_DIR / f"K{k}_{strategy}_trial{trial}.html"
            placeholder = placeholder_straight_line(scenario0.start, scenario0.goal, T_HORIZON)
            render_spacetime_plot(str(fail_path), scenario0, None, slabs, placeholder,
                                  title=example_title("open", "Path-Coverage", f"K={k}, {strategy}, infeasible"))
            out[strategy] = {"feasible": False, "path_coverage": None, "bonferroni_saturated": saturated}
            continue

        path_coverage = _monte_carlo_path_coverage(trajectory, configs, seed=trial_seed + 999_000)
        print(f"    K={k} strategy={strategy} trial={trial}: feasible, path_coverage={path_coverage:.3f}")
        out[strategy] = {
            "feasible": True, "path_coverage": path_coverage,
            "bonferroni_saturated": saturated,
            "trajectory": {"times": np.round(trajectory.times, 4).tolist(),
                           "positions": np.round(trajectory.positions, 4).tolist()},
        }
    return out


def _append_checkpoint(path: Path, k: int, trial: int, trial_out: Dict[str, dict], source: str,
                       seconds: float = 0.0) -> None:
    """Appends one finished (K, trial) as a JSON line and fsyncs it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps({"k": k, "trial": trial, "source": source, "seconds": round(seconds, 1), "results": trial_out})
    with open(path, "a") as f:
        f.write(line + "\n")
        f.flush()
        os.fsync(f.fileno())


def _load_checkpoint(path: Path) -> Dict[Tuple[int, int], Dict[str, dict]]:
    """`{(k, trial): {strategy: entry}}` from `path`; a truncated last line is skipped, later lines win."""
    done: Dict[Tuple[int, int], Dict[str, dict]] = {}
    if not path.exists():
        return done
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                done[(int(rec["k"]), int(rec["trial"]))] = rec["results"]
            except (ValueError, KeyError):
                print(f"WARNING: ignoring unreadable line in {path}: {line[:80]!r}", flush=True)
    return done


def _block_trials_path(k: int, block: int) -> Path:
    """Checkpoint file of one array task."""
    return OUTPUT_DIR / f"trials_k{k}_b{block}.jsonl"


def _load_all_checkpoints() -> Dict[Tuple[int, int], Dict[str, dict]]:
    """Every finished (K, trial) in `TRIALS_PATH` and in all per-block files `trials_k*_b*.jsonl`."""
    done: Dict[Tuple[int, int], Dict[str, dict]] = {}
    for path in [TRIALS_PATH] + sorted(OUTPUT_DIR.glob("trials_k*_b*.jsonl")):
        done.update(_load_checkpoint(path))
    return done


def run_block(k: int, block: int, n_blocks: int) -> None:
    """One array task: the trials `t` of `k` with `t % n_blocks == block`, skipping finished ones. `--merge` writes
    results and figures."""
    if k not in K_VALUES or not 0 <= block < n_blocks:
        raise SystemExit(f"--k must be one of {K_VALUES} and 0 <= --block < --n-blocks (got k={k}, block={block})")
    done = _load_all_checkpoints()
    path = _block_trials_path(k, block)
    trials = [t for t in range(N_TRIALS) if t % n_blocks == block]
    todo = [t for t in trials if not ((k, t) in done and all(s in done[(k, t)] for s in STRATEGIES))]
    print(f"K={k} block {block}/{n_blocks}: trials {trials}, {len(trials) - len(todo)} already finished", flush=True)
    for trial in todo:
        t0 = time.time()
        trial_out = _run_one_trial(k, trial)
        seconds = time.time() - t0
        _append_checkpoint(path, k, trial, trial_out, source="run", seconds=seconds)
        print(f"[K={k} trial {trial + 1}/{N_TRIALS}] finished in {seconds:.0f}s", flush=True)


def _assemble_results(done: Dict[Tuple[int, int], Dict[str, dict]]) -> Dict[int, Dict[str, list]]:
    """`{k: {strategy: [entry per finished trial]}}` for `plot_results`/`save_results`."""
    return {
        k: {s: [done[(k, t)][s] for t in range(N_TRIALS) if (k, t) in done and s in done[(k, t)]] for s in STRATEGIES}
        for k in K_VALUES
    }


def _print_k_summary(k: int, per_strategy: Dict[str, list]) -> None:
    for strategy in STRATEGIES:
        entries = per_strategy[strategy]
        feasible = [e["path_coverage"] for e in entries if e["feasible"]]
        n_infeasible = sum(1 for e in entries if not e["feasible"])
        n_saturated = sum(1 for e in entries if e["bonferroni_saturated"])
        mean_str = f"{np.mean(feasible):.3f}" if feasible else "N/A (all infeasible)"
        sat_note = f", BONFERRONI SATURATED in {n_saturated}/{len(entries)}" if n_saturated else ""
        print(f"K={k} {strategy}: mean path_coverage={mean_str} over {len(feasible)}/{len(entries)} "
              f"feasible trials ({n_infeasible} infeasible){sat_note}", flush=True)


def run_experiment(resume: bool = False) -> dict:
    """Runs every (K, trial) not yet in the checkpoint; without `resume`, a non-empty checkpoint is an error."""
    done = _load_all_checkpoints()
    if done and not resume:
        raise SystemExit(
            f"{TRIALS_PATH} already holds {len(done)} finished trial(s). Pass --resume to continue from it, "
            "or move/delete the file to start over."
        )
    if done:
        print(f"resuming: {len(done)} finished (K, trial) pair(s) found in {TRIALS_PATH}", flush=True)

    results: Dict[int, Dict[str, list]] = {}
    for k in K_VALUES:
        per_strategy: Dict[str, list] = {s: [] for s in STRATEGIES}
        for trial in range(N_TRIALS):
            if (k, trial) in done and all(s in done[(k, trial)] for s in STRATEGIES):
                trial_out = done[(k, trial)]
            else:
                t0 = time.time()
                trial_out = _run_one_trial(k, trial)
                seconds = time.time() - t0
                _append_checkpoint(TRIALS_PATH, k, trial, trial_out, source="run", seconds=seconds)
                print(f"[K={k} trial {trial + 1}/{N_TRIALS}] finished in {seconds:.0f}s", flush=True)
            for strategy in STRATEGIES:
                per_strategy[strategy].append(trial_out[strategy])
            if trial_out is not done.get((k, trial)):
                save_results({**results, k: per_strategy}, RESULTS_PATH)
        results[k] = per_strategy
        _print_k_summary(k, per_strategy)
    return results


# ---------------------------------------------------------------------------
# Recovery from an old slurm log
# ---------------------------------------------------------------------------

_TRIAL_RE = re.compile(r"^\s*K=(\d+) strategy=(\w+) trial=(\d+): (?:feasible, path_coverage=([0-9.]+)|INFEASIBLE)")
_SUMMARY_RE = re.compile(
    r"^K=(\d+) (\w+): mean path_coverage=(\S+) over (\d+)/(\d+) feasible trials \((\d+) infeasible\)"
)


def parse_log(log_path: Path) -> Tuple[Dict[Tuple[int, int], Dict[str, dict]], Dict[Tuple[int, str], tuple], int]:
    """`(trials, summaries, n_incomplete)` from a slurm log of this script; only trials with all strategies are
    kept (3-decimal path coverage)."""
    partial: Dict[Tuple[int, int], Dict[str, dict]] = {}
    summaries: Dict[Tuple[int, str], tuple] = {}
    with open(log_path, errors="replace") as f:
        for line in f:
            if "strategy=" in line and "trial=" in line:
                m = _TRIAL_RE.match(line)
                if m:
                    k, strategy, trial = int(m.group(1)), m.group(2), int(m.group(3))
                    feasible = m.group(4) is not None
                    partial.setdefault((k, trial), {})[strategy] = {
                        "feasible": feasible,
                        "path_coverage": float(m.group(4)) if feasible else None,
                        "bonferroni_saturated": False,
                    }
            elif line.startswith("K=") and "mean path_coverage" in line:
                m = _SUMMARY_RE.match(line)
                if m:
                    summaries[(int(m.group(1)), m.group(2))] = (
                        m.group(3), int(m.group(4)), int(m.group(5)), int(m.group(6)),
                    )
    trials = {key: v for key, v in partial.items() if all(st in v for st in STRATEGIES)}
    return trials, summaries, len(partial) - len(trials)


def recover_from_log(log_path: Path) -> None:
    """Adds the complete trials of `log_path` missing from the checkpoint, cross-checked against the log's per-K
    summaries."""
    with open(log_path, errors="replace") as f:
        has_new_protocol = any(PROTOCOL_MARKER in line for line in f)
    if not has_new_protocol:
        raise SystemExit(
            f"{log_path} has no '{PROTOCOL_MARKER}' line, i.e. it comes from an older version of this script: "
            "its `path_coverage` values are not nominal-start coverages and cannot be recovered."
        )
    trials, summaries, n_incomplete = parse_log(log_path)
    print(f"parsed {len(trials)} complete (K, trial) pair(s) from {log_path}; {n_incomplete} incomplete dropped")
    for k in K_VALUES:
        n = sum(1 for (kk, _t) in trials if kk == k)
        print(f"    K={k}: {n}/{N_TRIALS} trials recovered")

    problems = []
    for (k, strategy), (mean_str, n_feas, n_total, n_infeas) in sorted(summaries.items()):
        got = [trials[(k, t)][strategy] for t in range(n_total) if (k, t) in trials]
        if len(got) != n_total:
            problems.append(f"K={k} {strategy}: log summary covers {n_total} trials but only {len(got)} recovered")
            continue
        vals = [e["path_coverage"] for e in got if e["feasible"]]
        if len(vals) != n_feas or (len(got) - len(vals)) != n_infeas:
            problems.append(f"K={k} {strategy}: feasible count {len(vals)} != log's {n_feas}")
        elif vals and mean_str.replace(".", "").isdigit() and abs(float(np.mean(vals)) - float(mean_str)) > 0.0011:
            problems.append(f"K={k} {strategy}: mean {np.mean(vals):.4f} vs log's {mean_str}")
    if problems:
        raise SystemExit("cross-check against the log's own summary lines FAILED:\n  " + "\n  ".join(problems))
    print(f"cross-check OK against the log's own summary lines ({len(summaries)} (K, strategy) summaries)")

    existing = _load_checkpoint(TRIALS_PATH)
    added = 0
    for (k, trial), trial_out in sorted(trials.items()):
        if (k, trial) in existing:
            continue
        _append_checkpoint(TRIALS_PATH, k, trial, trial_out, source="log")
        added += 1
    print(f"wrote {added} trial(s) to {TRIALS_PATH} ({len(existing)} already there)")


def save_results(results: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    config = {
        "K_VALUES": K_VALUES, "N_TRIALS": N_TRIALS, "N_REALIZATIONS": N_REALIZATIONS, "DELTA": DELTA,
        "DCAL1_SIZE": DCAL1_SIZE, "DCAL2_SIZE": DCAL2_SIZE, "N_FUTURE_COARSE": N_FUTURE_COARSE,
        "DT_COARSE": DT_COARSE,
        "START_POSE": "nominal (test realizations start at the pose the tube is anchored at)",
    }
    slim = {
        str(k): {s: [{kk: vv for kk, vv in e.items() if kk != "trajectory"} for e in entries]
                 for s, entries in per.items()}
        for k, per in results.items()
    }
    with open(path, "w") as f:
        json.dump({"config": config, "results": slim}, f, indent=2)


def load_results(path: Path) -> dict:
    with open(path) as f:
        payload = json.load(f)
    return {int(k): v for k, v in payload["results"].items()}


def _trials_note(results: dict) -> str:
    """"50 trials/K", or the per-K counts of a partial run."""
    n_by_k = {k: len(results[k]["naive"]) for k in K_VALUES}
    if all(n == N_TRIALS for n in n_by_k.values()):
        return f"{N_TRIALS} trials/K"
    return "trials: " + ", ".join(f"K={k}: {n}/{N_TRIALS}" for k, n in n_by_k.items())


def plot_results(results: dict, output_path: Path) -> None:
    """Mean path coverage over the returned plans per K and strategy, with "no plan" markers (same layout as the
    closed-loop sweep). No interval: the realizations of one plan share its calibration draw."""
    arms = [s for s in pal.ARM_LEGEND_ORDER if s != "target" and all(results[k].get(s) for k in K_VALUES)]
    counts = {}
    for arm in arms:
        counts[arm] = {}
        for k in K_VALUES:
            feasible = [e["path_coverage"] for e in results[k][arm] if e["feasible"]]
            executions = N_REALIZATIONS * len(feasible)
            free = int(round(sum(feasible) * N_REALIZATIONS))
            counts[arm][k] = (free, executions, len(feasible))
    n_trials = {len(results[k][arms[0]]) for k in K_VALUES}
    per_k = f"{n_trials.pop()} trials per $n_O$" if len(n_trials) == 1 else _trials_note(results)
    note = f"({per_k}, one plan per trial, {N_REALIZATIONS} realizations per plan)"
    plot_path_coverage_vs_k(counts, output_path, target=1.0 - DELTA, note=note, arms=arms, intervals=False)


def plot_conditional_coverage(results: dict, output_path: Path) -> None:
    """Histogram of the conditional path coverage over the calibration draws, per K and strategy. No Beta reference:
    path coverage is downstream of simplification, partition and rounding. Infeasible trials are excluded."""
    ks = K_VALUES
    target = 1.0 - DELTA
    series = [(pal.ARM_LABELS[s], s, pal.ARM_COLORS[s]) for s in pal.ARM_LEGEND_ORDER
              if s != "target" and all(results[k].get(s) for k in ks)]

    fig, axes = plt.subplots(len(ks), 1, figsize=(7.5, 2.9 * len(ks)), sharex=True)
    axes = np.atleast_1d(axes)
    for ax, k in zip(axes, ks):
        feasible_by_strategy = {
            key: [e["path_coverage"] for e in results[k][key] if e["feasible"]]
            for _label, key, _c in series
        }
        pooled = [v for vals in feasible_by_strategy.values() for v in vals]
        if not pooled:
            ax.text(0.5, 0.5, "no feasible trials", ha="center", va="center", transform=ax.transAxes)
            ax.set_ylabel(f"$n_O = {k}$\ndensity")
            continue
        bins = np.linspace(min(min(pooled), target) - 0.02, 1.0, 45)
        for label, key, color in series:
            values = np.asarray(feasible_by_strategy[key], dtype=float)
            if values.size == 0:
                continue
            ax.hist(values, bins=bins, density=True, alpha=0.45, color=color,
                    label=f"{label} ({values.size}/{len(results[k][key])} feasible, "
                          f"mean {values.mean():.3f}, std {values.std():.3f})")
        ax.axvline(target, color=pal.REFERENCE_LINE, linestyle=":", alpha=0.8, label=pal.ARM_LABELS["target"])
        ax.set_ylabel(f"$n_O = {k}$\ndensity")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7, loc="upper left")

    axes[-1].set_xlabel(
        f"conditional empirical path coverage $CEC_n$\n"
        f"({_trials_note(results)}; J={N_REALIZATIONS} realizations per draw)"
    )
    fig.tight_layout(rect=(0, 0, 1, 0.98))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def validate(strategies: List[str] = STRATEGIES) -> None:
    """One trial at K = 1 with timing, before the full sweep."""
    import time
    t0 = time.time()
    trial_out = _run_one_trial(k=1, trial=0, strategies=strategies)
    dt = time.time() - t0
    print(f"\nvalidation trial (K=1, 1 trial, {len(strategies)} strategy(s): {strategies}) took {dt:.1f}s total")
    for strategy, info in trial_out.items():
        print(f"  {strategy}: { {kk: vv for kk, vv in info.items() if kk != 'trajectory'} }"
              f"  [trajectory stored: {'trajectory' in info}]")


def main() -> None:
    global FIT_BACKEND
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replot", action="store_true", help="skip the experiment, just re-plot saved results")
    parser.add_argument("--validate", action="store_true", help="run one cheap K=1 trial and report timing, then exit")
    parser.add_argument(
        "--resume", action="store_true",
        help=f"continue from the finished trials already in {TRIALS_PATH} instead of refusing to start",
    )
    parser.add_argument(
        "--from-log", metavar="SLURM_LOG", type=Path,
        help="rebuild the checkpoint from the per-trial lines of an old slurm log, re-plot, and exit",
    )
    parser.add_argument(
        "--strategy", choices=STRATEGIES, action="append", dest="strategies",
        help="restrict --validate to this strategy (repeatable); default: all three",
    )
    parser.add_argument(
        "--fit-backend", choices=["threading", "loky"], default=FIT_BACKEND,
        help="parallelism of the mean-shift fits: threads (robust, ~4x slower) or loky worker processes (fast)",
    )
    parser.add_argument("--k", type=int, help="array mode: run only this K (with --block/--n-blocks)")
    parser.add_argument("--block", type=int, help="array mode: run the trials t with t %% n_blocks == block")
    parser.add_argument("--n-blocks", type=int, default=10, help="array mode: number of trial blocks per K")
    parser.add_argument(
        "--merge", action="store_true",
        help="collect every checkpoint file (trials.jsonl and trials_k*_b*.jsonl), write results.json, plot, and exit",
    )
    args = parser.parse_args()
    FIT_BACKEND = args.fit_backend

    sys.stdout.reconfigure(line_buffering=True)
    print(PROTOCOL_MARKER, flush=True)

    if args.validate:
        validate(strategies=args.strategies or STRATEGIES)
        return

    if (args.k is None) != (args.block is None):
        raise SystemExit("array mode needs both --k and --block")
    if args.k is not None:
        run_block(args.k, args.block, args.n_blocks)
        return

    if args.merge:
        results = _assemble_results(_load_all_checkpoints())
        save_results(results, RESULTS_PATH)
        print(f"wrote {RESULTS_PATH}")
        for k in K_VALUES:
            _print_k_summary(k, results[k])
    elif args.from_log:
        recover_from_log(args.from_log)
        results = _assemble_results(_load_checkpoint(TRIALS_PATH))
        save_results(results, RESULTS_PATH)
        print(f"wrote {RESULTS_PATH}")
        for k in K_VALUES:
            _print_k_summary(k, results[k])
    elif args.replot:
        print(f"loading saved results from {RESULTS_PATH} (skipping run_experiment())...")
        results = load_results(RESULTS_PATH)
    else:
        results = run_experiment(resume=args.resume)
        save_results(results, RESULTS_PATH)
        print(f"wrote {RESULTS_PATH}")

    coverage_path = OUTPUT_DIR / "path_coverage_vs_K.png"
    plot_results(results, coverage_path)
    print(f"wrote {coverage_path}")

    conditional_path = OUTPUT_DIR / "conditional_path_coverage.png"
    plot_conditional_coverage(results, conditional_path)
    print(f"wrote {conditional_path}")


if __name__ == "__main__":
    main()
