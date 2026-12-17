"""Example plans of the path-coverage experiment (Sec. 7.2.2), one per obstacle count, rendered as video and 3D view.

Scenario, thresholds and tubes are imported from `run_path_coverage_experiment.py` with the same seeds, so the tubes
are the ones the experiment planned against. By default the stored plan from the experiment's checkpoint is drawn
(`--allow-planning` plans when none exists). One random obstacle realization is shown; the experiment's statistic
over 2000 realizations is written to `summary.json`.

    python -m examples.toy_example.run_path_coverage_visualization                 # K = 1 2 4 8, joint, trial 0
    python -m examples.toy_example.run_path_coverage_visualization --strategy naive --trial 3
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import List, Optional

import numpy as np

from conformal_gcs.planning.gcs_backend import AugmentedGCSPlanner, PlannedTrajectory
from conformal_gcs.visualization.animation_2d import render_animation
from conformal_gcs.visualization.labels import example_title
from conformal_gcs.visualization import palette as pal
from conformal_gcs.visualization.spacetime_plot_3d import render_spacetime_plot

from . import run_path_coverage_experiment as b

OUTPUT_ROOT = Path(__file__).resolve().parents[2] / "outputs" / "path_coverage_visualization"
DEFAULT_K_VALUES = [1, 2, 4, 8]
REALIZATION_SEED_OFFSET = 777_000  # disjoint from the experiment's calibration/check seeds


def _stored_trajectory(entry: Optional[dict]) -> Optional[PlannedTrajectory]:
    """The experiment's stored plan for one (K, trial, strategy), or None if it has none."""
    if not entry or not entry.get("feasible") or "trajectory" not in entry:
        return None
    t = entry["trajectory"]
    return PlannedTrajectory(times=np.asarray(t["times"], dtype=float), positions=np.asarray(t["positions"], dtype=float))


def _fit(k: int, trial: int):
    """The experiment's own fit step (see `run_path_coverage_experiment._run_one_trial`)."""
    trial_seed = k * 100_000 + trial
    configs = b._make_obstacle_configs(k, trial_seed)
    n_intervals = b.N_FUTURE_COARSE - 1
    with b._threaded_fits():
        raw = [b._fit_predictor_and_calibrator(sc, cc, False) for sc, cc in configs]
    fitted, cal_scores, raw_cal = [], [], []
    for predictor, calibrator, Z1_by_mode, Z2_by_mode, mode_names in raw:
        beta = b.fit_interval_beta(
            b.raw_timestep_scores(calibrator, n_intervals, Z1_by_mode[mode_names[0]]), 1.0 - b.DELTA,
        )
        fitted.append((predictor, calibrator, beta))
        R2 = b.raw_timestep_scores(calibrator, n_intervals, Z2_by_mode[mode_names[0]])
        raw_cal.append(R2)
        cal_scores.append(b.pooled_score(R2, beta))
    return trial_seed, configs, fitted, cal_scores, raw_cal


def visualize(k: int, trial: int, strategy: str, allow_planning: bool, fps: int, n_frames: int,
              checkpoint: dict) -> None:
    t0 = time.time()
    print(f"\n=== K={k}, strategy={strategy}, trial={trial} ===", flush=True)
    entry = checkpoint.get((k, trial), {}).get(strategy)
    trajectory = _stored_trajectory(entry)
    if trajectory is None and entry is not None and not entry.get("feasible", True):
        print(f"    the experiment found NO feasible plan for this (K, trial, strategy); nothing to draw. "
              f"Try another --trial or --strategy.", flush=True)
        return
    if trajectory is None and not allow_planning:
        print(f"    no stored plan for (K={k}, trial={trial}, {strategy}) in {b.OUTPUT_DIR}; "
              f"rerun with --allow-planning to plan it (slow for large K).", flush=True)
        return

    trial_seed, configs, fitted, cal_scores, raw_cal = _fit(k, trial)
    print(f"    fitted {k} obstacle(s) in {time.time() - t0:.0f}s", flush=True)
    targets, _saturated = b._strategy_targets(strategy, cal_scores, k, raw_cal)
    slabs = b._build_planning_slabs(fitted, targets, configs)
    scenario0 = configs[0][0]  # field bounds / start / goal / footprint are shared by every obstacle

    out_dir = OUTPUT_ROOT / f"K{k}_{strategy}_trial{trial}"
    out_dir.mkdir(parents=True, exist_ok=True)
    source = "stored plan (experiment checkpoint)"
    if trajectory is None:
        planner = AugmentedGCSPlanner(**b._planner_kwargs(out_dir))
        try:
            trajectory = planner.plan(scenario0.start, scenario0.goal, scenario0.field_bounds, slabs, b.T_HORIZON)
        except RuntimeError as exc:
            print(f"    INFEASIBLE: {exc}", flush=True)
            return
        source = "planned now"

    # ONE seeded realization of every obstacle's true motion, from the nominal start pose.
    rng = np.random.default_rng(trial_seed + REALIZATION_SEED_OFFSET)
    worlds = [b._sample_world_realization(rng, sc) for sc, _cc in configs]
    fine_times = scenario0.dt_fine * np.arange(scenario0.n_future_fine + 1)
    eval_times = b.evaluation_times(fine_times, trajectory, scenario0.goal)  # up to the goal arrival, as in the experiment
    robot_xy = np.stack([np.interp(eval_times, trajectory.times, trajectory.positions[:, i]) for i in (0, 1)], axis=1)
    rho = scenario0.obstacle_circumradius
    clearance = [float(np.min(np.linalg.norm(
        robot_xy - np.stack([np.interp(eval_times, fine_times, w[:, i]) for i in (0, 1)], axis=1), axis=1)) - rho)
        for w in worlds]
    collided = any(c <= 0.0 for c in clearance)

    # one legend row for the whole tube
    render_slabs = [replace(s, mode="static") for s in slabs]
    extras: List = [(worlds[i], configs[i][0].obstacle_initial_heading) for i in range(1, k)]
    label = f"robot ({strategy})"
    title = example_title("open", "Path-Coverage", f"K={k}, {pal.ARM_LABELS[strategy]}")
    anim_path = out_dir / "toy_example_animation.mp4"
    render_animation(str(anim_path), scenario0, worlds[0], render_slabs, trajectory,
                     trajectory_label=label, fps=fps, n_frames=n_frames, extra_obstacles=extras,
                     legend_loc="center left", title=title)  # the default "center right" sits on the start->goal route
    print(f"    wrote {anim_path}", flush=True)
    plot_path = out_dir / "toy_example_spacetime.html"
    render_spacetime_plot(str(plot_path), scenario0, worlds[0], render_slabs, trajectory,
                          trajectory_label=label, extra_obstacles=extras, title=title)
    print(f"    wrote {plot_path}", flush=True)

    duration = float(trajectory.times[-1])
    length = float(np.sum(np.linalg.norm(np.diff(trajectory.positions, axis=0), axis=1)))
    summary = {
        "k": k, "trial": trial, "strategy": strategy, "plan_source": source,
        "plan_duration": round(duration, 3), "plan_length": round(length, 3),
        "experiment_path_coverage": None if entry is None else entry.get("path_coverage"),
        "shown_realization": {
            "min_clearance_per_obstacle": [round(c, 3) for c in clearance],
            "collision": collided,
            "seed": trial_seed + REALIZATION_SEED_OFFSET,
        },
        "circumradius": rho,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    cov = summary["experiment_path_coverage"]
    print(f"    plan: t={duration:.2f}s, d={length:.2f} units ({source}); experiment path coverage for this plan: "
          f"{'n/a' if cov is None else f'{cov:.3f}'}; shown realization: min clearance "
          f"{min(clearance):.2f} (collision: {collided}); done in {time.time() - t0:.0f}s", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--k", type=int, nargs="+", default=DEFAULT_K_VALUES, help="obstacle counts (default: 1 2 4 8)")
    p.add_argument("--strategy", choices=b.STRATEGIES, default="joint", help="calibration strategy (default: joint)")
    p.add_argument("--trial", type=int, default=0, help="the experiment's trial / calibration draw (default: 0)")
    p.add_argument("--allow-planning", action="store_true",
                   help="plan with Drake when the checkpoint has no stored plan (slow for large K)")
    p.add_argument("--fit-backend", choices=["loky", "threading"], default="loky",
                   help="parallelism of the mean-shift fits: loky (fast, default here) or threading (robust, ~4x slower)")
    p.add_argument("--fps", type=int, default=20)
    p.add_argument("--n-frames", type=int, default=150, help="video frames over the 4.8s horizon (default 150)")
    args = p.parse_args()
    sys.stdout.reconfigure(line_buffering=True)

    if shutil.which("ffmpeg") is None:
        raise SystemExit("ffmpeg not found on PATH (needed for the MP4); see README.md, "
                         "e.g. `conda install -c conda-forge ffmpeg -y`.")
    b.FIT_BACKEND = args.fit_backend

    checkpoint = b._load_all_checkpoints()
    print(f"checkpoint: {len(checkpoint)} finished (K, trial) pair(s) in {b.OUTPUT_DIR}")
    for k in args.k:
        visualize(k, args.trial, args.strategy, args.allow_planning, args.fps, args.n_frames, checkpoint)
    print(f"\noutputs in {OUTPUT_ROOT}")


if __name__ == "__main__":
    main()
