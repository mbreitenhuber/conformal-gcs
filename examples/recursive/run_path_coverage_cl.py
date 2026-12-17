"""Closed-loop path coverage vs. the number of agents K (Sec. 7.3.2).

K single-mode obstacle agents in a slalom along the robot's way, noise from calm to noisy, tracked jointly. Per trial,
one calibration draw and four threshold choices at the joint target 1 - delta: `naive`, `joint`, `bonferroni`
(delta / K) and `bonferroni_kp` (every (agent, pair) at delta / (K |P|) on its raw score). For each arm the closed loop
runs on held-out scenes from the nominal pose; the path coverage is the collision-free fraction of the scenes with a
returned trajectory.

    python -m examples.recursive.run_path_coverage_cl --validate                   # K = 1, 1 trial, 2 scenes
    python -m examples.recursive.run_path_coverage_cl --k 2 --trials 10 --tag _k2  # one K
    python -m examples.recursive.run_path_coverage_cl --loop open --k 2 --tag _k2   # open loop, same data and scenes
    python -m examples.recursive.run_path_coverage_cl --replot
    python -m examples.recursive.run_path_coverage_cl --viz --k 1 2 4 8             # one example scene per K (site)
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import time
from pathlib import Path
from typing import Dict, List

import matplotlib
import numpy as np
from conformal_region_designer.clustering import MeanShiftClustering
from conformal_region_designer.utils import conformalized_quantile

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from conformal_gcs.config import CalibrationConfig  # noqa: E402
from conformal_gcs.planning.gcs_backend import AugmentedGCSPlanner  # noqa: E402
from conformal_gcs.conformal.calibration import simplify_shape  # noqa: E402
from conformal_gcs.conformal.interval_calibration import offset_shape  # noqa: E402
from conformal_gcs.recursive.calibration_cl import (  # noqa: E402
    AgentScores, ClosedLoopCalibration, JointCalibration, finalize_agent, fit_agent_scores)
from conformal_gcs.recursive.dynamics import AgentSpec, BranchMode, simulate_scenes  # noqa: E402
from conformal_gcs.recursive.loop import AgentRole, TaskSpec, run_closed_loop  # noqa: E402
from conformal_gcs.visualization import palette as pal  # noqa: E402
from conformal_gcs.visualization.coverage_plots import plot_path_coverage_vs_k, wilson  # noqa: E402

from .planner import planner_kwargs  # noqa: E402

OUT_DIR = Path("outputs/recursive_path_coverage")
DELTA = 0.1
K_VALUES = [1, 2, 4, 8]
N_TRIALS = 10
M_SCENES = 5
N_ANCHOR, N_REPLAN, DT, SUBSTEPS = 6, 3, 1.0, 10
N_TRAIN, DCAL1, DCAL2 = 120, 30, 1000
RHO = 0.8
ARMS = ["naive", "joint", "bonferroni", "bonferroni_kp"]
FIELD = (0.0, 20.0, 0.0, 20.0)
START, GOAL = np.array([2.0, 10.0]), np.array([18.0, 10.0])


def make_slalom_agents(k: int) -> List[AgentSpec]:
    out = []
    for i, frac in enumerate(np.linspace(0.0, 1.0, k)):
        side = 1.0 if i % 2 == 0 else -1.0
        out.append(AgentSpec(
            start=np.array([4.0 + 12.0 * (i + 0.5) / k, 10.0 - 3.0 * side]), heading0=side * np.pi / 2, speed=1.5,
            speed_noise_std=0.05 + frac * 0.20, speed_max=2.0, heading_noise_std=0.02 + frac * 0.08, t_branch=1.0,
            modes=[BranchMode("go", 0.0)],
        ))
    return out


def make_task(k: int, agents: List[AgentSpec]) -> TaskSpec:
    return TaskSpec(
        name=f"path_coverage_K{k}", kind="multi", field_bounds=FIELD, robot_start=START, goal=GOAL, dt=DT,
        n_anchor=N_ANCHOR, v_max=2.0, rho=RHO, planner_kwargs=planner_kwargs(speed_limit=4.0),
        roles=[AgentRole("obstacle", RHO, a.speed_max, name=f"obstacle {i}") for i, a in enumerate(agents)],
    )


def finalize_agent_per_pair(fit: AgentScores, t: np.ndarray, n_replan: int = N_REPLAN) -> ClosedLoopCalibration:
    """`finalize_agent` with one raw-score threshold t_p per pair: offsets t_p / alpha ((6.4) with beta = 1), possibly
    negative. `target_score` is NaN (the closed loop only reads `shapes`)."""
    shapes = {}
    for p, pair in enumerate(fit.pairs):
        shapes[pair] = {}
        for i, shape in enumerate(fit.calibrator.shapes_at(p)):
            alpha = float(fit.calibrator.region.cregions[p].normalizing_constant[i])
            shapes[pair][f"t{p}_c{i}"] = simplify_shape(offset_shape(shape, alpha, 1.0, float(t[p])), 4)
    return ClosedLoopCalibration(
        predictor=fit.predictor, n_anchor=N_ANCHOR, n_replan=n_replan, delta=DELTA, pairs=fit.pairs,
        calibrator=fit.calibrator, beta=np.ones(len(fit.pairs)), target_score=float("nan"), shapes=shapes,
        empirical_coverage=float("nan"), n_facets=4,
    )


def _calibrate(k: int, trial_seed: int, n_scenes: int, n_replan: int = N_REPLAN) -> Dict:
    """One calibration draw for K slalom agents (shared by all arms) and the held-out test scenes. `n_replan = 1` is
    the open-loop design (pairs (k, 0) only, as `run_recursive.build_calibrations`); the training, calibration and
    test data depend only on (K, trial_seed), so both loops see exactly the same data and scenes."""
    agents = make_slalom_agents(k)
    task = make_task(k, agents)
    planner = AugmentedGCSPlanner(**task.planner_kwargs)
    level = 1.0 - DELTA
    fits, tests = [], []
    for i, spec in enumerate(agents):
        s = trial_seed * 1000 + i
        train = simulate_scenes(spec, N_TRAIN, s + 1, N_ANCHOR, DT, SUBSTEPS)
        cal = simulate_scenes(spec, DCAL1 + DCAL2, s, N_ANCHOR, DT, SUBSTEPS)
        cfg = CalibrationConfig(
            delta=DELTA, n_trajectories_per_mode=DCAL1 + DCAL2, n_train_per_mode=N_TRAIN,
            cal_split_fraction=DCAL1 / (DCAL1 + DCAL2), seed=s, clustering=MeanShiftClustering(bandwidth=1.0))
        fits.append(fit_agent_scores(train, train.mode, cal, None, N_ANCHOR, n_replan, cfg))
        tests.append(simulate_scenes(spec, n_scenes, s + 7000, N_ANCHOR, DT, SUBSTEPS))
    n_cal = fits[0].pooled_cal2.shape[0]
    cal_scores = [f.pooled_cal2 for f in fits]
    q = conformalized_quantile(n_cal, level)
    joint = float(np.quantile(np.maximum.reduce(cal_scores), q))
    raw_b = conformalized_quantile(n_cal, 1.0 - DELTA / k)
    thresholds = {
        "naive": [float(np.quantile(c, q)) for c in cal_scores],
        "joint": [joint] * k,
        "bonferroni": [float(np.quantile(c, min(1.0, raw_b))) for c in cal_scores],
    }
    # bonferroni_kp: one threshold t_{i,p} per (agent, pair) on the RAW score, at level delta / (K |P|).
    n_pairs = fits[0].raw_cal2.shape[1]
    raw_kp = conformalized_quantile(n_cal, 1.0 - DELTA / (k * n_pairs))
    kp_t = [np.quantile(f.raw_cal2, min(1.0, raw_kp), axis=0) for f in fits]  # per agent, shape (P,)
    return dict(agents=agents, task=task, planner=planner, fits=fits, tests=tests, thresholds=thresholds, kp_t=kp_t,
                raw_b=raw_b, raw_kp=raw_kp, n_pairs=n_pairs, n_replan=n_replan)


def _joint_calibration(c: Dict, arm: str) -> JointCalibration:
    if arm == "bonferroni_kp":
        calibs = [finalize_agent_per_pair(f, t, c["n_replan"]) for f, t in zip(c["fits"], c["kp_t"])]
        return JointCalibration(calibs, float("nan"), float("nan"))
    ts = c["thresholds"][arm]
    calibs = [finalize_agent(f, t, N_ANCHOR, c["n_replan"], DELTA, 4) for f, t in zip(c["fits"], ts)]
    return JointCalibration(calibs, float(max(ts)), float("nan"))


def _scene(tests, k: int, j: int) -> np.ndarray:
    return tests[0].fine[j] if k == 1 else np.stack([t.fine[j] for t in tests])


def trial(k: int, trial_seed: int, n_scenes: int, verbose: bool = True, loop: str = "closed") -> Dict:
    """One calibration draw, the four arms, `n_scenes` held-out scenes. `loop="open"`: the open-loop design on the
    same data and scenes (R = 1: one plan at s = 0, executed until T); its fully split arm is over (agent, anchor),
    stored as `bonferroni_kt` as in the open-loop experiments."""
    c = _calibrate(k, trial_seed, n_scenes, 1 if loop == "open" else N_REPLAN)
    task, planner, tests, kp_t, thresholds = c["task"], c["planner"], c["tests"], c["kp_t"], c["thresholds"]
    raw_b, raw_kp, n_pairs = c["raw_b"], c["raw_kp"], c["n_pairs"]
    out = dict(k=k, seed=trial_seed, loop=loop, n_scenes=n_scenes, saturated=bool(raw_b > 1.0),
               saturated_kp=bool(raw_kp > 1.0), n_pairs=int(n_pairs), arms={})
    cache: Dict = {}
    for arm in ARMS:
        jc = _joint_calibration(c, arm)
        ts = thresholds.get(arm)
        n_ret = n_free = n_reach = 0
        t0 = time.time()
        for j in range(n_scenes):
            fine = _scene(tests, k, j)
            res = run_closed_loop(task, jc, fine, SUBSTEPS, planner, mode=loop, verbose=False, plan_cache=cache)
            n_ret += res.returned
            n_free += bool(res.returned and not res.collision)
            n_reach += res.reached_goal
        thr = [t.tolist() for t in kp_t] if arm == "bonferroni_kp" else ts  # kp: per agent, per pair raw thresholds
        key = "bonferroni_kt" if loop == "open" and arm == "bonferroni_kp" else arm
        out["arms"][key] = dict(thresholds=thr, returned=int(n_ret), collision_free=int(n_free), reached=int(n_reach),
                                seconds=round(time.time() - t0, 1))
        if verbose:
            print(f"  [{loop}] K={k} seed {trial_seed} {key:13s}: returned {n_ret}/{n_scenes}, collision-free {n_free}/{n_ret}, "
                  f"reached {n_reach}/{n_scenes} ({time.time() - t0:.0f}s)", flush=True)
    return out


def viz_example(k: int, out_dir: Path, arm: str = "joint", scene: int = 0) -> List[Path]:
    """One example for the results site (see `--viz` in the module docstring). Writes `scene_00.pkl` and the
    filmstrip / cube / slider of the closed loop to `out_dir/viz/K<k>/`."""
    import pickle
    from types import SimpleNamespace

    from .viz_scene import make_scene_viz

    c = _calibrate(k, k * 100_000, scene + 1)  # the seed of trial 0 of the sweep
    fine = _scene(c["tests"], k, scene)
    res = run_closed_loop(c["task"], _joint_calibration(c, arm), fine, SUBSTEPS, c["planner"], mode="closed",
                          verbose=False)
    folder = out_dir / "viz" / f"K{k}"
    folder.mkdir(parents=True, exist_ok=True)
    data = dict(scene=scene, agent_mode=0, fine=fine, open=None, closed=res, k=k, arm=arm, seed=k * 100_000)
    with open(folder / f"scene_{scene:02d}.pkl", "wb") as fh:
        pickle.dump(data, fh)
    ex = SimpleNamespace(task=c["task"], agents=c["agents"])  # what `make_scene_viz` reads of an example
    written = make_scene_viz(ex, data, folder, f"K{k}_{arm}")
    print(f"  K={k} {arm}: returned {res.returned}, collision {res.collision}, reached {res.reached_goal}, "
          f"arrival {res.arrival_time}, wrote {', '.join(p.name for p in written)}", flush=True)
    return written


def load_trials(out_dir: Path, loop: str = "closed") -> Dict[int, List[Dict]]:
    """The finished trials of one loop by K (records without a `loop` key are closed loop: the original sweep)."""
    by_k: Dict[int, List[Dict]] = {}
    for path in sorted(glob.glob(str(out_dir / "trials*.jsonl"))):
        with open(path) as fh:
            for line in fh:
                t = json.loads(line)
                if t.get("loop", "closed") == loop:
                    by_k.setdefault(t["k"], []).append(t)
    return by_k


def plot_conditional_coverage(by_k: Dict[int, List[Dict]], output_path: Path) -> None:
    """Histogram per K of the per-trial path coverage (calibration draw fixed), per arm. No Beta reference (downstream
    of simplification, partition and rounding); trials without a returned plan are excluded. With few scenes per trial,
    binomial noise dominates: read it as a check on the tail."""
    ks = sorted(by_k)
    target = 1.0 - DELTA
    n_j = max(t["n_scenes"] for k in ks for t in by_k[k])
    width = 1.0 / n_j if n_j <= 10 else 0.02
    bins = np.arange(-width / 2, 1.0 + width, width)
    fig, axes = plt.subplots(len(ks), 1, figsize=(7.5, 2.9 * len(ks)), sharex=True, squeeze=False)
    lowest = target
    for ax, k in zip(axes[:, 0], ks):
        for arm in ARMS:
            vals = np.array([t["arms"][arm]["collision_free"] / t["arms"][arm]["returned"]
                             for t in by_k[k] if arm in t["arms"] and t["arms"][arm]["returned"] > 0], dtype=float)
            if vals.size == 0:
                continue
            lowest = min(lowest, float(vals.min()))
            ax.hist(vals, bins=bins, weights=np.full(vals.size, 1.0 / vals.size), alpha=0.45, color=pal.ARM_COLORS[arm],
                    label=f"{pal.ARM_LABELS[arm]} ({vals.size}/{len(by_k[k])} trials with a plan, mean {vals.mean():.3f}, "
                          f"min {vals.min():.2f})")
        ax.axvline(target, color=pal.REFERENCE_LINE, linestyle=":", alpha=0.8, label=pal.ARM_LABELS["target"])
        ax.set_ylabel(f"$n_O = {k}$\nfraction of trials")  # panel label: the panels have no titles
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7, loc="upper left")
    axes[-1, 0].set_xlim(max(-width / 2, lowest - 2 * width), 1.0 + width / 2)
    axes[-1, 0].set_xlabel(f"conditional empirical PATH coverage $CEC_n$ (J = {n_j} scenes per calibration draw)")
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot(by_k: Dict[int, List[Dict]], out_dir: Path) -> None:
    """Collision-free executions / returned plans per arm and K (95 % Wilson interval), n written at every point,
    "no plan" where nothing was returned."""
    ks = sorted(by_k)
    arms = ["joint", "bonferroni", "naive", "bonferroni_kp"]  # legend order of the open-loop figure
    counts = {}
    for arm in arms:
        counts[arm] = {}
        for k in ks:
            free = sum(t["arms"][arm]["collision_free"] for t in by_k[k] if arm in t["arms"])
            returned = sum(t["arms"][arm]["returned"] for t in by_k[k] if arm in t["arms"])
            counts[arm][k] = (free, returned, returned)
    n_scenes = {sum(t.get("n_scenes", M_SCENES) for t in by_k[k]) for k in ks}
    per_k = f"{n_scenes.pop()} scenes per $n_O$" if len(n_scenes) == 1 else "scenes per $n_O$ vary"
    note = f"({per_k}, one execution per scene)"
    plot_path_coverage_vs_k(counts, out_dir / "path_coverage_vs_K.png", target=1 - DELTA, note=note, arms=arms)
    plot_conditional_coverage(by_k, out_dir / "conditional_path_coverage.png")
    for k in ks:
        n = len(by_k[k])
        parts = []
        for arm in ARMS:
            free = sum(t["arms"][arm]["collision_free"] for t in by_k[k] if arm in t["arms"])
            ret = sum(t["arms"][arm]["returned"] for t in by_k[k] if arm in t["arms"])
            parts.append(f"{arm} {free}/{ret}")
        sat = sum(t.get("saturated", False) for t in by_k[k]), sum(t.get("saturated_kp", False) for t in by_k[k])
        print(f"K={k} ({n} trials): collision-free / returned: " + ", ".join(parts)
              + f"  saturated (bonferroni, bonferroni_kp): {sat}")


def plot_ol_vs_cl(cl: Dict[int, List[Dict]], ol: Dict[int, List[Dict]], out_dir: Path) -> None:
    """Open vs. closed loop on the same calibration draws and scenes (trials both loops finished), as two figures
    path_coverage_same_scenes_ol.png and path_coverage_same_scenes_cl.png with a shared y axis."""
    ks = sorted(set(cl) & set(ol))
    if not ks:
        return
    seeds = {k: {t["seed"] for t in cl[k]} & {t["seed"] for t in ol[k]} for k in ks}
    arms = [("joint", "joint"), ("bonferroni", "bonferroni"), ("naive", "naive"), ("bonferroni_kp", "bonferroni_kt")]
    counts = {"closed": {}, "open": {}}
    for loop, by_k in (("closed", cl), ("open", ol)):
        for cl_arm, ol_arm in arms:
            arm = cl_arm if loop == "closed" else ol_arm
            counts[loop][arm] = {}
            for k in ks:
                rows = [t["arms"][arm] for t in by_k[k] if t["seed"] in seeds[k] and arm in t["arms"]]
                ret = sum(a["returned"] for a in rows)
                counts[loop][arm][k] = (sum(a["collision_free"] for a in rows), ret, ret)
    lows = [wilson(f, e)[0] for c in counts.values() for per_k in c.values() for f, e, _ in per_k.values() if e]
    ylim_low = max(0.0, min(lows + [1 - DELTA]) - 0.06)
    n_scenes = sorted({sum(t["n_scenes"] for t in cl[k] if t["seed"] in seeds[k]) for k in ks})
    note = f"({'/'.join(map(str, n_scenes))} scenes per $n_O$, the same scenes in both loops)"
    for loop, name, title in (("open", "ol", "Open loop"), ("closed", "cl", "Closed loop")):
        plot_path_coverage_vs_k(counts[loop], out_dir / f"path_coverage_same_scenes_{name}.png", target=1 - DELTA,
                                note=note, arms=list(counts[loop]), title="", ylim_low=ylim_low,
                                figsize=(6, 5))
    for k in ks:
        parts = [f"{cl_arm}: OL {counts['open'][ol_arm][k][0]}/{counts['open'][ol_arm][k][2]}, "
                 f"CL {counts['closed'][cl_arm][k][0]}/{counts['closed'][cl_arm][k][2]}" for cl_arm, ol_arm in arms]
        print(f"K={k} ({len(seeds[k])} common trials), collision-free / returned: " + "; ".join(parts))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--k", type=int, nargs="*", default=None)
    parser.add_argument("--trials", type=int, default=N_TRIALS)
    parser.add_argument("--scenes", type=int, default=M_SCENES)
    parser.add_argument("--tag", default="")
    parser.add_argument("--block", type=int, default=0, help="run only the trials i with i %% n_blocks == block")
    parser.add_argument("--n-blocks", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--replot", action="store_true")
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--viz", action="store_true", help="one example scene per K for the results site (no stats)")
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    parser.add_argument("--loop", choices=["closed", "open"], default="closed",
                        help="open: the open-loop design on the same data and scenes (trials_open*.jsonl)")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.viz:
        for k in args.k or K_VALUES:
            viz_example(k, args.out)
        return
    if not args.replot:
        ks = args.k or ([1] if args.validate else K_VALUES)
        n_trials, n_scenes = (1, 2) if args.validate else (args.trials, args.scenes)
        path = args.out / f"trials{'_open' if args.loop == 'open' else ''}{args.tag}.jsonl"
        done = ({(t["k"], t["seed"]) for ts in load_trials(args.out, args.loop).values() for t in ts}
                if args.resume else set())
        for k in ks:
            for i in range(n_trials):
                seed = k * 100_000 + i
                if (k, seed) in done or i % args.n_blocks != args.block:
                    continue
                print(f"=== [{args.loop}] K={k} trial {i + 1}/{n_trials}", flush=True)
                t = trial(k, seed, n_scenes, loop=args.loop)
                with open(path, "a") as fh:
                    fh.write(json.dumps(t) + "\n")
                    fh.flush()
                    os.fsync(fh.fileno())
    by_k = load_trials(args.out)
    if by_k:
        plot(by_k, args.out)
    open_by_k = load_trials(args.out, "open")
    if by_k and open_by_k:
        plot_ol_vs_cl(by_k, open_by_k, args.out)


if __name__ == "__main__":
    main()
