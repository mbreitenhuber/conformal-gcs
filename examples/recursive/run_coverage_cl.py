"""Closed-loop coverage vs K (Sec. 7.3.2): statistics only, no planning.

K agents with their own predictors; an agent's score is the max over the pairs (k, s) (6.3). Arms at the same target
1 - delta: naive (each agent at delta, invalid jointly), joint (one quantile of the max over agents (5.12)),
bonferroni (delta / K), bonferroni_kp (delta / (K |P|) per agent and pair). |P| = 12 (6 anchors, 3 replanning steps).

    python -m examples.recursive.run_coverage_cl                    # K = 1, 2, 4, 8; 50 trials each
    python -m examples.recursive.run_coverage_cl --k 4 --trials 50  # one K (Slurm array task)
    python -m examples.recursive.run_coverage_cl --replot

Trials are appended to `outputs/recursive_coverage/trials*.jsonl` (`--resume`, one `--tag` per parallel job).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
import numpy as np
from conformal_region_designer.clustering import MeanShiftClustering
from conformal_region_designer.utils import conformalized_quantile

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from conformal_gcs.config import CalibrationConfig  # noqa: E402
from conformal_gcs.recursive.calibration_cl import fit_agent_scores  # noqa: E402
from conformal_gcs.recursive.dynamics import AgentSpec, BranchMode, simulate_scenes  # noqa: E402
from conformal_gcs.visualization import palette as pal  # noqa: E402

OUT_DIR = Path("outputs/recursive_coverage")
DELTA = 0.1
K_VALUES = [1, 2, 4, 8]
N_TRIALS = 50
N_ANCHOR, N_REPLAN, DT, SUBSTEPS = 6, 3, 1.0, 10
DCAL1_SIZE = 30  # shape fitting (the expensive part) -- unchanged from the open-loop experiment
DCAL2_SIZE = 1000  # quantile computation: cheap; large enough that Bonferroni over (agent, pair) never saturates at K = 8
N_TRAIN = 120
N_CHECK = 2000
ARMS = ["naive", "joint", "bonferroni", "bonferroni_kp"]
PLOT_ORDER = ["joint", "bonferroni", "naive", "bonferroni_kp"]  # legend order as in the open-loop plots
CALM = dict(speed_noise_std=0.04, heading_noise_std=0.02)
NOISY = dict(speed_noise_std=0.20, heading_noise_std=0.10)


def make_agents(k: int, t_branch: float = 1.5, branch_angle: float = 0.9) -> List[AgentSpec]:
    """K forking agents, noise interpolated from calm (agent 0) to noisy (agent K - 1)."""
    out = []
    for frac in np.linspace(0.0, 1.0, k):
        noise = {key: CALM[key] + frac * (NOISY[key] - CALM[key]) for key in CALM}
        out.append(AgentSpec(
            start=np.array([5.0, 10.0]), heading0=0.0, speed=1.0, speed_max=1.4, t_branch=t_branch,
            modes=[BranchMode("up", +branch_angle), BranchMode("straight", 0.0), BranchMode("down", -branch_angle)],
            **noise,
        ))
    return out


def cal_config(seed: int) -> CalibrationConfig:
    return CalibrationConfig(
        delta=DELTA, n_trajectories_per_mode=DCAL1_SIZE + DCAL2_SIZE, n_train_per_mode=N_TRAIN,
        cal_split_fraction=DCAL1_SIZE / (DCAL1_SIZE + DCAL2_SIZE), seed=seed,
        clustering=MeanShiftClustering(bandwidth=1.0),
    )


def trial(k: int, trial_seed: int) -> Dict:
    """One trial: fresh calibration and check data for K agents; the four arms' joint coverage and diagnostics."""
    level = 1.0 - DELTA
    fits = []
    for i, spec in enumerate(make_agents(k)):
        s = trial_seed * 1000 + i
        train = simulate_scenes(spec, N_TRAIN, s + 1, N_ANCHOR, DT, SUBSTEPS)
        cal = simulate_scenes(spec, DCAL1_SIZE + DCAL2_SIZE, s, N_ANCHOR, DT, SUBSTEPS)
        check = simulate_scenes(spec, N_CHECK, s + 5000, N_ANCHOR, DT, SUBSTEPS)
        fits.append(fit_agent_scores(train, train.mode, cal, check, N_ANCHOR, N_REPLAN, cal_config(s)))
    n_cal = fits[0].pooled_cal2.shape[0]
    n_pairs = fits[0].raw_cal2.shape[1]
    cal_scores = [f.pooled_cal2 for f in fits]
    check_scores = [f.pooled_check for f in fits]

    q = conformalized_quantile(n_cal, level)
    naive_t = [float(np.quantile(c, q)) for c in cal_scores]
    naive_ok = np.logical_and.reduce([c <= t for c, t in zip(check_scores, naive_t)])

    joint_t = float(np.quantile(np.maximum.reduce(cal_scores), q))
    joint_ok = np.maximum.reduce(check_scores) <= joint_t

    raw_b = conformalized_quantile(n_cal, 1.0 - DELTA / k)
    bonf_t = [float(np.quantile(c, min(1.0, raw_b))) for c in cal_scores]
    bonf_ok = np.logical_and.reduce([c <= t for c, t in zip(check_scores, bonf_t)])

    raw_kp = conformalized_quantile(n_cal, 1.0 - DELTA / (k * n_pairs))
    kp_t = [np.quantile(f.raw_cal2, min(1.0, raw_kp), axis=0) for f in fits]  # per agent (P,)
    kp_per_agent = [np.all(f.raw_check <= t[None, :], axis=1) for f, t in zip(fits, kp_t)]
    kp_ok = np.logical_and.reduce(kp_per_agent)

    return dict(
        k=k, seed=trial_seed, naive=float(naive_ok.mean()), joint=float(joint_ok.mean()),
        bonferroni=float(bonf_ok.mean()), bonferroni_kp=float(kp_ok.mean()),
        saturated=bool(raw_b > 1.0), saturated_kp=bool(raw_kp > 1.0),
        c_naive=naive_t, c_joint=joint_t, c_bonferroni=bonf_t,
        c_bonferroni_kp_eff=[float(np.mean(f.beta * t)) for f, t in zip(fits, kp_t)],
        own_joint=[float(np.mean(c <= joint_t)) for c in check_scores],
    )


def load_trials(out_dir: Path) -> Dict[int, List[Dict]]:
    by_k: Dict[int, List[Dict]] = {}
    for path in sorted(glob.glob(str(out_dir / "trials*.jsonl"))):
        with open(path) as fh:
            for line in fh:
                t = json.loads(line)
                by_k.setdefault(t["k"], []).append(t)
    return by_k


def _mean_se(values) -> Tuple[float, float]:
    v = np.asarray(values, dtype=float)
    return float(v.mean()), float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else 0.0


def plot_conditional_coverage(by_k: Dict[int, List[Dict]], output_path: Path) -> None:
    """Histogram of the per-trial conditional coverage on the check scenes, per K and arm; the Beta reference is drawn
    for the joint arm only."""
    from scipy.stats import beta as beta_dist

    ks = sorted(by_k)
    target = 1.0 - DELTA
    floor_term = int(np.floor((DCAL2_SIZE + 1) * DELTA))
    b1, b2 = float(DCAL2_SIZE + 1 - floor_term), float(floor_term)
    fig, axes = plt.subplots(len(ks), 1, figsize=(7.5, 2.9 * len(ks)), sharex=True, squeeze=False)
    for ax, k in zip(axes[:, 0], ks):
        vals = {arm: np.array([t[arm] for t in by_k[k]], dtype=float) for arm in ARMS}
        lo = min(v.min() for v in vals.values())
        bins = np.linspace(min(lo, target) - 0.02, 1.0, 45)
        for arm in PLOT_ORDER:
            ax.hist(vals[arm], bins=bins, density=True, alpha=0.45, color=pal.ARM_COLORS[arm],
                    label=f"{pal.ARM_LABELS[arm]} (mean {vals[arm].mean():.3f}, std {vals[arm].std():.3f})")
        xs = np.linspace(bins[0], 1.0, 1001)
        ax.plot(xs, beta_dist.pdf(xs, b1, b2), color=pal.ARM_COLORS["joint"], linestyle="--", linewidth=1.5,
                label=f"Beta({b1:.0f}, {b2:.0f})")
        ax.axvline(target, color=pal.REFERENCE_LINE, linestyle=":", alpha=0.8, label=pal.ARM_LABELS["target"])
        ax.set_ylabel(f"$n_O = {k}$\ndensity")  # panel label: the panels have no titles
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7, loc="upper left")
    axes[-1, 0].set_xlabel(f"conditional empirical coverage $CEC_n$ "
                           f"(N={len(by_k[ks[0]])} calibration draws, J={N_CHECK} test scenes each)")
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot(by_k: Dict[int, List[Dict]], out_dir: Path) -> None:
    ks = sorted(by_k)
    colors = pal.ARM_COLORS  # one colour + marker + line style per calibration arm (palette.py)
    fig, ax = plt.subplots(figsize=(7.5, 5))
    # same look as run_joint_coverage_experiment.plot_results
    for arm in ["joint", "bonferroni", "naive", "target", "bonferroni_kp"]:
        if arm == "target":
            ax.axhline(1 - DELTA, linestyle="--", color=pal.REFERENCE_LINE, alpha=0.7, label=pal.ARM_LABELS["target"])
            continue
        m = [_mean_se([t[arm] for t in by_k[k]]) for k in ks]
        ax.errorbar(ks, [a for a, _ in m], yerr=[1.96 * e for _, e in m], fmt=pal.arm_fmt(arm), capsize=3,
                    color=colors[arm], label=pal.ARM_LABELS[arm])
    ax.plot(ks, [max(0.0, 1 - DELTA * k) for k in ks], linestyle=":", color=pal.REFERENCE_LINE, alpha=0.6,
            label=r"union-bound floor ($1 - n_O\delta$)")
    ax.set_xscale("log", base=2)
    ax.set_xticks(ks)
    ax.set_xticklabels(ks)
    ax.set_xlabel(r"$n_O$ (number of agents)")
    ax.set_ylabel(f"empirical joint coverage (mean of {len(by_k[ks[0]])} trials, ±1.96 SE)")
    ax.set_title(r"Empirical Coverage across $n_O$")
    handles = dict(zip(*reversed(ax.get_legend_handles_labels())))  # matplotlib lists plain lines first: reorder
    order = [pal.ARM_LABELS[a] for a in ["joint", "bonferroni", "naive", "target", "bonferroni_kp"]]
    order.append(r"union-bound floor ($1 - n_O\delta$)")
    ax.legend([handles[label] for label in order], order, fontsize=8, loc="lower left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "coverage_vs_K.png", dpi=150)
    plt.close(fig)
    plot_conditional_coverage(by_k, out_dir / "conditional_coverage.png")
    for k in ks:
        n = len(by_k[k])
        sat = sum(t["saturated"] for t in by_k[k]), sum(t["saturated_kp"] for t in by_k[k])
        line = ", ".join(f"{arm} {np.mean([t[arm] for t in by_k[k]]):.3f}" for arm in ARMS)
        print(f"K={k} ({n} trials): {line}  [target {1 - DELTA:.3f}]  saturated (bonferroni, bonferroni_kp): {sat}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--k", type=int, nargs="*", default=None)
    parser.add_argument("--trials", type=int, default=N_TRIALS)
    parser.add_argument("--tag", default="", help="suffix of the trials file (one per parallel process)")
    parser.add_argument("--block", type=int, default=0, help="run only the trials i with i %% n_blocks == block")
    parser.add_argument("--n-blocks", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--replot", action="store_true")
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if not args.replot:
        ks = args.k or ([1] if args.validate else K_VALUES)
        n_trials = 2 if args.validate else args.trials
        path = args.out / f"trials{args.tag}.jsonl"
        done = {(t["k"], t["seed"]) for ts in load_trials(args.out).values() for t in ts} if args.resume else set()
        for k in ks:
            for i in range(n_trials):
                seed = k * 100_000 + i
                if (k, seed) in done or i % args.n_blocks != args.block:
                    continue
                t = trial(k, seed)
                with open(path, "a") as fh:
                    fh.write(json.dumps(t) + "\n")
                    fh.flush()
                    os.fsync(fh.fileno())
                print(f"K={k} trial {i + 1}/{n_trials}: " + ", ".join(f"{a} {t[a]:.3f}" for a in ARMS), flush=True)
    by_k = load_trials(args.out)
    if by_k:
        plot(by_k, args.out)


if __name__ == "__main__":
    main()
