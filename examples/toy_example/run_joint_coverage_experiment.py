"""Open-loop region coverage vs. the number of obstacles K (Sec. 7.2.2). Pure statistics, no planner.

K obstacles drift at a bounded speed interpolated from a calm to a noisy obstacle. Each trial calibrates them with
four strategies and checks the joint event "every obstacle covered at every anchor" on held-out scenes:
  - naive: every obstacle at level delta (valid only at 1 - K delta),
  - joint: one quantile of the score pooled over obstacles and timesteps (5.12),
  - bonferroni: every obstacle at level delta / K,
  - bonferroni_kt: every (obstacle, timestep) on its raw score at level delta / (K T).
The per-obstacle score is the per-timestep score (5.7)-(5.9). The fits are shared across strategies. Every trial also
records the thresholds and per-obstacle coverages (`conservativeness_vs_K.png`).

    python -m examples.toy_example.run_joint_coverage_experiment
    python -m examples.toy_example.run_joint_coverage_experiment --replot     # redraw from the saved results
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import beta as beta_dist
from conformal_region_designer.clustering import MeanShiftClustering
from conformal_region_designer.utils import conformalized_quantile

from conformal_gcs.config import CalibrationConfig, Mode, ScenarioConfig
from conformal_gcs.conformal.interval_calibration import fit_interval_beta, pooled_score, raw_timestep_scores
from conformal_gcs.conformal.pipeline import _fit_predictor_and_calibrator
from conformal_gcs.trajectory_generator import generate_drifting_batches, stack_modes
from conformal_gcs.visualization import palette as pal

from .scenario import FIELD_BOUNDS, GOAL, START
from .scenario import CLUSTERING_BANDWIDTH
from .two_key_two_door_room_joint_scenario import (
    KEY_A_MAX_DRIFT_SPEED as CALM_MAX_DRIFT_SPEED,
    KEY_B_MAX_DRIFT_SPEED as NOISY_MAX_DRIFT_SPEED,
)

# bounded-speed drift (generate_drifting_batches), speed bound interpolated from the calm key K1 to the noisy key K2
# of two_key_two_door_room_joint_scenario.py

OUTPUT_DIR = Path(__file__).resolve().parents[2] / "outputs" / "joint_coverage_experiment_drift"
RESULTS_PATH = OUTPUT_DIR / "results.json"

DELTA = 0.1  # target coverage 0.9
K_VALUES = [1, 2, 4, 8]
N_TRIALS = 50  # independent calibration draws per K
# Dcal,2 large enough that Bonferroni does not saturate at K = 8 (needs n_cal >= 79); Dcal,1 drives the fitting cost
DCAL1_SIZE = 30
DCAL2_SIZE = 200
N_TRAJECTORIES_PER_MODE = DCAL1_SIZE + DCAL2_SIZE
CAL_SPLIT_FRACTION = DCAL1_SIZE / N_TRAJECTORIES_PER_MODE
N_TRAIN_PER_MODE = 60  # fits the mean predictor h only
# held-out scenes per trial; large so that binomial noise is small against the calibration-draw spread
N_CHECK = 2000


def _drift_generator(max_drift_speed: float):
    """`generate_drifting_batches` with the speed bound fixed, in the `(scenario, n, seed)` form
    `pipeline._fit_predictor_and_calibrator` takes."""
    def gen(scenario: ScenarioConfig, n_per_batch: int, seed: int):
        return generate_drifting_batches(scenario, n_per_batch, max_drift_speed, seed)
    return gen


def _make_obstacle_configs(k: int, trial_seed: int) -> List[Tuple[ScenarioConfig, CalibrationConfig, float]]:
    """K obstacles with drift speed bound interpolated from the calm K1 (k = 1) to the noisy K2. Returns
    `(scenario, cal_cfg, max_drift_speed)` per obstacle."""
    fracs = np.linspace(0.0, 1.0, k)
    configs = []
    for i, frac in enumerate(fracs):
        max_drift_speed = CALM_MAX_DRIFT_SPEED + frac * (NOISY_MAX_DRIFT_SPEED - CALM_MAX_DRIFT_SPEED)
        position = np.array([2.0 + 2.0 * i, 10.0])  # cosmetic
        scenario = ScenarioConfig(
            field_bounds=FIELD_BOUNDS, start=START, goal=GOAL,
            obstacle_vertices_local=np.zeros((1, 2)),  # point obstacle
            obstacle_initial_position=position, obstacle_initial_heading=0.0,
            modes=[Mode("static", omega=0.0)],
            speed=0.0, heading_noise_std=0.0, speed_noise_std=0.0,
            dt_coarse=5.0, n_future_coarse=3, fine_substeps=32,
        )
        cal_cfg = CalibrationConfig(
            delta=DELTA, n_trajectories_per_mode=N_TRAJECTORIES_PER_MODE, n_train_per_mode=N_TRAIN_PER_MODE,
            cal_split_fraction=CAL_SPLIT_FRACTION,
            seed=trial_seed * 1000 + i,
            clustering=MeanShiftClustering(bandwidth=CLUSTERING_BANDWIDTH),
        )
        configs.append((scenario, cal_cfg, max_drift_speed))
    return configs


def _trial_coverage(k: int, trial_seed: int) -> Tuple[float, float, float, bool, dict]:
    """One trial: fresh calibration and held-out data for K obstacles. Returns `(naive_coverage, joint_coverage,
    bonferroni_coverage, bonferroni_saturated, diagnostics)`; `diagnostics` holds thresholds, per-obstacle coverages
    and the bonferroni_kt arm (`kt_coverage`, `kt_saturated`)."""
    configs = _make_obstacle_configs(k, trial_seed)
    coverage_level = 1.0 - DELTA

    cal_scores_list = []  # per obstacle: (N_cal,) pooled score on Dcal,2
    raw_cal_list, raw_check_list, beta_list = [], [], []
    check_scores_list = []  # per obstacle: (N_CHECK,) pooled score on held-out scenes
    for scenario, cal_cfg, max_drift_speed in configs:
        n_intervals = scenario.n_future_coarse - 1
        gen = _drift_generator(max_drift_speed)
        predictor, calibrator, Z_cal_1_by_mode, Z_cal_2_by_mode, mode_names = _fit_predictor_and_calibrator(
            scenario, cal_cfg, verbose=False, batch_generator=gen,
        )
        Z_cal_1 = np.concatenate([Z_cal_1_by_mode[m] for m in mode_names], axis=0)
        Z_cal_2 = np.concatenate([Z_cal_2_by_mode[m] for m in mode_names], axis=0)
        # per-timestep scores (5.7)-(5.9); forward-only propagation needs no mode alignment
        beta = fit_interval_beta(raw_timestep_scores(calibrator, n_intervals, Z_cal_1), coverage_level)
        R_cal2 = raw_timestep_scores(calibrator, n_intervals, Z_cal_2)  # (N_cal, T)
        cal_scores_list.append(pooled_score(R_cal2, beta))

        check_batches = gen(scenario, N_CHECK, cal_cfg.seed + 5000)
        Y_check, _ = stack_modes(check_batches)
        Z_check = predictor.residuals(Y_check)
        R_check = raw_timestep_scores(calibrator, n_intervals, Z_check)  # (N_CHECK, T)
        check_scores_list.append(pooled_score(R_check, beta))
        raw_cal_list.append(R_cal2)
        raw_check_list.append(R_check)
        beta_list.append(beta)

    n_cal = cal_scores_list[0].shape[0]

    # naive: every obstacle at its own quantile at level delta
    conf_delta = conformalized_quantile(n_cal, coverage_level)
    independent_targets = [float(np.quantile(cs, conf_delta)) for cs in cal_scores_list]
    independent_covered = np.ones(N_CHECK, dtype=bool)
    for target_k, check_scores in zip(independent_targets, check_scores_list):
        independent_covered &= (check_scores <= target_k)
    naive_joint_coverage = float(np.mean(independent_covered))

    # joint: one quantile of the max over obstacles and timesteps (5.12)
    real_scores = np.maximum.reduce(cal_scores_list)
    target_joint = float(np.quantile(real_scores, conf_delta))
    joint_check_max = np.maximum.reduce(check_scores_list)
    joint_coverage = float(np.mean(joint_check_max <= target_joint))

    # Bonferroni: every obstacle at level delta / k. The finite-sample level ceil((n+1) q) / n can exceed 1; it is
    # clipped to 1 and reported as saturated.
    raw_conf_delta_bonf = conformalized_quantile(n_cal, 1.0 - DELTA / k)
    conf_delta_bonf = min(1.0, raw_conf_delta_bonf)
    bonferroni_targets = [float(np.quantile(cs, conf_delta_bonf)) for cs in cal_scores_list]
    bonferroni_covered = np.ones(N_CHECK, dtype=bool)
    for target_k, check_scores in zip(bonferroni_targets, check_scores_list):
        bonferroni_covered &= (check_scores <= target_k)
    bonferroni_coverage = float(np.mean(bonferroni_covered))
    bonferroni_saturated = raw_conf_delta_bonf > 1.0

    # Bonferroni over obstacles and timesteps: one threshold per (obstacle, timestep) on the raw score at level
    # delta / (K T); beta_t cancels. Same saturation handling.
    n_timesteps = raw_cal_list[0].shape[1]
    raw_conf_kt = conformalized_quantile(n_cal, 1.0 - DELTA / (k * n_timesteps))
    conf_kt = min(1.0, raw_conf_kt)
    kt_targets = [np.quantile(R, conf_kt, axis=0) for R in raw_cal_list]  # per obstacle: (T,)
    kt_covered_per_obstacle = [
        np.all(R <= thr[None, :], axis=1) for R, thr in zip(raw_check_list, kt_targets)
    ]  # per obstacle: (N_CHECK,), covered at EVERY timestep
    kt_coverage = float(np.mean(np.logical_and.reduce(kt_covered_per_obstacle)))
    kt_saturated = bool(raw_conf_kt > 1.0)

    # per obstacle (0 = calmest); thresholds in score units, coverage marginal per obstacle
    diagnostics = {
        "c_naive": [float(c) for c in independent_targets],
        "c_joint": target_joint,
        "c_bonferroni": [float(c) for c in bonferroni_targets],
        "own_cov_joint": [float(np.mean(cs <= target_joint)) for cs in check_scores_list],
        "own_cov_bonferroni": [
            float(np.mean(cs <= t)) for cs, t in zip(check_scores_list, bonferroni_targets)
        ],
        # bonferroni_kt thresholds mapped to the pooled scale (beta_t C_{k,t}), averaged over timesteps
        "kt_coverage": kt_coverage,
        "kt_saturated": kt_saturated,
        "c_bonferroni_kt_eff": [float(np.mean(beta_list[i] * kt_targets[i])) for i in range(k)],
        "own_cov_bonferroni_kt": [float(m.mean()) for m in kt_covered_per_obstacle],
    }
    return naive_joint_coverage, joint_coverage, bonferroni_coverage, bonferroni_saturated, diagnostics


def run_experiment() -> dict:
    """`{k: (naive, joint, bonferroni, diagnostics)}` with per-trial coverages (length N_TRIALS) and per-trial
    diagnostics."""
    results = {}
    for k in K_VALUES:
        naive_list, joint_list, bonf_list, sat_list = [], [], [], []
        diag_lists = {}
        for trial in range(N_TRIALS):
            trial_seed = k * 100_000 + trial
            naive_cov, joint_cov, bonf_cov, bonf_sat, diag = _trial_coverage(k, trial_seed)
            for name, value in diag.items():
                diag_lists.setdefault(name, []).append(value)
            naive_list.append(naive_cov)
            joint_list.append(joint_cov)
            bonf_list.append(bonf_cov)
            sat_list.append(bonf_sat)
        naive_arr, joint_arr, bonf_arr = np.array(naive_list), np.array(joint_list), np.array(bonf_list)
        kt_list = diag_lists["kt_coverage"]
        kt_arr = np.array(kt_list)
        n_saturated = sum(sat_list)
        sat_note = f", BONFERRONI SATURATED in {n_saturated}/{N_TRIALS} trials (n_cal too small for delta/K)" if n_saturated else ""
        kt_sat = sum(diag_lists["kt_saturated"])
        kt_note = f", BONFERRONI(K*T) SATURATED in {kt_sat}/{N_TRIALS} trials" if kt_sat else ""
        print(f"K={k}: naive independent mean={naive_arr.mean():.3f} (std={naive_arr.std():.3f}, "
              f"SE={_standard_error(naive_list):.4f}), joint mean={joint_arr.mean():.3f} "
              f"(std={joint_arr.std():.3f}, SE={_standard_error(joint_list):.4f}), "
              f"bonferroni mean={bonf_arr.mean():.3f} (std={bonf_arr.std():.3f}, "
              f"SE={_standard_error(bonf_list):.4f}), bonferroni(K*T) mean={kt_arr.mean():.3f} "
              f"(std={kt_arr.std():.3f}, SE={_standard_error(kt_list):.4f})  "
              f"[target {1.0 - DELTA:.3f}]{sat_note}{kt_note}")
        d_joint, d_bonf = _threshold_increase(diag_lists)
        d_kt = _threshold_increase_kt(diag_lists)
        print(f"    conservativeness (mean threshold increase over naive, score units): "
              f"joint {np.mean(d_joint):+.4f}, bonferroni {np.mean(d_bonf):+.4f}, "
              f"bonferroni(K*T) {np.mean(d_kt):+.4f}; "
              f"obstacle 0 own coverage under joint C: {np.mean([c[0] for c in diag_lists['own_cov_joint']]):.3f}")
        results[k] = (naive_list, joint_list, bonf_list, diag_lists)
    return results


def _standard_error(values) -> float:
    """Standard error of the mean."""
    values = np.asarray(values, dtype=float)
    return float(values.std() / np.sqrt(len(values)))


def _kt_values(results: dict, k: int):
    """The fourth (fully split Bonferroni) arm's per-trial coverages for `k`, or None for results
    saved before that arm existed."""
    diag = results[k][3] if len(results[k]) > 3 else {}
    return diag.get("kt_coverage")


def _threshold_increase_kt(diag: dict):
    """Per-trial mean over obstacles of the fully split Bonferroni arm's effective pooled-scale
    threshold minus naive's, or None if the diagnostics predate that arm."""
    if "c_bonferroni_kt_eff" not in diag:
        return None
    c_naive = np.asarray(diag["c_naive"], dtype=float)
    return (np.asarray(diag["c_bonferroni_kt_eff"], dtype=float) - c_naive).mean(axis=1)


def plot_results(results: dict, output_path: Path) -> None:
    target = 1.0 - DELTA
    ks = K_VALUES
    naive_means = [np.mean(results[k][0]) for k in ks]
    joint_means = [np.mean(results[k][1]) for k in ks]
    bonf_means = [np.mean(results[k][2]) for k in ks]
    union_bound = [max(0.0, target - DELTA * (k - 1)) for k in ks]  # 1 - K delta, floor of naive

    fig, ax = plt.subplots(figsize=(7, 5))
    def arm_line(arm, ys, label):
        ax.plot(ks, ys, marker=pal.ARM_MARKERS[arm], linestyle=pal.ARM_LINESTYLES[arm], color=pal.ARM_COLORS[arm],
                label=label)

    # legend order and names shared with the path-coverage plot (palette.ARM_LEGEND_ORDER / ARM_LABELS)
    arm_line("joint", joint_means, pal.ARM_LABELS["joint"])
    arm_line("bonferroni", bonf_means, pal.ARM_LABELS["bonferroni"])
    arm_line("naive", naive_means, pal.ARM_LABELS["naive"])
    ax.axhline(target, linestyle="--", color=pal.REFERENCE_LINE, alpha=0.7, label=pal.ARM_LABELS["target"])
    if all(_kt_values(results, k) is not None for k in ks):
        arm_line("bonferroni_kt", [np.mean(_kt_values(results, k)) for k in ks], pal.ARM_LABELS["bonferroni_kt"])
    ax.plot(ks, union_bound, linestyle=":", color=pal.REFERENCE_LINE, alpha=0.6, label=r"union-bound floor ($1 - n_O\delta$)")

    ax.set_xscale("log", base=2)
    ax.set_xticks(ks)
    ax.set_xticklabels([str(k) for k in ks])
    ax.set_xlabel(r"$n_O$ (number of agents)")
    ax.set_ylabel(f"empirical joint coverage (mean of {N_TRIALS} trials)")
    ax.set_title(r"Empirical Coverage across $n_O$")
    ax.legend(fontsize=8, loc="lower left")
    ax.grid(alpha=0.3)
    fig.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _threshold_increase(diag: dict) -> Tuple[np.ndarray, np.ndarray]:
    """Per-trial mean over obstacles of `C_strategy,k - C_naive,k` for joint and Bonferroni."""
    c_naive = np.asarray(diag["c_naive"], dtype=float)
    c_joint = np.asarray(diag["c_joint"], dtype=float)[:, None]
    c_bonf = np.asarray(diag["c_bonferroni"], dtype=float)
    return (c_joint - c_naive).mean(axis=1), (c_bonf - c_naive).mean(axis=1)


def plot_conservativeness(results: dict, output_path: Path) -> None:
    """Left: mean threshold increase over naive in score units (an additive margin, (5.6)). Right: marginal coverage
    of the calmest and the noisiest obstacle under the joint threshold. Error bars: SE over trials."""
    ks = K_VALUES
    if any(len(results[k]) < 4 for k in ks):
        print("results predate the conservativeness diagnostics -- skipping plot_conservativeness "
              "(rerun without --replot to record them)")
        return

    target = 1.0 - DELTA
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(12, 4.8))

    d_joint = [_threshold_increase(results[k][3])[0] for k in ks]
    d_bonf = [_threshold_increase(results[k][3])[1] for k in ks]
    d_kt = [_threshold_increase_kt(results[k][3]) for k in ks]
    arms = [
        (d_joint, "joint", pal.ARM_LABELS["joint"]),
        (d_bonf, "bonferroni", pal.ARM_LABELS["bonferroni"]),
    ]
    if all(v is not None for v in d_kt):
        arms.append((d_kt, "bonferroni_kt", pal.ARM_LABELS["bonferroni_kt"] + ", pooled-scale equivalent"))
    for series, arm, label in arms:
        ax_l.errorbar(ks, [v.mean() for v in series], yerr=[_standard_error(v) for v in series],
                      marker=pal.ARM_MARKERS[arm], linestyle=pal.ARM_LINESTYLES[arm], color=pal.ARM_COLORS[arm],
                      capsize=3, label=label)
    ax_l.axhline(0.0, linestyle="--", color=pal.ARM_COLORS["naive"], alpha=0.7, label=pal.ARM_LABELS["naive"] + " (reference)")
    ax_l.set_ylabel("C_strategy - C_naive (score units)")
    ax_l.set_title("Conservativeness: how much larger than naive")

    own_joint = {k: np.asarray(results[k][3]["own_cov_joint"], dtype=float) for k in ks}
    own_bonf = {k: np.asarray(results[k][3]["own_cov_bonferroni"], dtype=float) for k in ks}
    calm = [own_joint[k][:, 0] for k in ks]
    ax_r.errorbar(ks, [v.mean() for v in calm], yerr=[_standard_error(v) for v in calm],
                  marker="o", color=pal.ARM_COLORS["joint"], capsize=3, label=pal.ARM_LABELS["joint"] + ": calmest obstacle")
    noisy_ks = [k for k in ks if k >= 2]
    noisy = [own_joint[k][:, -1] for k in noisy_ks]
    # same arm (joint) as the calmest obstacle: same colour, told apart by marker + line style
    ax_r.errorbar(noisy_ks, [v.mean() for v in noisy], yerr=[_standard_error(v) for v in noisy],
                  marker="s", linestyle="--", color=pal.ARM_COLORS["joint"], capsize=3,
                  label=pal.ARM_LABELS["joint"] + ": noisiest obstacle")
    bonf_mean = [own_bonf[k].mean(axis=1) for k in ks]
    ax_r.errorbar(ks, [v.mean() for v in bonf_mean], yerr=[_standard_error(v) for v in bonf_mean],
                  marker=pal.ARM_MARKERS["bonferroni"], color=pal.ARM_COLORS["bonferroni"], linestyle="--", capsize=3,
                  label=pal.ARM_LABELS["bonferroni"] + ": mean over agents")
    if all("own_cov_bonferroni_kt" in results[k][3] for k in ks):
        own_kt = [np.asarray(results[k][3]["own_cov_bonferroni_kt"], dtype=float).mean(axis=1) for k in ks]
        ax_r.errorbar(ks, [v.mean() for v in own_kt], yerr=[_standard_error(v) for v in own_kt],
                      marker=pal.ARM_MARKERS["bonferroni_kt"], color=pal.ARM_COLORS["bonferroni_kt"], linestyle="--",
                      capsize=3, label=pal.ARM_LABELS["bonferroni_kt"] + ": mean over agents")
    ax_r.axhline(target, linestyle="--", color=pal.REFERENCE_LINE, alpha=0.7, label=pal.ARM_LABELS["target"])
    ax_r.set_ylabel("per-obstacle marginal coverage")
    ax_r.set_title("Over-coverage of quiet obstacles under the shared threshold")

    for ax in (ax_l, ax_r):
        ax.set_xscale("log", base=2)
        ax.set_xticks(ks)
        ax.set_xticklabels([str(k) for k in ks])
        ax.set_xlabel(r"$n_O$ (number of agents)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _beta_reference(n_cal: int, delta: float) -> Tuple[float, float]:
    """Parameters of the Beta law of the calibration-conditional coverage, `Beta(n+1-l, l)` with
    `l = floor((n+1) delta)` and n = DCAL2_SIZE."""
    floor_term = int(np.floor((n_cal + 1) * delta))
    return float(n_cal + 1 - floor_term), float(floor_term)


def plot_conditional_coverage(results: dict, output_path: Path) -> None:
    """Histogram of the conditional coverage over the calibration draws, per K and strategy. The Beta reference is
    drawn for the joint strategy only: it is the only one that is a single split-conformal event at level 1 - delta."""
    ks = K_VALUES
    target = 1.0 - DELTA
    series = [
        (pal.ARM_LABELS["joint"], 1, pal.ARM_COLORS["joint"]),
        (pal.ARM_LABELS["bonferroni"], 2, pal.ARM_COLORS["bonferroni"]),
        (pal.ARM_LABELS["naive"], 0, pal.ARM_COLORS["naive"]),
    ]
    if all(_kt_values(results, k) is not None for k in ks):
        series.append((pal.ARM_LABELS["bonferroni_kt"], "kt", pal.ARM_COLORS["bonferroni_kt"]))
    b1, b2 = _beta_reference(DCAL2_SIZE, DELTA)

    def arm_values(k, idx):
        return results[k][3]["kt_coverage"] if idx == "kt" else results[k][idx]

    fig, axes = plt.subplots(len(ks), 1, figsize=(7.5, 2.9 * len(ks)), sharex=True)
    axes = np.atleast_1d(axes)
    for ax, k in zip(axes, ks):
        lo = min(min(arm_values(k, idx)) for _label, idx, _c in series)
        bins = np.linspace(min(lo, target) - 0.02, 1.0, 45)
        for label, idx, color in series:
            values = np.asarray(arm_values(k, idx), dtype=float)
            ax.hist(values, bins=bins, density=True, alpha=0.45, color=color,
                    label=f"{label} (mean {values.mean():.3f}, std {values.std():.3f})")
        xs = np.linspace(bins[0], 1.0, 1001)
        ax.plot(xs, beta_dist.pdf(xs, b1, b2), color=pal.ARM_COLORS["joint"], linestyle="--", linewidth=1.5,
                label=f"Beta({b1:.0f}, {b2:.0f})")
        ax.axvline(target, color=pal.REFERENCE_LINE, linestyle=":", alpha=0.8, label=pal.ARM_LABELS["target"])
        ax.set_ylabel(f"$n_O = {k}$\ndensity")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7, loc="upper left")

    axes[-1].set_xlabel(
        f"conditional empirical coverage $CEC_n$ "
        f"(N={N_TRIALS} calibration draws, J={N_CHECK} test scenes each)"
    )
    fig.tight_layout(rect=(0, 0, 1, 0.98))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _config_snapshot() -> dict:
    """Constants that determine the results, saved with them so that --replot can warn about a mismatch."""
    return {
        "K_VALUES": K_VALUES, "N_TRIALS": N_TRIALS, "DELTA": DELTA,
        "DCAL1_SIZE": DCAL1_SIZE, "DCAL2_SIZE": DCAL2_SIZE, "N_CHECK": N_CHECK,
        "STRATEGIES": ["naive", "joint", "bonferroni", "bonferroni_kt"],
    }


def save_results(results: dict, path: Path) -> None:
    """Saves the per-trial results and the config."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"config": _config_snapshot(), "results": {str(k): v for k, v in results.items()}}
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)


def load_results(path: Path) -> dict:
    """Loads `save_results` output; warns if the config differs from the current constants."""
    with open(path) as f:
        payload = json.load(f)
    saved_config = payload["config"]
    current_config = _config_snapshot()
    if saved_config != current_config:
        print(f"WARNING: {path} was generated with different settings than this script's current constants:")
        print(f"    saved:   {saved_config}")
        print(f"    current: {current_config}")
        print("    Replotting the SAVED data anyway -- rerun without --replot to regenerate with current settings.")
    return {int(k): v for k, v in payload["results"].items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--replot", action="store_true",
        help=f"skip the (multi-hour) experiment and just re-plot the results already saved at {RESULTS_PATH}",
    )
    args = parser.parse_args()

    if args.replot:
        print(f"loading saved results from {RESULTS_PATH} (skipping run_experiment())...")
        results = load_results(RESULTS_PATH)
    else:
        results = run_experiment()
        save_results(results, RESULTS_PATH)
        print(f"wrote {RESULTS_PATH}")

    coverage_path = OUTPUT_DIR / "coverage_vs_K.png"
    plot_results(results, coverage_path)
    print(f"wrote {coverage_path}")

    conditional_path = OUTPUT_DIR / "conditional_coverage.png"
    plot_conditional_coverage(results, conditional_path)
    print(f"wrote {conditional_path}")

    conservativeness_path = OUTPUT_DIR / "conservativeness_vs_K.png"
    plot_conservativeness(results, conservativeness_path)
    print(f"wrote {conservativeness_path}")


if __name__ == "__main__":
    main()
