"""Propagation between anchors (Sec. 7.2.1) on the fork dataset: two-sided propagation over every (left, right)
cluster pair (Remark 5.4.4, `run_fork_pipeline_option1`) vs. forward-only propagation (Sec. 5.4.3,
`run_fork_pipeline_option3`). Both use per-timestep calibration (5.7)-(5.13). Writes the tubes to
`outputs/compare_guarantee_options/option1/` and `.../option3/`; `--compare-indicators` reports slab and hyperplane
counts, graph size and build time, and tube volume per interval. `--plan` also plans against each tube.

    python -m examples.toy_example.compare_guarantee_options
    python -m examples.toy_example.compare_guarantee_options --compare-indicators
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import List, Tuple

import matplotlib
matplotlib.use("Agg")  # headless backend before any other matplotlib import
# (a Tk backend crashed when sklearn worker threads touched it)

import numpy as np

from conformal_gcs import geometry
from conformal_gcs.planning.gcs_backend import AugmentedGCSPlanner, build_partitioned_raw_gcs
from conformal_gcs.visualization.free_space_debug import render_obstacle_prediction_snapshots
from conformal_gcs.visualization.labels import example_title
from conformal_gcs.visualization.spacetime_plot_3d import render_obstacle_prediction_3d, render_spacetime_plot

from .fork_scenario import SCENARIO, run_fork_pipeline_option1, run_fork_pipeline_option3

OUTPUT_DIR = Path(__file__).resolve().parents[2] / "outputs" / "compare_guarantee_options"

PLANNER_KWARGS = {
    "partition_by_interval": True,
    "debug_free_space_snapshots": False,
    "max_rounded_paths": 2000,
    "preprocessing": True,
    "rounding_strategy": "dijkstra-flow",
    "rounding_kwargs": {"k": 500},
    "speed_limit": 6.5,
}


def _world_calibration_points(scenario, predictor, Z_cal_1_by_mode, Z_cal_2_by_mode) -> np.ndarray:
    """World-frame calibration points (Dcal,1 and Dcal,2) from a pipeline result, `(n_trajectories, n_timesteps, 2)`."""
    mode_names = list(Z_cal_1_by_mode.keys())
    Z_relative = np.concatenate(
        [Z_cal_1_by_mode[m] for m in mode_names] + [Z_cal_2_by_mode[m] for m in mode_names], axis=0,
    )
    world_mean_future = geometry.rotate_translate(
        predictor.mean_future, scenario.obstacle_initial_heading, scenario.obstacle_initial_position,
    )
    return (
        geometry.rotate_translate(Z_relative, scenario.obstacle_initial_heading, np.zeros(2))
        + world_mean_future[None, :, :]
    )


def _build_and_render(
    option_name: str, real_slabs, calibration_coarse: np.ndarray, t_horizon: float,
) -> None:
    """Pre-planning preview of one option's tube, written to `OUTPUT_DIR/<option_name>/`."""
    option_dir = OUTPUT_DIR / option_name
    option_dir.mkdir(parents=True, exist_ok=True)

    obstacle_debug_dir = option_dir / "free_space_debug"
    obstacle_debug_times = sorted(
        {0.0, t_horizon} | {s.t_start for s in real_slabs} | {s.t_end for s in real_slabs}
    )
    obstacle_paths = render_obstacle_prediction_snapshots(
        str(obstacle_debug_dir), real_slabs, SCENARIO.field_bounds, SCENARIO.start, SCENARIO.goal, obstacle_debug_times,
        obstacle_vertices_local=SCENARIO.obstacle_vertices_local,
        obstacle_initial_position=SCENARIO.obstacle_initial_position,
        obstacle_initial_heading=SCENARIO.obstacle_initial_heading,
        bounding_slabs=real_slabs,
        calibration_coarse=calibration_coarse,
        calibration_tau_grid=SCENARIO.tau_grid,
    )
    print(f"    [{option_name}] wrote {len(obstacle_paths)} pre-planning obstacle-prediction snapshots to {obstacle_debug_dir}/")

    obstacle_3d_path = option_dir / "obstacle_prediction_3d.html"
    render_obstacle_prediction_3d(
        str(obstacle_3d_path), SCENARIO, real_slabs, t_horizon,
        calibration_coarse=calibration_coarse,
        title="",
    )
    print(f"    [{option_name}] wrote {obstacle_3d_path}")

    print(
        f"    [{option_name}] tube: {len(real_slabs)} slabs, "
        f"{sum(s.constraints.shape[0] for s in real_slabs)} hyperplane rows"
    )


def _plan(option_name: str, real_slabs, t_horizon: float) -> None:
    """Plans against one option's full tube with `PLANNER_KWARGS`; reports time and feasibility (slow: run on the
    cluster)."""
    option_dir = OUTPUT_DIR / option_name
    kwargs = dict(PLANNER_KWARGS)
    kwargs["debug_output_dir"] = str(option_dir / "free_space_debug")
    planner = AugmentedGCSPlanner(**kwargs)

    start_time = time.time()
    try:
        trajectory = planner.plan(SCENARIO.start, SCENARIO.goal, SCENARIO.field_bounds, real_slabs, t_horizon)
    except RuntimeError as exc:
        print(f"    [{option_name}] planning INFEASIBLE after {time.time() - start_time:.1f}s ({exc})")
        return
    print(f"    [{option_name}] planning succeeded in {time.time() - start_time:.1f}s")

    plot_path = option_dir / "planned_trajectory.html"
    render_spacetime_plot(str(plot_path), SCENARIO, None, real_slabs, trajectory, bounding_slabs=real_slabs,
                          title=example_title("open", "Fork", option_name))
    print(f"    [{option_name}] wrote {plot_path}")


def _tube_cross_section_area(slabs, t: float, grid_res: int = 300) -> float:
    """Union area of the slabs active at `t` on a deterministic grid (overlaps counted once)."""
    x0, x1, y0, y1 = SCENARIO.field_bounds
    xs = np.linspace(x0, x1, grid_res)
    ys = np.linspace(y0, y1, grid_res)
    X, Y = np.meshgrid(xs, ys)
    points = np.stack([X.ravel(), Y.ravel()], axis=1)  # (n_points, 2)
    covered = np.zeros(points.shape[0], dtype=bool)

    for slab in slabs:
        if not (slab.t_start - 1e-9 <= t <= slab.t_end + 1e-9):
            continue
        sliced = geometry.slice_hrep_at_t(slab.constraints, t)
        if sliced is None:
            continue
        A2, b2 = sliced
        if A2.shape[0] == 0:
            continue
        inside = np.all(points @ A2.T <= b2[None, :] + 1e-9, axis=1)
        covered |= inside

    cell_area = ((x1 - x0) / (grid_res - 1)) * ((y1 - y0) / (grid_res - 1))
    return float(covered.sum()) * cell_area


def _graph_build_stats(slabs, t_horizon: float) -> Tuple[float, int, int]:
    """`(build_time, n_free_cells, n_edges)` of `build_partitioned_raw_gcs` only, without solving."""
    start_time = time.time()
    raw_gcs, _partitions = build_partitioned_raw_gcs(
        SCENARIO.field_bounds, t_horizon, slabs,
        method="gurobi", max_solutions=2000, use_reference_leaves_to_gcs=False, merge_level=2,
    )
    build_time = time.time() - start_time
    return build_time, len(raw_gcs.vertices), len(raw_gcs.edges)


def _tube_size_per_interval(slabs, tau_grid: np.ndarray, n_samples_per_interval: int = 15) -> List[float]:
    """Tube volume per interval (trapezoidal in t); interval 0 is `[0, tau_1]`."""
    volumes = []
    prev_t = 0.0
    for tau in tau_grid:
        ts = np.linspace(prev_t, float(tau), n_samples_per_interval)
        areas = np.array([_tube_cross_section_area(slabs, t) for t in ts])
        volumes.append(float(np.trapz(areas, ts)))
        prev_t = float(tau)
    return volumes


def _slab_stats(slabs) -> Tuple[int, int]:
    """`(n_slabs, n_hyperplane_rows)`."""
    return len(slabs), sum(s.constraints.shape[0] for s in slabs)


def compare_option1_option3() -> None:
    """Two-sided (reference) vs. forward-only propagation at N = 5: slab and row counts, graph size and build time,
    and tube volume per interval and in total. The tubes agree at the anchors and differ inside the intervals."""
    t_horizon = float(SCENARIO.tau_grid[-1])

    print("=== Option 1 (mismatched modes), native N=5 ===")
    option1_result = run_fork_pipeline_option1(verbose=False)
    option1_slabs = option1_result.slabs
    option1_n_slabs, option1_n_rows = _slab_stats(option1_slabs)
    option1_volumes = _tube_size_per_interval(option1_slabs, SCENARIO.tau_grid)
    option1_size = sum(option1_volumes)
    option1_build_time, option1_n_cells, option1_n_edges = _graph_build_stats(option1_slabs, t_horizon)
    print(f"    slabs: {option1_n_slabs}, hyperplane rows: {option1_n_rows}")
    print(f"    free cells: {option1_n_cells}, edges: {option1_n_edges}, graph build time: {option1_build_time:.2f}s")
    print(f"    volume per interval: {['%.2f' % v for v in option1_volumes]}")
    print(f"    total volume: {option1_size:.2f}\n")

    print("=== Option 3 (forward-only), SAME native N=5 (directly comparable, interval by interval) ===")
    option3_native_result = run_fork_pipeline_option3(verbose=False)
    option3_native_slabs = option3_native_result.slabs
    option3_native_n_slabs, option3_native_n_rows = _slab_stats(option3_native_slabs)
    option3_native_volumes = _tube_size_per_interval(option3_native_slabs, SCENARIO.tau_grid)
    option3_native_size = sum(option3_native_volumes)
    option3_native_build_time, option3_native_n_cells, option3_native_n_edges = _graph_build_stats(
        option3_native_slabs, t_horizon,
    )
    print(f"    slabs: {option3_native_n_slabs}, hyperplane rows: {option3_native_n_rows}")
    print(
        f"    free cells: {option3_native_n_cells}, edges: {option3_native_n_edges}, "
        f"graph build time: {option3_native_build_time:.2f}s"
    )
    print(f"    volume per interval: {['%.2f' % v for v in option3_native_volumes]}")
    print(f"    total volume: {option3_native_size:.2f}")
    per_interval_ratio = [o3 / o1 if o1 > 1e-9 else float("nan") for o1, o3 in zip(option1_volumes, option3_native_volumes)]
    print(f"    ratio vs Option 1, per interval: {['%.2f' % r for r in per_interval_ratio]}")
    print(f"    ratio vs Option 1, total: {option3_native_size / option1_size:.2f}x\n")


def main(plan: bool = False) -> None:
    t_horizon = float(SCENARIO.tau_grid[-1])
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=== Option 1 (mismatched modes) ===")
    option1_result = run_fork_pipeline_option1()
    option1_calibration = _world_calibration_points(
        SCENARIO, option1_result.predictor, option1_result.Z_cal_1_by_mode, option1_result.Z_cal_2_by_mode,
    )
    _build_and_render("option1", option1_result.slabs, option1_calibration, t_horizon)
    print(f"    [option1] empirical coverage: {option1_result.empirical_coverage:.3f}")
    if plan:
        _plan("option1", option1_result.slabs, t_horizon)

    print("=== Option 3 (forward-only propagation) ===")
    option3_result = run_fork_pipeline_option3()
    option3_calibration = _world_calibration_points(
        SCENARIO, option3_result.predictor, option3_result.Z_cal_1_by_mode, option3_result.Z_cal_2_by_mode,
    )
    _build_and_render("option3", option3_result.slabs, option3_calibration, t_horizon)
    print(f"    [option3] empirical coverage: {option3_result.empirical_coverage:.3f}")
    if plan:
        _plan("option3", option3_result.slabs, t_horizon)

    if not plan:
        print(f"planner_kwargs ready for later use: {PLANNER_KWARGS}")
        print("re-run with --plan to actually solve each option (expect tens of minutes to hours PER option -- cluster only)")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--plan", action="store_true",
        help="also run AugmentedGCSPlanner.plan() against each option's tube (expensive -- cluster only)",
    )
    parser.add_argument(
        "--compare-indicators", action="store_true",
        help=(
            "skip the main comparison; instead report Option 1 vs Option 3's tube/graph indicators "
            "(slabs, hyperplane rows, free cells, edges, build time, per-interval and total volume) at their "
            "native resolution (see compare_option1_option3's own docstring)"
        ),
    )
    args = parser.parse_args()
    if args.compare_indicators:
        compare_option1_option3()
    else:
        main(plan=args.plan)
