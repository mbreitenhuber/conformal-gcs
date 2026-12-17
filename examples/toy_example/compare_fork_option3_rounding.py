"""Compares the rounding heuristics ("dijkstra", "dijkstra-flow", "dijkstra-turning", and "none" = Drake's native
randomized rounding) on the forward-only tube (Sec. 5.4.3) of the fork dataset. Builds the tube once, then plans once
per strategy and reports time, feasibility and path length.

    python -m examples.toy_example.compare_fork_option3_rounding
"""
from __future__ import annotations

import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # headless backend, before any other matplotlib import

import numpy as np

from conformal_gcs.planning.gcs_backend import AugmentedGCSPlanner
from conformal_gcs.visualization.labels import example_title
from conformal_gcs.visualization.spacetime_plot_3d import render_spacetime_plot

from .fork_scenario import SCENARIO, run_fork_pipeline_option3

OUTPUT_DIR = Path(__file__).resolve().parents[2] / "outputs" / "compare_fork_option3_rounding"

ROUNDING_STRATEGIES = ["none", "dijkstra", "dijkstra-flow", "dijkstra-turning"]

# Same as compare_guarantee_options.py; "none" uses max_rounded_paths instead of rounding_kwargs.
BASE_PLANNER_KWARGS = {
    "partition_by_interval": True,
    "debug_free_space_snapshots": False,
    "preprocessing": True,
    "speed_limit": 6.5,
    "rounding_kwargs": {"k": 500},
}

# rounding budget of the "none" strategy
NATIVE_MAX_ROUNDED_PATHS = 2000


def _plan_with_strategy(strategy: str, slabs, t_horizon: float) -> None:
    option_dir = OUTPUT_DIR / strategy.replace("-", "_")
    option_dir.mkdir(parents=True, exist_ok=True)
    kwargs = dict(BASE_PLANNER_KWARGS)
    if strategy == "none":
        # no rounding_strategy: Drake's native randomized rounding, budget max_rounded_paths
        kwargs.pop("rounding_kwargs", None)
        kwargs["max_rounded_paths"] = NATIVE_MAX_ROUNDED_PATHS
    else:
        kwargs["rounding_strategy"] = strategy
    kwargs["debug_output_dir"] = str(option_dir / "free_space_debug")
    planner = AugmentedGCSPlanner(**kwargs)

    start_time = time.time()
    try:
        trajectory = planner.plan(SCENARIO.start, SCENARIO.goal, SCENARIO.field_bounds, slabs, t_horizon)
    except RuntimeError as exc:
        print(f"    [{strategy}] INFEASIBLE after {time.time() - start_time:.1f}s ({exc})")
        return
    elapsed = time.time() - start_time
    path_length = float(np.sum(np.linalg.norm(np.diff(trajectory.positions, axis=0), axis=1)))
    print(f"    [{strategy}] succeeded in {elapsed:.1f}s, path length={path_length:.2f} "
          f"(unobstructed straight line: 22.63)")

    plot_path = option_dir / "planned_trajectory.html"
    render_spacetime_plot(str(plot_path), SCENARIO, None, slabs, trajectory,  # no bounding_slabs: tube without outline
                          title=" ")
    print(f"    [{strategy}] wrote {plot_path}")


def main() -> None:
    print("Building Option 3's tube (fork_scenario.run_fork_pipeline_option3)...")
    result = run_fork_pipeline_option3(verbose=False)
    slabs = result.slabs
    t_horizon = float(SCENARIO.tau_grid[-1])
    print(f"    tube: {len(slabs)} slabs, {sum(s.constraints.shape[0] for s in slabs)} hyperplane rows")
    print(f"    empirical coverage: {result.empirical_coverage:.3f}\n")

    for strategy in ROUNDING_STRATEGIES:
        print(f"=== {strategy} ===")
        _plan_with_strategy(strategy, slabs, t_horizon)


if __name__ == "__main__":
    main()
