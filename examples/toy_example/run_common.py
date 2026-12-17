"""`DEFAULT_PLANNER_KWARGS` (the planner settings of every example) and `plan_and_visualize`, the
"previews -> plan -> MP4 + 3D plot" step for a scenario with a single tube (no key or door)."""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import numpy as np

from conformal_gcs.config import ScenarioConfig
from conformal_gcs.conformal.spacetime_obstacle import SpacetimeSlab
from conformal_gcs.planning.gcs_backend import AugmentedGCSPlanner, PlannedTrajectory, placeholder_straight_line
from conformal_gcs.visualization.animation_2d import render_animation
from conformal_gcs.visualization.free_space_debug import render_obstacle_prediction_snapshots
from conformal_gcs.visualization.spacetime_plot_3d import render_obstacle_prediction_3d, render_spacetime_plot

# gurobi cell enumeration (reverse_search does not scale); max_solutions above the observed convergence point;
# speed limit 6.5; rounding "dijkstra-flow" with k = 500 (best on the fork tube, compare_fork_option3_rounding.py);
# max_rounded_paths only matters without a rounding strategy.
DEFAULT_PLANNER_KWARGS = dict(
    cell_method="gurobi",
    max_solutions=4000,
    debug_free_space_snapshots=True,
    speed_limit=6.5,
    max_rounded_paths=100,
    merge_level=2,
    preprocessing=True,
    rounding_strategy="dijkstra-flow",
    rounding_kwargs={"k": 500},
)


def plan_and_visualize(
    output_dir: Path,
    scenario: ScenarioConfig,
    real_slabs: List[SpacetimeSlab],
    planning_slabs: List[SpacetimeSlab],
    obstacle_fine_traj: np.ndarray,  # (n_future_fine + 1, 2) true obstacle
    # centroid trajectory to render
    t_horizon: float,
    planner_kwargs: Optional[dict] = None,
    render_obstacle_prediction: bool = True,  # write the pre-planning previews
    calibration_coarse: Optional[np.ndarray] = None,  # (n_trajectories, n_future_coarse, 2),
    # world-frame calibration points drawn on the preview
) -> PlannedTrajectory:
    """Pre-planning previews, the planner and the animation/3D plot. `real_slabs` are drawn filled, `planning_slabs`
    are passed to the planner and drawn as outlines (pass the same list to plan against the full tube)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    kwargs = dict(DEFAULT_PLANNER_KWARGS)
    kwargs["debug_output_dir"] = str(output_dir / "free_space_debug")
    if planner_kwargs:
        kwargs.update(planner_kwargs)

    # pre-planning preview: tubes, start and goal (no planner)
    if render_obstacle_prediction:
        obstacle_debug_dir = output_dir / "free_space_debug"
        obstacle_debug_times = sorted(
            {0.0, t_horizon} | {s.t_start for s in real_slabs} | {s.t_end for s in real_slabs}
        )
        obstacle_paths = render_obstacle_prediction_snapshots(
            str(obstacle_debug_dir), real_slabs, scenario.field_bounds, scenario.start, scenario.goal, obstacle_debug_times,
            obstacle_vertices_local=scenario.obstacle_vertices_local,
            obstacle_initial_position=scenario.obstacle_initial_position,
            obstacle_initial_heading=scenario.obstacle_initial_heading,
            bounding_slabs=planning_slabs,
            calibration_coarse=calibration_coarse,
            calibration_tau_grid=scenario.tau_grid if calibration_coarse is not None else None,
        )
        print(f"    wrote {len(obstacle_paths)} pre-planning obstacle-prediction snapshots to {obstacle_debug_dir}/")

        # the same preview as a 3D HTML
        obstacle_3d_path = output_dir / "obstacle_prediction_3d.html"
        render_obstacle_prediction_3d(
            str(obstacle_3d_path), scenario, real_slabs, t_horizon, bounding_slabs=planning_slabs,
            calibration_coarse=calibration_coarse,
        )
        print(f"    wrote {obstacle_3d_path}")

    planner = AugmentedGCSPlanner(**kwargs)
    try:
        trajectory = planner.plan(scenario.start, scenario.goal, scenario.field_bounds, planning_slabs, t_horizon)
    except (NotImplementedError, ImportError) as exc:
        # augmented-gcs not installed: placeholder trajectory (planning failures are not caught)
        print(f"    planner not available ({exc})")
        print("    falling back to a placeholder straight-line trajectory for visualization only")
        trajectory = placeholder_straight_line(scenario.start, scenario.goal, t_horizon)

    anim_path = output_dir / "toy_example_animation.mp4"
    render_animation(
        str(anim_path), scenario, obstacle_fine_traj, real_slabs, trajectory, bounding_slabs=planning_slabs,
    )
    print(f"    wrote {anim_path}")

    plot_path = output_dir / "toy_example_spacetime.html"
    render_spacetime_plot(
        str(plot_path), scenario, obstacle_fine_traj, real_slabs, trajectory, bounding_slabs=planning_slabs,
    )
    print(f"    wrote {plot_path}")

    return trajectory
