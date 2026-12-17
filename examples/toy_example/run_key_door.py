"""Key-door example (Sec. 7.2.3), see `key_door_scenario.py`. Plans once per entry of `ROBOT_SPEEDS` against the
same environment with `AugmentedGCSPlanner.plan_key_door`.

    python -m examples.toy_example.generate_datasets   # once
    python -m examples.toy_example.run_key_door
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from conformal_gcs.planning.gcs_backend import (
    AugmentedGCSPlanner,
    PlannedTrajectory,
    build_key_door_raw_gcs,
    placeholder_straight_line,
)
from conformal_gcs.visualization.animation_2d import render_animation
from conformal_gcs.visualization.labels import example_title
from conformal_gcs.visualization.spacetime_plot_3d import render_spacetime_plot

from .datasets import load_key_door_dataset
from .key_door_scenario import DOOR_SLAB, KEY_LOWER, KEY_SLAB, KEY_UPPER, OBSTACLE_A_SCENARIO, T_HORIZON
from .run_common import DEFAULT_PLANNER_KWARGS

OUTPUT_DIR = Path(__file__).resolve().parents[2] / "outputs"
ROBOT_SPEEDS = [12.0, 3.0]
# video legend: right edge, between the door and the time / distance box
LEGEND_BBOX = (1.0, 0.3)


def _title(speed: float) -> str:
    return example_title("open", "Key-Door", f"speed limit={speed:g}")


def _trajectory_length(trajectory: PlannedTrajectory) -> float:
    """Arc length: sum of consecutive Euclidean distances along the sampled path."""
    return float(np.sum(np.linalg.norm(np.diff(trajectory.positions, axis=0), axis=1)))


def main() -> None:
    scenario = OBSTACLE_A_SCENARIO  # field_bounds/start/goal are shared by both obstacles
    dataset = load_key_door_dataset()
    slabs = dataset.pipeline.slabs
    t_horizon = T_HORIZON

    print(f"loaded key-door dataset: {len(slabs)} obstacle slabs across 2 obstacles, "
          f"{sum(s.constraints.shape[0] for s in slabs)} hyperplane rows")
    print(f"    joint calibration: shared target_score {dataset.pipeline.target_score:.4f}, joint empirical "
          f"coverage {dataset.pipeline.joint_empirical_coverage:.3f}")

    # two-layer (locked / unlocked) graph built once and shared by both robots (each solve copies it)
    precomputed_key_door_graph = None
    try:
        precomputed_key_door_graph = build_key_door_raw_gcs(
            scenario.field_bounds, t_horizon, slabs, DOOR_SLAB, KEY_LOWER, KEY_UPPER,
            method=DEFAULT_PLANNER_KWARGS.get("cell_method", "gurobi"),
            max_solutions=DEFAULT_PLANNER_KWARGS.get("max_solutions", 2000),
            use_reference_leaves_to_gcs=DEFAULT_PLANNER_KWARGS.get("use_reference_leaves_to_gcs", False),
        )
    except ImportError as exc:
        print(f"skipping key-door graph pre-build: augmented-gcs not available ({exc})")

    lengths = {}
    durations = {}
    trajectories = {}
    for speed in ROBOT_SPEEDS:
        output_dir = OUTPUT_DIR / "key_door" / f"speed_{speed:g}"
        output_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n[speed_limit={speed}] planning (key-door)...")

        # only speed_limit is overridden per robot
        planner_kwargs = dict(DEFAULT_PLANNER_KWARGS)
        planner_kwargs.update({"speed_limit": speed})
        if precomputed_key_door_graph is not None:
            planner_kwargs["precomputed_key_door_graph"] = precomputed_key_door_graph
        planner = AugmentedGCSPlanner(**planner_kwargs)
        try:
            trajectory = planner.plan_key_door(
                scenario.start, scenario.goal, scenario.field_bounds, slabs, DOOR_SLAB,
                KEY_LOWER, KEY_UPPER, t_horizon,
            )
        except (NotImplementedError, ImportError) as exc:
            # augmented-gcs or Drake missing: placeholder path; a RuntimeError (no feasible path) is not caught
            print(f"    planner not available ({exc})")
            print("    falling back to a placeholder straight-line trajectory for visualization only")
            trajectory = placeholder_straight_line(scenario.start, scenario.goal, t_horizon)

        trajectories[speed] = trajectory
        lengths[speed] = _trajectory_length(trajectory)
        durations[speed] = float(trajectory.times[-1])
        print(f"[speed_limit={speed}] trajectory length: {lengths[speed]:.2f} units, "
              f"duration: {durations[speed]:.2f}s")

        # no single "true shape" glyph: there are two obstacles
        anim_path = output_dir / "toy_example_animation.mp4"
        render_animation(str(anim_path), scenario, None, slabs + [DOOR_SLAB, KEY_SLAB], trajectory,
                         title=_title(speed), legend_loc="center right", legend_bbox=LEGEND_BBOX)
        print(f"    wrote {anim_path}")

        plot_path = output_dir / "toy_example_spacetime.html"
        render_spacetime_plot(str(plot_path), scenario, None, slabs + [DOOR_SLAB, KEY_SLAB], trajectory,
                              title=_title(speed))
        print(f"    wrote {plot_path}")

    print("\nSummary:")
    for speed in ROBOT_SPEEDS:
        print(f"  speed_limit={speed:>5}: length={lengths[speed]:6.2f} units, duration={durations[speed]:5.2f}s")

    # combined view: both robots in one 3D plot and one video
    primary_speed = ROBOT_SPEEDS[0]
    extra_trajectories = [
        (f"robot: speed_limit={s:g}", trajectories[s]) for s in ROBOT_SPEEDS[1:]
    ]
    combined_dir = OUTPUT_DIR / "key_door" / "combined"
    combined_dir.mkdir(parents=True, exist_ok=True)

    combined_anim_path = combined_dir / "toy_example_animation.mp4"
    render_animation(
        str(combined_anim_path), scenario, None, slabs + [DOOR_SLAB, KEY_SLAB], trajectories[primary_speed],
        extra_trajectories=extra_trajectories, trajectory_label=f"robot: speed_limit={primary_speed:g}",
        title=example_title("open", "Key-Door"), legend_loc="center right", legend_bbox=LEGEND_BBOX,
    )
    print(f"\nwrote combined video {combined_anim_path}")

    combined_plot_path = combined_dir / "toy_example_spacetime.html"
    render_spacetime_plot(
        str(combined_plot_path), scenario, None, slabs + [DOOR_SLAB, KEY_SLAB], trajectories[primary_speed],
        extra_trajectories=extra_trajectories, trajectory_label=f"robot: speed_limit={primary_speed:g}",
        title=example_title("open", "Key-Door"),
    )
    print(f"wrote combined 3D plot {combined_plot_path}")


if __name__ == "__main__":
    main()
