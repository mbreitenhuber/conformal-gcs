"""Two keys, two doors (Sec. 7.2.5) with K1 and K2 calibrated jointly (one shared quantile, (5.12)). Calibrating
them separately at delta each only guarantees the joint event at 1 - 2 delta.

    python -m examples.toy_example.generate_datasets   # once
    python -m examples.toy_example.run_two_key_two_door_room_joint
"""
from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np

from conformal_gcs.planning.gcs_backend import (
    AugmentedGCSPlanner,
    PlannedTrajectory,
    build_two_key_door_raw_gcs,
    placeholder_straight_line,
    placeholder_toward_point,
)
from conformal_gcs.visualization.animation_2d import render_animation
from conformal_gcs.visualization.labels import example_title
from conformal_gcs.visualization.spacetime_plot_3d import render_obstacle_prediction_3d, render_spacetime_plot

from .datasets import load_two_key_two_door_room_joint_dataset
from .run_common import DEFAULT_PLANNER_KWARGS
from .uncertain_key_scenario import KEY_MARKER_VERTICES_LOCAL
from .two_key_two_door_room_joint_scenario import (
    DOOR_A_SLAB,
    DOOR_B_SLAB,
    KEY_A_CAL_CFG,
    KEY_A_INITIAL_POSITION,
    KEY_A_SCENARIO,
    T_HORIZON,
    WALL_SLABS,
)

OUTPUT_DIR = Path(__file__).resolve().parents[2] / "outputs"

# same room geometry and start / goal as the independent version
FAST_SPEED = 5.0
SLOW_SPEED = 2.05
ROBOT_SPEEDS = [FAST_SPEED, SLOW_SPEED]

ROUNDED_PATHS_PER_ROBOT = 500


def _trajectory_length(trajectory: PlannedTrajectory) -> float:
    """Arc length: sum of consecutive Euclidean distances along the sampled path."""
    return float(np.sum(np.linalg.norm(np.diff(trajectory.positions, axis=0), axis=1)))


def main() -> None:
    scenario = KEY_A_SCENARIO  # field_bounds/start/goal -- shared by both keys
    dataset = load_two_key_two_door_room_joint_dataset()
    joint = dataset.pipeline.joint  # JointUncertainKeyPipelineResult
    joint_stats = joint.joint  # JointForwardOnlyPipelineResult -- .target_score/.joint_empirical_coverage
    key_a_uncertainty_slabs = dataset.pipeline.key_a_uncertainty_slabs  # raw C_t^m, mode="key_a_uncertainty"
    key_a_regions = dataset.pipeline.key_a_regions  # eroded D_t^m, mode="key_a" -- what unlocks door 1
    key_b_uncertainty_slabs = dataset.pipeline.key_b_uncertainty_slabs  # mode="key_b_uncertainty"
    key_b_regions = dataset.pipeline.key_b_regions  # mode="key_b" -- what unlocks door 2
    t_horizon = T_HORIZON

    print(f"loaded two-key-two-door-room JOINT dataset: K1={len(key_a_uncertainty_slabs)} raw/"
          f"{len(key_a_regions)} eroded region(s), K2={len(key_b_uncertainty_slabs)} raw/"
          f"{len(key_b_regions)} eroded region(s)")
    print(f"    shared target_score (joint C, (5.13)): {joint_stats.target_score:.4f}")
    print(f"    JOINT empirical coverage (both keys simultaneously): "
          f"{joint_stats.joint_empirical_coverage:.3f} (target 1-delta = {KEY_A_CAL_CFG.coverage_level:.3f})")

    output_dir_base = OUTPUT_DIR / "two_key_two_door_room_joint"
    output_dir_base.mkdir(parents=True, exist_ok=True)

    # pre-planning preview: both keys' tubes in one HTML
    viz_scenario = dataclasses.replace(scenario, obstacle_vertices_local=KEY_MARKER_VERTICES_LOCAL)
    key_prediction_path = output_dir_base / "key_prediction_3d.html"
    render_obstacle_prediction_3d(
        str(key_prediction_path), viz_scenario, key_a_uncertainty_slabs + key_b_uncertainty_slabs, t_horizon,
        bounding_slabs=key_a_regions + key_b_regions, bounding_slabs_label_prefix="eroded (guaranteed-reachable)",
        title=example_title("open", "Two-Key-Two-Door-Room", "key prediction tubes K1 + K2, jointly calibrated"),
    )
    print(f"wrote {key_prediction_path}")

    # 4-state (none / K1 / K2 / both) free-space graph, built once and shared by both robots
    precomputed_two_key_door_graph = None
    try:
        precomputed_two_key_door_graph = build_two_key_door_raw_gcs(
            scenario.field_bounds, t_horizon, WALL_SLABS, DOOR_A_SLAB, DOOR_B_SLAB, key_a_regions, key_b_regions,
            method=DEFAULT_PLANNER_KWARGS.get("cell_method", "gurobi"),
            max_solutions=DEFAULT_PLANNER_KWARGS.get("max_solutions", 2000),
            use_reference_leaves_to_gcs=DEFAULT_PLANNER_KWARGS.get("use_reference_leaves_to_gcs", False),
        )
    except ImportError as exc:
        print(f"skipping two-key-door graph pre-build: augmented-gcs not available ({exc})")

    lengths = {}
    durations = {}
    trajectories = {}
    slabs = (
        WALL_SLABS + [DOOR_A_SLAB, DOOR_B_SLAB]
        + key_a_uncertainty_slabs + key_a_regions
        + key_b_uncertainty_slabs + key_b_regions
    )

    for speed in ROBOT_SPEEDS:
        output_dir = output_dir_base / f"speed_{speed:g}"
        output_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n[speed_limit={speed}] planning (two-key-door, JOINT calibration)...")

        planner_kwargs = dict(DEFAULT_PLANNER_KWARGS)
        planner_kwargs.update({"speed_limit": speed, "max_rounded_paths": ROUNDED_PATHS_PER_ROBOT,
                                "debug_output_dir": str(output_dir / "free_space_debug")})
        if precomputed_two_key_door_graph is not None:
            planner_kwargs["precomputed_two_key_door_graph"] = precomputed_two_key_door_graph
        planner = AugmentedGCSPlanner(**planner_kwargs)
        try:
            trajectory = planner.plan_two_key_door(
                scenario.start, scenario.goal, scenario.field_bounds, WALL_SLABS, DOOR_A_SLAB, DOOR_B_SLAB,
                key_a_regions, key_b_regions, t_horizon,
            )
        except (NotImplementedError, ImportError) as exc:
            print(f"    planner not available ({exc})")
            print("    falling back to a placeholder straight-line trajectory for visualization only")
            trajectory = placeholder_straight_line(scenario.start, scenario.goal, t_horizon)
        except RuntimeError as exc:
            print(f"    [speed_limit={speed}] planner reported infeasible: {exc}")
            print(f"    this robot is TOO SLOW to complete the route -- falling back to a "
                  f"placeholder trajectory heading toward key 1 at its own real speed")
            trajectory = placeholder_toward_point(scenario.start, KEY_A_INITIAL_POSITION, speed)

        trajectories[speed] = trajectory
        lengths[speed] = _trajectory_length(trajectory)
        durations[speed] = float(trajectory.times[-1])
        print(f"[speed_limit={speed}] trajectory length: {lengths[speed]:.2f} units, "
              f"duration: {durations[speed]:.2f}s"
              + (" (PLACEHOLDER -- not a real planned trajectory)" if trajectory.is_placeholder else ""))

        event_labels = [(trajectory, "Missed key window")] if trajectory.is_placeholder else None
        stats_messages = [(trajectory, f"speed limit={speed:g}, did not reach the goal")] if trajectory.is_placeholder else None

        anim_path = output_dir / "toy_example_animation.mp4"
        render_animation(
            str(anim_path), scenario, None, slabs, trajectory,
            event_labels=event_labels, stats_messages=stats_messages,
            title=example_title("open", "Two-Key-Two-Door-Room", f"speed limit={speed:g}"),
            legend_loc="upper right",  # center-right is full of K1/K2/D1/D2 tubes here
        )
        print(f"    wrote {anim_path}")

        plot_path = output_dir / "toy_example_spacetime.html"
        render_spacetime_plot(str(plot_path), scenario, None, slabs, trajectory,
                              title=example_title("open", "Two-Key-Two-Door-Room", f"speed limit={speed:g}"))
        print(f"    wrote {plot_path}")

    print("\nSummary:")
    for speed in ROBOT_SPEEDS:
        flag = " [PLACEHOLDER]" if trajectories[speed].is_placeholder else ""
        print(f"  speed_limit={speed:>5}: length={lengths[speed]:6.2f} units, duration={durations[speed]:5.2f}s{flag}")

    def _label(speed: float) -> str:
        return f"robot: speed_limit={speed:g}"

    primary_speed = ROBOT_SPEEDS[0]
    extra_trajectories = [(_label(s), trajectories[s]) for s in ROBOT_SPEEDS[1:]]
    combined_dir = output_dir_base / "combined"
    combined_dir.mkdir(parents=True, exist_ok=True)

    combined_event_labels = [(trajectories[s], "Missed key window") for s in ROBOT_SPEEDS if trajectories[s].is_placeholder]
    combined_stats_messages = [
        (trajectories[s], f"speed limit={s:g}, did not reach the goal")
        for s in ROBOT_SPEEDS if trajectories[s].is_placeholder
    ]

    combined_anim_path = combined_dir / "toy_example_animation.mp4"
    render_animation(
        str(combined_anim_path), scenario, None, slabs, trajectories[primary_speed],
        extra_trajectories=extra_trajectories, trajectory_label=_label(primary_speed),
        event_labels=combined_event_labels or None, stats_messages=combined_stats_messages or None,
        title=example_title("open", "Two-Key-Two-Door-Room"),
        legend_loc="upper right",  # center-right is full of K1/K2/D1/D2 tubes here
    )
    print(f"\nwrote combined video {combined_anim_path}")

    combined_plot_path = combined_dir / "toy_example_spacetime.html"
    render_spacetime_plot(
        str(combined_plot_path), scenario, None, slabs, trajectories[primary_speed],
        extra_trajectories=extra_trajectories, trajectory_label=_label(primary_speed),
        title=example_title("open", "Two-Key-Two-Door-Room"),
    )
    print(f"wrote combined 3D plot {combined_plot_path}")


if __name__ == "__main__":
    main()
