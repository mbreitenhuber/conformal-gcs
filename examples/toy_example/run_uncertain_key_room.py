"""An uncertain key unlocks a closed room (Sec. 7.2.4): the goal room is enclosed by an L-shaped wall
(`uncertain_key_room_scenario.py`), and two robots plan with different speed limits. The slow robot cannot reach the
key within the horizon; its planning failure is shown as a placeholder heading to the key ("OUT OF TIME").

    python -m examples.toy_example.generate_datasets      # once
    python -m examples.toy_example.run_uncertain_key_room
"""
from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np

from conformal_gcs.planning.gcs_backend import (
    AugmentedGCSPlanner,
    PlannedTrajectory,
    build_key_door_raw_gcs,
    placeholder_straight_line,
    placeholder_toward_point,
)
from conformal_gcs.visualization.animation_2d import render_animation
from conformal_gcs.visualization.labels import example_title
from conformal_gcs.visualization.spacetime_plot_3d import render_obstacle_prediction_3d, render_spacetime_plot

from .datasets import load_uncertain_key_room_dataset
from .run_common import DEFAULT_PLANNER_KWARGS
from .uncertain_key_scenario import KEY_MARKER_VERTICES_LOCAL
from .uncertain_key_room_scenario import DOOR_SLAB, KEY_INITIAL_POSITION, KEY_SCENARIO, T_HORIZON, WALL_SLABS

OUTPUT_DIR = Path(__file__).resolve().parents[2] / "outputs"

# FAST_SPEED completes start -> key -> door -> goal within 15 s; at SLOW_SPEED = 0.5 the start -> key leg alone
# (10.92 units) takes 21.85 s.
FAST_SPEED = 5.0
SLOW_SPEED = 0.5
ROBOT_SPEEDS = [FAST_SPEED, SLOW_SPEED]

ROUNDED_PATHS_PER_ROBOT = 500


def _trajectory_length(trajectory: PlannedTrajectory) -> float:
    """Arc length: sum of consecutive Euclidean distances along the sampled path."""
    return float(np.sum(np.linalg.norm(np.diff(trajectory.positions, axis=0), axis=1)))


def main() -> None:
    scenario = KEY_SCENARIO  # field_bounds/start/goal
    dataset = load_uncertain_key_room_dataset()
    key_uncertainty_slabs = dataset.pipeline.key_uncertainty_slabs  # raw tube, mode="key_uncertainty"
    key_regions = dataset.pipeline.key_regions  # inner key certificate, mode="key"
    t_horizon = T_HORIZON

    print(f"loaded uncertain-key-room dataset: {len(key_uncertainty_slabs)} raw confidence slab(s), "
          f"{len(key_regions)} eroded (guaranteed-reachable) key region(s)")

    output_dir_base = OUTPUT_DIR / "uncertain_key_room"
    output_dir_base.mkdir(parents=True, exist_ok=True)

    # pre-planning preview
    viz_scenario = dataclasses.replace(scenario, obstacle_vertices_local=KEY_MARKER_VERTICES_LOCAL)
    key_prediction_path = output_dir_base / "key_prediction_3d.html"
    render_obstacle_prediction_3d(
        str(key_prediction_path), viz_scenario, key_uncertainty_slabs, t_horizon,
        bounding_slabs=key_regions, bounding_slabs_label_prefix="eroded (guaranteed-reachable)",
        calibration_coarse=dataset.pipeline.calibration_coarse, title=example_title("open", "Uncertain-Key-Room", "key prediction tube"),
    )
    print(f"wrote {key_prediction_path}")

    # two-layer graph built once and shared by both robots
    precomputed_key_door_graph = None
    try:
        precomputed_key_door_graph = build_key_door_raw_gcs(
            scenario.field_bounds, t_horizon, WALL_SLABS, DOOR_SLAB,
            method=DEFAULT_PLANNER_KWARGS.get("cell_method", "gurobi"),
            max_solutions=DEFAULT_PLANNER_KWARGS.get("max_solutions", 2000),
            use_reference_leaves_to_gcs=DEFAULT_PLANNER_KWARGS.get("use_reference_leaves_to_gcs", False),
            key_regions=key_regions,
        )
    except ImportError as exc:
        print(f"skipping key-door graph pre-build: augmented-gcs not available ({exc})")

    lengths = {}
    durations = {}
    trajectories = {}
    slabs = WALL_SLABS + [DOOR_SLAB] + key_uncertainty_slabs + key_regions

    for speed in ROBOT_SPEEDS:
        output_dir = output_dir_base / f"speed_{speed:g}"
        output_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n[speed_limit={speed}] planning (key-door)...")

        planner_kwargs = dict(DEFAULT_PLANNER_KWARGS)
        planner_kwargs.update({"speed_limit": speed, "max_rounded_paths": ROUNDED_PATHS_PER_ROBOT,
                                "debug_output_dir": str(output_dir / "free_space_debug")})
        if precomputed_key_door_graph is not None:
            planner_kwargs["precomputed_key_door_graph"] = precomputed_key_door_graph
        planner = AugmentedGCSPlanner(**planner_kwargs)
        try:
            trajectory = planner.plan_key_door(
                scenario.start, scenario.goal, scenario.field_bounds, WALL_SLABS, DOOR_SLAB,
                t_horizon=t_horizon, key_regions=key_regions, key_uncertainty_slabs=key_uncertainty_slabs,
            )
        except (NotImplementedError, ImportError) as exc:
            # augmented-gcs not installed: placeholder
            print(f"    planner not available ({exc})")
            print("    falling back to a placeholder straight-line trajectory for visualization only")
            trajectory = placeholder_straight_line(scenario.start, scenario.goal, t_horizon)
        except RuntimeError as exc:
            # expected for the slow robot: shown as a placeholder heading to the key at its own speed
            print(f"    [speed_limit={speed}] planner reported infeasible: {exc}")
            print(f"    this robot is TOO SLOW to even reach the key before it's effectively gone -- "
                  f"falling back to a placeholder trajectory heading toward the key at its own real speed")
            trajectory = placeholder_toward_point(scenario.start, KEY_INITIAL_POSITION, speed)

        trajectories[speed] = trajectory
        lengths[speed] = _trajectory_length(trajectory)
        durations[speed] = float(trajectory.times[-1])
        print(f"[speed_limit={speed}] trajectory length: {lengths[speed]:.2f} units, "
              f"duration: {durations[speed]:.2f}s"
              + (" (PLACEHOLDER -- not a real planned trajectory)" if trajectory.is_placeholder else ""))

        # "OUT OF TIME" label and stats line for a robot that found no plan
        event_labels = [(trajectory, "Missed key window")] if trajectory.is_placeholder else None
        stats_messages = [(trajectory, f"speed limit={speed:g}, did not reach the goal")] if trajectory.is_placeholder else None

        anim_path = output_dir / "toy_example_animation.mp4"
        render_animation(
            str(anim_path), scenario, None, slabs, trajectory,
            event_labels=event_labels, stats_messages=stats_messages,
            title=example_title("open", "Uncertain-Key-Room", f"speed limit={speed:g}"),
        )
        print(f"    wrote {anim_path}")

        plot_path = output_dir / "toy_example_spacetime.html"
        render_spacetime_plot(str(plot_path), scenario, None, slabs, trajectory,
                              title=example_title("open", "Uncertain-Key-Room", f"speed limit={speed:g}"))
        print(f"    wrote {plot_path}")

    print("\nSummary:")
    for speed in ROBOT_SPEEDS:
        flag = " [PLACEHOLDER]" if trajectories[speed].is_placeholder else ""
        print(f"  speed_limit={speed:>5}: length={lengths[speed]:6.2f} units, duration={durations[speed]:5.2f}s{flag}")

    # combined view of both robots; placeholders get a label suffix
    def _label(speed: float) -> str:
        label = f"robot: speed_limit={speed:g}"
        return label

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
        title=example_title("open", "Uncertain-Key-Room"),
    )
    print(f"\nwrote combined video {combined_anim_path}")

    combined_plot_path = combined_dir / "toy_example_spacetime.html"
    render_spacetime_plot(
        str(combined_plot_path), scenario, None, slabs, trajectories[primary_speed],
        extra_trajectories=extra_trajectories, trajectory_label=_label(primary_speed),
        title=example_title("open", "Uncertain-Key-Room"),
    )
    print(f"wrote combined 3D plot {combined_plot_path}")


if __name__ == "__main__":
    main()
