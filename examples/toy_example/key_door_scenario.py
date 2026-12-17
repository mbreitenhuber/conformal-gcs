"""Key and door with uncertain obstacles (Sec. 7.2.3).

Two obstacles (the pentagon of `scenario.py`) drift at a bounded speed and are calibrated jointly with the
forward-only pipeline. A fixed key box at (5, 5) and a door x in [10, 20], y in [9.5, 10.5] form a key-door puzzle
(`gcs_backend.build_key_door_raw_gcs`). The growing obstacle tubes close the route below the door over time: a fast
robot slips through directly, a slow one must take the key (`run_key_door.py`).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np

from conformal_gcs.config import CalibrationConfig, Mode, ScenarioConfig
from conformal_gcs.conformal.key_region import KEY_MARGIN
from conformal_gcs.conformal.pipeline import ForwardOnlyPipelineResult, run_joint_conformal_pipeline_forward_only
from conformal_gcs.conformal.spacetime_obstacle import SpacetimeSlab
from conformal_gcs.trajectory_generator import TrajectoryBatch, generate_drifting_batches

from .scenario import FIELD_BOUNDS, GOAL, OBSTACLE_INITIAL_HEADING, OBSTACLE_VERTICES_LOCAL, START
# fixed mean-shift bandwidth, several times the largest per-timestep spread (3.0)
from .scenario import CLUSTERING_BANDWIDTH

from conformal_region_designer.clustering import MeanShiftClustering

OBSTACLE_A_POSITION = np.array([2.5, 10.0])
OBSTACLE_B_POSITION = np.array([10.0, 10.0])

# Drift velocity uniform on the disk of this radius: per-axis spread MAX_DRIFT_SPEED/2 * t = 3.0 at 15 s.
MAX_DRIFT_SPEED = 0.4

# a-priori rate bound (5.16): the drift speed is bounded by construction
L_FWD = MAX_DRIFT_SPEED

# Both obstacles share tau_grid (the free space is partitioned per interval over both). The unicycle parameters are
# unused by generate_drifting_batches.
OBSTACLE_A_SCENARIO = ScenarioConfig(
    field_bounds=FIELD_BOUNDS, start=START, goal=GOAL,
    obstacle_vertices_local=OBSTACLE_VERTICES_LOCAL,
    obstacle_initial_position=OBSTACLE_A_POSITION,
    obstacle_initial_heading=OBSTACLE_INITIAL_HEADING,
    modes=[Mode("obstacle_a", omega=0.0)],
    speed=0.0, heading_noise_std=0.0, speed_noise_std=0.0,
    dt_coarse=5.0, n_future_coarse=3, fine_substeps=32,
)
OBSTACLE_B_SCENARIO = ScenarioConfig(
    field_bounds=FIELD_BOUNDS, start=START, goal=GOAL,
    obstacle_vertices_local=OBSTACLE_VERTICES_LOCAL,
    obstacle_initial_position=OBSTACLE_B_POSITION,
    obstacle_initial_heading=OBSTACLE_INITIAL_HEADING,
    modes=[Mode("obstacle_b", omega=0.0)],
    speed=0.0, heading_noise_std=0.0, speed_noise_std=0.0,
    dt_coarse=5.0, n_future_coarse=3, fine_substeps=32,
)

# independent seeds for the two obstacles
OBSTACLE_A_CAL_CFG = CalibrationConfig(
    delta=0.1, n_trajectories_per_mode=60, n_train_per_mode=60, cal_split_fraction=0.5,
    seed=61, clustering=MeanShiftClustering(bandwidth=CLUSTERING_BANDWIDTH),
)
OBSTACLE_B_CAL_CFG = CalibrationConfig(
    delta=0.1, n_trajectories_per_mode=60, n_train_per_mode=60, cal_split_fraction=0.5,
    seed=62, clustering=MeanShiftClustering(bandwidth=CLUSTERING_BANDWIDTH),
)

T_HORIZON = float(OBSTACLE_A_SCENARIO.tau_grid[-1])  # 15 s, same for OBSTACLE_B_SCENARIO

KEY_CENTER = np.array([5.0, 5.0])
KEY_HALF_EXTENT = 0.5  # 1x1 box: the true pickup zone
# the planner's key box is shrunk by KEY_MARGIN (see key_region.KEY_MARGIN)
KEY_LOWER = KEY_CENTER - (KEY_HALF_EXTENT - KEY_MARGIN)
KEY_UPPER = KEY_CENTER + (KEY_HALF_EXTENT - KEY_MARGIN)

DOOR_LOWER = np.array([10.0, 9.5])
DOOR_UPPER = np.array([20.0, 10.5])
DOOR_CENTER = 0.5 * (DOOR_LOWER + DOOR_UPPER)
DOOR_SLAB = SpacetimeSlab(
    mode="door", interval_index=-1, t_start=0.0, t_end=T_HORIZON,
    constraints=np.array([
        [1.0, 0.0, 0.0, DOOR_UPPER[0]],
        [-1.0, 0.0, 0.0, -DOOR_LOWER[0]],
        [0.0, 1.0, 0.0, DOOR_UPPER[1]],
        [0.0, -1.0, 0.0, -DOOR_LOWER[1]],
        [0.0, 0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0, T_HORIZON],
    ]),
    center_start=DOOR_CENTER, center_end=DOOR_CENTER,
)

# the key box as a slab, for drawing only (the planner takes KEY_LOWER/KEY_UPPER)
KEY_SLAB = SpacetimeSlab(
    mode="key", interval_index=-1, t_start=0.0, t_end=T_HORIZON,
    constraints=np.array([
        [1.0, 0.0, 0.0, KEY_UPPER[0]],
        [-1.0, 0.0, 0.0, -KEY_LOWER[0]],
        [0.0, 1.0, 0.0, KEY_UPPER[1]],
        [0.0, -1.0, 0.0, -KEY_LOWER[1]],
        [0.0, 0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0, T_HORIZON],
    ]),
    center_start=KEY_CENTER, center_end=KEY_CENTER,
)


def _drift_batch_generator(scenario: ScenarioConfig, n_per_batch: int, seed: int) -> Dict[str, TrajectoryBatch]:
    """`generate_drifting_batches` with `MAX_DRIFT_SPEED` bound, as a `(scenario, n_per_batch, seed)` generator."""
    return generate_drifting_batches(scenario, n_per_batch, MAX_DRIFT_SPEED, seed)


@dataclass
class KeyDoorPipelineResult:
    pipeline_a: ForwardOnlyPipelineResult
    pipeline_b: ForwardOnlyPipelineResult
    slabs: List[SpacetimeSlab]  # slabs of both obstacles (always avoided)
    target_score: float = float("nan")  # the shared quantile
    joint_empirical_coverage: float = float("nan")  # held-out scenes where both regions held


def run_key_door_pipeline(verbose: bool = True) -> KeyDoorPipelineResult:
    """Joint forward-only calibration of both obstacles (5.12): one shared quantile, so the probability that either
    obstacle leaves its region is at most delta. Key and door are fixed geometry."""
    def log(msg: str) -> None:
        if verbose:
            print(msg)

    log("=== Obstacles A and B (joint calibration) ===")
    joint = run_joint_conformal_pipeline_forward_only(
        [OBSTACLE_A_SCENARIO, OBSTACLE_B_SCENARIO], [OBSTACLE_A_CAL_CFG, OBSTACLE_B_CAL_CFG], [L_FWD, L_FWD],
        batch_generators=[_drift_batch_generator, _drift_batch_generator], verbose=verbose,
    )
    pipeline_a, pipeline_b = joint.results

    slabs = list(pipeline_a.slabs) + list(pipeline_b.slabs)
    log(f"combined: {len(slabs)} spacetime slabs across 2 obstacles "
        f"({sum(s.constraints.shape[0] for s in slabs)} hyperplane rows)")

    return KeyDoorPipelineResult(
        pipeline_a=pipeline_a, pipeline_b=pipeline_b, slabs=slabs,
        target_score=joint.target_score, joint_empirical_coverage=joint.joint_empirical_coverage,
    )
