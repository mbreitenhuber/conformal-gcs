"""Two keys and two doors (Sec. 7.2.5): two gates, each a wall pair with a door; key 1 (calm) opens gate 1, key 2
(noisy) opens gate 2. Both key positions are calibrated jointly (5.12), so both inner key certificates hold at once
with probability >= 1 - delta (independent calibration only gives 1 - 2 delta).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from conformal_region_designer.clustering import MeanShiftClustering

from conformal_gcs.config import CalibrationConfig, Mode, ScenarioConfig
from conformal_gcs.conformal.spacetime_obstacle import fixed_box_slab

from .scenario import FIELD_BOUNDS
from .scenario import CLUSTERING_BANDWIDTH
from .uncertain_key_scenario import JointUncertainKeyPipelineResult, run_joint_uncertain_key_pipeline

# --- certain geometry: two gates, each a wall pair with a door in the gap (SEAM_OVERLAP as in
# uncertain_key_scenario.py)
SEAM_OVERLAP = 0.3

GATE_A_X_LOWER, GATE_A_X_UPPER = 12.0, 13.0  # centered on x=12.5
DOOR_A_Y_LOWER, DOOR_A_Y_UPPER = 9.0, 11.0  # centered on y=10: door 1 at (12.5, 10)
WALL_A1_LOWER = np.array([GATE_A_X_LOWER, 0.0])
WALL_A1_UPPER = np.array([GATE_A_X_UPPER, DOOR_A_Y_LOWER + SEAM_OVERLAP])
WALL_A2_LOWER = np.array([GATE_A_X_LOWER, DOOR_A_Y_UPPER - SEAM_OVERLAP])
WALL_A2_UPPER = np.array([GATE_A_X_UPPER, 20.0])
DOOR_A_LOWER = np.array([GATE_A_X_LOWER, DOOR_A_Y_LOWER])
DOOR_A_UPPER = np.array([GATE_A_X_UPPER, DOOR_A_Y_UPPER])

GATE_B_X_LOWER, GATE_B_X_UPPER = 15.5, 16.5  # centered on x=16
DOOR_B_Y_LOWER, DOOR_B_Y_UPPER = 4.0, 6.0  # centered on y=5: door 2 at (16, 5)
WALL_B1_LOWER = np.array([GATE_B_X_LOWER, 0.0])
WALL_B1_UPPER = np.array([GATE_B_X_UPPER, DOOR_B_Y_LOWER + SEAM_OVERLAP])
WALL_B2_LOWER = np.array([GATE_B_X_LOWER, DOOR_B_Y_UPPER - SEAM_OVERLAP])
WALL_B2_UPPER = np.array([GATE_B_X_UPPER, 20.0])
DOOR_B_LOWER = np.array([GATE_B_X_LOWER, DOOR_B_Y_LOWER])
DOOR_B_UPPER = np.array([GATE_B_X_UPPER, DOOR_B_Y_UPPER])

START = np.array([6.0, 18.0])
GOAL = np.array([18.0, 1.5])

KEY_A_INITIAL_POSITION = np.array([3.0, 13.0])
KEY_B_INITIAL_POSITION = np.array([5.0, 5.0])

# planning horizon; the key certificates end at 20 s
T_HORIZON = 25.0

KEY_A_SCENARIO = ScenarioConfig(
    field_bounds=FIELD_BOUNDS, start=START, goal=GOAL,
    obstacle_vertices_local=np.zeros((1, 2)),
    obstacle_initial_position=KEY_A_INITIAL_POSITION,
    obstacle_initial_heading=0.0,
    modes=[Mode("static", omega=0.0)],
    speed=0.0, heading_noise_std=0.0, speed_noise_std=0.0,
    dt_coarse=5.0, n_future_coarse=4, fine_substeps=32,  # 5.0*4=20.0 == T_HORIZON
)
KEY_B_SCENARIO = ScenarioConfig(
    field_bounds=FIELD_BOUNDS, start=START, goal=GOAL,
    obstacle_vertices_local=np.zeros((1, 2)),
    obstacle_initial_position=KEY_B_INITIAL_POSITION,
    obstacle_initial_heading=0.0,
    modes=[Mode("static", omega=0.0)],
    speed=0.0, heading_noise_std=0.0, speed_noise_std=0.0,
    dt_coarse=5.0, n_future_coarse=4, fine_substeps=32,  # 5.0*4=20.0 == T_HORIZON
)

# independent seeds per key
KEY_A_CAL_CFG = CalibrationConfig(
    delta=0.1, n_trajectories_per_mode=60, n_train_per_mode=60, cal_split_fraction=0.5,
    seed=101, clustering=MeanShiftClustering(bandwidth=CLUSTERING_BANDWIDTH),
)
KEY_B_CAL_CFG = CalibrationConfig(
    delta=0.1, n_trajectories_per_mode=60, n_train_per_mode=60, cal_split_fraction=0.5,
    seed=102, clustering=MeanShiftClustering(bandwidth=CLUSTERING_BANDWIDTH),
)

# Key 1 calm, key 2 noisy (run_joint_coverage_experiment.py interpolates between them). Drift speeds v match the
# spread of the earlier noise model at 20 s (per-axis std v/2 * t).
KEY_A_MAX_DRIFT_SPEED = 0.01
KEY_A_FOOTPRINT_RADIUS = 1.0

KEY_B_MAX_DRIFT_SPEED = 0.165
# Under joint calibration key 2's inner certificate empties at the later timesteps (the price of the joint guarantee).
KEY_B_FOOTPRINT_RADIUS = 2.0

WALL_A1_SLAB = fixed_box_slab("wall", WALL_A1_LOWER, WALL_A1_UPPER, T_HORIZON)
WALL_A2_SLAB = fixed_box_slab("wall", WALL_A2_LOWER, WALL_A2_UPPER, T_HORIZON)
DOOR_A_SLAB = fixed_box_slab("door_1", DOOR_A_LOWER, DOOR_A_UPPER, T_HORIZON)
WALL_B1_SLAB = fixed_box_slab("wall", WALL_B1_LOWER, WALL_B1_UPPER, T_HORIZON)
WALL_B2_SLAB = fixed_box_slab("wall", WALL_B2_LOWER, WALL_B2_UPPER, T_HORIZON)
DOOR_B_SLAB = fixed_box_slab("door_2", DOOR_B_LOWER, DOOR_B_UPPER, T_HORIZON)
WALL_SLABS = [WALL_A1_SLAB, WALL_A2_SLAB, WALL_B1_SLAB, WALL_B2_SLAB]


@dataclass
class TwoKeyTwoDoorJointPipelineResult:
    joint: JointUncertainKeyPipelineResult  # .joint.results[0]/[1] per key;
    # .joint.target_score is the shared quantile, .joint.joint_empirical_coverage the joint held-out coverage
    key_a_uncertainty_slabs: list  # key 1 raw tube, mode="key_a_uncertainty"
    key_a_regions: list  # key 1 inner certificate, mode="key_a"
    key_b_uncertainty_slabs: list  # key 2 raw tube, mode="key_b_uncertainty"
    key_b_regions: list  # key 2 inner certificate, mode="key_b"


def run_two_key_two_door_room_joint_pipeline(verbose: bool = True) -> TwoKeyTwoDoorJointPipelineResult:
    """Joint calibration of both keys (`run_joint_uncertain_key_pipeline`, one shared quantile)."""
    def log(msg: str) -> None:
        if verbose:
            print(msg)

    log("=== K1 + K2, calibrated JOINTLY ===")
    joint = run_joint_uncertain_key_pipeline(
        scenarios=[KEY_A_SCENARIO, KEY_B_SCENARIO],
        cal_cfgs=[KEY_A_CAL_CFG, KEY_B_CAL_CFG],
        max_drift_speeds=[KEY_A_MAX_DRIFT_SPEED, KEY_B_MAX_DRIFT_SPEED],
        footprint_radii=[KEY_A_FOOTPRINT_RADIUS, KEY_B_FOOTPRINT_RADIUS],
        uncertainty_modes=["key_a_uncertainty", "key_b_uncertainty"],
        region_modes=["key_a", "key_b"],
        verbose=verbose,
    )

    return TwoKeyTwoDoorJointPipelineResult(
        joint=joint,
        key_a_uncertainty_slabs=joint.key_uncertainty_slabs[0],
        key_a_regions=joint.key_regions[0],
        key_b_uncertainty_slabs=joint.key_uncertainty_slabs[1],
        key_b_regions=joint.key_regions[1],
    )
