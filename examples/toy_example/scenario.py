"""Toy scenario: a 20x20 field and an asymmetric pentagon obstacle with noisy unicycle motion in three modes
(straight, left, right) that crosses the robot's path from `START` to `GOAL`."""
from __future__ import annotations

import numpy as np

from conformal_gcs.config import CalibrationConfig, Mode, ScenarioConfig

FIELD_BOUNDS = (0.0, 20.0, 0.0, 20.0)
START = np.array([2.0, 2.0])
GOAL = np.array([18.0, 18.0])

# asymmetric pentagon, offsets from the centroid at heading 0 (50 % of the original size)
_OBSTACLE_SCALE = 0.5
OBSTACLE_VERTICES_LOCAL = _OBSTACLE_SCALE * np.array(
    [
        [1.6, 0.0],
        [0.5, 1.4],
        [-1.3, 0.9],
        [-1.1, -1.0],
        [0.4, -1.3],
    ]
)
# middle of the field: interacts with the start-goal path without reaching either end
OBSTACLE_INITIAL_POSITION = np.array([10.0, 10.0])
OBSTACLE_INITIAL_HEADING = np.deg2rad(65.0)  # heading toward the robot's path

MODES = [
    Mode("straight", omega=0.0),
    Mode("left", omega=0.35),
    Mode("right", omega=-0.35),
]

SCENARIO = ScenarioConfig(
    field_bounds=FIELD_BOUNDS,
    start=START,
    goal=GOAL,
    obstacle_vertices_local=OBSTACLE_VERTICES_LOCAL,
    obstacle_initial_position=OBSTACLE_INITIAL_POSITION,
    obstacle_initial_heading=OBSTACLE_INITIAL_HEADING,
    modes=MODES,
    speed=1.6,
    heading_noise_std=0.05,
    speed_noise_std=0.08,
    # speed limit (nominal + 3 std): the speed is clipped to it, so L_FWD = SPEED_MAX is an a.s. rate bound (5.16)
    speed_max=1.6 + 3 * 0.08,
    dt_coarse=0.96,  # spacing of the coarse time steps
    n_future_coarse=5,  # number of coarse time steps (including t = 0)
    fine_substeps=32,  # fine substeps per coarse step
    # jitter of the calibration start poses (the test trajectory uses the nominal pose)
    start_position_jitter_std=0.5,
    start_heading_jitter_std=np.deg2rad(8.0),
)

CAL_CFG = CalibrationConfig(
    delta=0.1,  # target coverage 0.9
    n_trajectories_per_mode=60,
    n_train_per_mode=60,
    cal_split_fraction=0.5,
    seed=42,
    # only "convexhull" is supported by calibration.CalibratedShape
)

# held-out obstacle behaviour: it turns left
TEST_MODE = "left"
TEST_SEED = 12345

# Rate bounds (5.16): the speed is clipped to SCENARIO.speed_max, so it bounds the motion in both directions.
L_FWD = SCENARIO.speed_max
L_BACK = L_FWD

# Fixed mean-shift bandwidth for the single-population drift agents (key-door, key-room, two-key, coverage
# experiment): several times their per-timestep spread, so exactly one cluster is found.
CLUSTERING_BANDWIDTH = 5.0
