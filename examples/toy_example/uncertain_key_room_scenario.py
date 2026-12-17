"""Uncertain-key room (Sec. 7.2.4): the erosion machinery of `uncertain_key_scenario.py`, but with an L-shaped wall
pair plus a door enclosing only the goal's corner, and two robots of different speed. The slow robot cannot reach the
key within the horizon, so its solve fails by design. Reuses `run_uncertain_key_pipeline`."""
from __future__ import annotations

import numpy as np
from conformal_region_designer.clustering import MeanShiftClustering

from conformal_gcs.config import CalibrationConfig, Mode, ScenarioConfig
from conformal_gcs.conformal.spacetime_obstacle import fixed_box_slab

from .scenario import FIELD_BOUNDS, GOAL, START
from .scenario import CLUSTERING_BANDWIDTH
from .uncertain_key_scenario import (
    KEY_MARKER_VERTICES_LOCAL,
    UncertainKeyPipelineResult,
    run_uncertain_key_pipeline,
)

# Certain geometry: L-shaped walls around the goal corner, the door fills the gap at the L's inner corner.
WALL_A_LOWER = np.array([14.5, 16.0])   # vertical wall: x in [14.5, 15.5], y in [16, 20]
WALL_A_UPPER = np.array([15.5, 20.0])
WALL_B_LOWER = np.array([16.0, 14.5])   # horizontal wall: x in [16, 20], y in [14.5, 15.5]
WALL_B_UPPER = np.array([20.0, 15.5])

# The door overlaps both walls, but none of its edges coincides with a wall edge: coincident edges would flip two
# hyperplane rows at once, which the adjacency check (exactly one row difference) misses.
DOOR_LOWER = np.array([14.5, 14.5])
DOOR_UPPER = np.array([16, 16])

# Key's best-guess position at t=0: outside the room, off the start-goal diagonal.
KEY_INITIAL_POSITION = np.array([5.0, 12.5])

# Same horizon as uncertain_key_scenario.py (15 s).
T_HORIZON = 15.0

KEY_SCENARIO = ScenarioConfig(
    field_bounds=FIELD_BOUNDS,
    start=START,
    goal=GOAL,
    obstacle_vertices_local=np.zeros((1, 2)),  # degenerate point: erosion uses KEY_FOOTPRINT_RADIUS instead
    obstacle_initial_position=KEY_INITIAL_POSITION,
    obstacle_initial_heading=0.0,
    modes=[Mode("static", omega=0.0)],
    speed=0.0, heading_noise_std=0.0, speed_noise_std=0.0,
    dt_coarse=5.0, n_future_coarse=3, fine_substeps=32,
)

KEY_CAL_CFG = CalibrationConfig(
    delta=0.1, n_trajectories_per_mode=60, n_train_per_mode=60, cal_split_fraction=0.5,
    seed=91,
    clustering=MeanShiftClustering(bandwidth=CLUSTERING_BANDWIDTH),
)

# Rate bound of the key's drift (5.16); matches the spread of the earlier i.i.d. noise model at 15 s (v = 2 * 1.05 / 15).
KEY_MAX_DRIFT_SPEED = 0.14

# Key footprint rho for the erosion (5.28).
KEY_FOOTPRINT_RADIUS = 2.0


WALL_A_SLAB = fixed_box_slab("wall", WALL_A_LOWER, WALL_A_UPPER, T_HORIZON)
WALL_B_SLAB = fixed_box_slab("wall", WALL_B_LOWER, WALL_B_UPPER, T_HORIZON)
DOOR_SLAB = fixed_box_slab("door", DOOR_LOWER, DOOR_UPPER, T_HORIZON)
WALL_SLABS = [WALL_A_SLAB, WALL_B_SLAB]  # always-avoided, in BOTH the locked and unlocked layers


def run_uncertain_key_room_pipeline(verbose: bool = True) -> UncertainKeyPipelineResult:
    """`uncertain_key_scenario.run_uncertain_key_pipeline` with this module's scenario, speed bound and footprint."""
    return run_uncertain_key_pipeline(
        KEY_SCENARIO, KEY_CAL_CFG, KEY_MAX_DRIFT_SPEED, KEY_FOOTPRINT_RADIUS, verbose=verbose,
    )
