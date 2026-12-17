"""Uncertain key that unlocks a door in a wall (base for `uncertain_key_room_scenario.py`).

Two walls along y = 15 and a door in the gap form one certain barrier, so the robot must collect the key. The key
drifts from its last observed position at a bounded speed; its position is calibrated with the forward-only pipeline,
and the confidence tube is eroded by the key footprint into the inner key certificate (`key_region.py`). The key is a
point, so the obstacle dilation (5.24) is zero.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List

import numpy as np
from conformal_region_designer.clustering import MeanShiftClustering

from conformal_gcs import geometry
from conformal_gcs.config import CalibrationConfig, Mode, ScenarioConfig
from conformal_gcs.conformal.key_region import KEY_MARGIN, erode_key_union_forward_only
from conformal_gcs.conformal.pipeline import (
    ForwardOnlyPipelineResult,
    JointForwardOnlyPipelineResult,
    place_interval_shapes_at_instance,
    run_conformal_pipeline_forward_only,
    run_joint_conformal_pipeline_forward_only,
)
from conformal_gcs.conformal.spacetime_obstacle import SpacetimeSlab, fixed_box_slab
from conformal_gcs.trajectory_generator import TrajectoryBatch, generate_drifting_batches

from .scenario import FIELD_BOUNDS, GOAL, START
# fixed mean-shift bandwidth: the single drifting population is one cluster
from .scenario import CLUSTERING_BANDWIDTH

# --- certain geometry: two walls and a door across the field at y = 15, over the whole horizon
WALL_Y_LOWER, WALL_Y_UPPER = 14.5, 15.5

# Walls and door overlap by SEAM_OVERLAP: with an exactly shared boundary, crossing it flips two rows at once and
# the adjacency rule (cells differ in exactly one row) misses the edge.
SEAM_OVERLAP = 0.3
WALL_A_LOWER = np.array([0.0, WALL_Y_LOWER])
WALL_A_UPPER = np.array([9.0 + SEAM_OVERLAP, WALL_Y_UPPER])
WALL_B_LOWER = np.array([11.0 - SEAM_OVERLAP, WALL_Y_LOWER])
WALL_B_UPPER = np.array([20.0, WALL_Y_UPPER])
DOOR_LOWER = np.array([9.0, WALL_Y_LOWER])
DOOR_UPPER = np.array([11.0, WALL_Y_UPPER])

# best-guess key position at t = 0
KEY_INITIAL_POSITION = np.array([7.5, 7.5])

# horizon dt_coarse * n_future_coarse = 15 s
T_HORIZON = 15.0

KEY_SCENARIO = ScenarioConfig(
    field_bounds=FIELD_BOUNDS,
    start=START,
    goal=GOAL,
    obstacle_vertices_local=np.zeros((1, 2)),  # point: circumradius 0, no dilation
    obstacle_initial_position=KEY_INITIAL_POSITION,
    obstacle_initial_heading=0.0,  # a point has no heading
    modes=[Mode("static", omega=0.0)],
    speed=0.0, heading_noise_std=0.0, speed_noise_std=0.0,  # unused: the motion
    # comes from generate_drifting_batches
    dt_coarse=5.0, n_future_coarse=3, fine_substeps=32,
)

KEY_CAL_CFG = CalibrationConfig(
    delta=0.1, n_trajectories_per_mode=60, n_train_per_mode=60, cal_split_fraction=0.5,
    seed=71,
    clustering=MeanShiftClustering(bandwidth=CLUSTERING_BANDWIDTH),  # large fixed
    # bandwidth: exactly one cluster
)

# The key drifts at a bounded speed (generate_drifting_batches), so KEY_MAX_DRIFT_SPEED is the rate bound (5.16).
# v = 0.22 matches the spread of the earlier noise model at 15 s (per-axis std v/2 * t).
KEY_MAX_DRIFT_SPEED = 0.22

# key footprint rho, used for the erosion
KEY_FOOTPRINT_RADIUS = 4.5

# small diamond drawn as the key's footprint at t = 0 (visualization only; the calibrated key is a point)
KEY_MARKER_VERTICES_LOCAL = np.array([[0.2, 0.0], [0.0, 0.2], [-0.2, 0.0], [0.0, -0.2]])


WALL_A_SLAB = fixed_box_slab("wall", WALL_A_LOWER, WALL_A_UPPER, T_HORIZON)
WALL_B_SLAB = fixed_box_slab("wall", WALL_B_LOWER, WALL_B_UPPER, T_HORIZON)
DOOR_SLAB = fixed_box_slab("door", DOOR_LOWER, DOOR_UPPER, T_HORIZON)
WALL_SLABS = [WALL_A_SLAB, WALL_B_SLAB]  # avoided in every layer


def _drift_generator(max_drift_speed: float) -> Callable[[ScenarioConfig, int, int], Dict[str, TrajectoryBatch]]:
    """`generate_drifting_batches` with the speed bound fixed, in the `(scenario, n, seed)` form the pipelines'
    `batch_generator` hook takes."""
    def gen(scenario: ScenarioConfig, n_per_batch: int, seed: int) -> Dict[str, TrajectoryBatch]:
        return generate_drifting_batches(scenario, n_per_batch, max_drift_speed, seed)
    return gen


def _world_calibration_coarse(scenario: ScenarioConfig, result: ForwardOnlyPipelineResult) -> np.ndarray:
    """All calibration trajectories (Dcal,1 and Dcal,2) in WORLD coordinates, `(n, n_future_coarse, 2)`, for
    visualization only: the residuals are rotated like the shapes and added to the world-frame mean
    (same treatment as `pipeline.place_interval_shapes_at_instance`)."""
    names = list(result.Z_cal_1_by_mode.keys())
    Z = np.concatenate([result.Z_cal_1_by_mode[m] for m in names] + [result.Z_cal_2_by_mode[m] for m in names], axis=0)
    heading, position = scenario.obstacle_initial_heading, scenario.obstacle_initial_position
    world_mean = geometry.rotate_translate(result.predictor.mean_future, heading, position)
    return geometry.rotate_translate(Z, heading, np.zeros(2)) + world_mean[None, :, :]


def _erode(
    scenario: ScenarioConfig, result: ForwardOnlyPipelineResult, rho: float, L: float, mode: str,
) -> List[SpacetimeSlab]:
    """Places the result's per-timestep shapes at the key and erodes them with `rho - KEY_MARGIN` (as in the closed
    loop)."""
    world_predictor, placed = place_interval_shapes_at_instance(
        result.predictor, {t: (shapes, {}) for t, shapes in result.timestep_shapes.items()},
        scenario.obstacle_initial_position, scenario.obstacle_initial_heading,
    )
    world_shapes = {t: left for t, (left, _right) in placed.items()}
    return erode_key_union_forward_only(
        scenario, world_predictor.mean_future, world_shapes, rho - KEY_MARGIN, L, mode=mode,
    )


@dataclass
class UncertainKeyPipelineResult:
    pipeline: ForwardOnlyPipelineResult
    key_uncertainty_slabs: List[SpacetimeSlab]  # raw tube, mode="key_uncertainty"
    key_regions: List[SpacetimeSlab]  # inner key certificate, mode="key",
    # used for the key transition
    calibration_coarse: np.ndarray = None  # (n, n_future_coarse, 2) world-frame calibration points


def run_uncertain_key_pipeline(
    scenario: ScenarioConfig = KEY_SCENARIO,
    cal_cfg: CalibrationConfig = KEY_CAL_CFG,
    max_drift_speed: float = KEY_MAX_DRIFT_SPEED,
    footprint_radius: float = KEY_FOOTPRINT_RADIUS,
    verbose: bool = True,
) -> UncertainKeyPipelineResult:
    """Calibrates the key position with the forward-only pipeline at the speed bound `max_drift_speed` and erodes the
    tube into the inner key certificate (`key_region.erode_key_union_forward_only`). Defaults are this module's key."""
    def log(msg: str) -> None:
        if verbose:
            print(msg)

    log("=== Key (uncertain position, Option 3) ===")
    pipeline = run_conformal_pipeline_forward_only(
        scenario, cal_cfg, max_drift_speed, verbose=verbose, batch_generator=_drift_generator(max_drift_speed),
    )

    # renamed for the legend/style lookup (palette.slab_class)
    key_uncertainty_slabs = pipeline.slabs
    for slab in key_uncertainty_slabs:
        slab.mode = "key_uncertainty"

    log("Eroding the key's raw confidence tube into a guaranteed-reachable region D_t^m...")
    key_regions = _erode(scenario, pipeline, footprint_radius, max_drift_speed, "key")
    log(f"    built {len(key_regions)} eroded key region(s) (rho={footprint_radius})")

    return UncertainKeyPipelineResult(
        pipeline=pipeline, key_uncertainty_slabs=key_uncertainty_slabs, key_regions=key_regions,
        calibration_coarse=_world_calibration_coarse(scenario, pipeline),
    )


@dataclass
class JointUncertainKeyPipelineResult:
    joint: JointForwardOnlyPipelineResult  # per key: ForwardOnlyPipelineResult;
    # .target_score is the shared quantile, .joint_empirical_coverage the joint held-out coverage
    key_uncertainty_slabs: List[List[SpacetimeSlab]]  # per key: raw tube
    key_regions: List[List[SpacetimeSlab]]  # per key: inner key certificate


def run_joint_uncertain_key_pipeline(
    scenarios: List[ScenarioConfig],
    cal_cfgs: List[CalibrationConfig],
    max_drift_speeds: List[float],
    footprint_radii: List[float],
    uncertainty_modes: List[str],
    region_modes: List[str],
    verbose: bool = True,
) -> JointUncertainKeyPipelineResult:
    """Several keys with one joint calibration (5.12) (`run_joint_conformal_pipeline_forward_only`), then each key's
    tube is eroded with its own speed bound and rho. All lists have one entry per key; `uncertainty_modes` /
    `region_modes` name the slabs (e.g. "key_a_uncertainty" / "key_a")."""
    def log(msg: str) -> None:
        if verbose:
            print(msg)

    n = len(scenarios)
    lengths = {len(cal_cfgs), len(max_drift_speeds), len(footprint_radii), len(uncertainty_modes), len(region_modes)}
    if lengths != {n}:
        raise ValueError(
            "scenarios/cal_cfgs/max_drift_speeds/footprint_radii/uncertainty_modes/region_modes must all have "
            f"matching lengths, got scenarios={n} and others={sorted(lengths)}"
        )

    joint = run_joint_conformal_pipeline_forward_only(
        scenarios, cal_cfgs, list(max_drift_speeds),
        batch_generators=[_drift_generator(v) for v in max_drift_speeds], verbose=verbose,
    )

    key_uncertainty_slabs: List[List[SpacetimeSlab]] = []
    key_regions: List[List[SpacetimeSlab]] = []
    for scenario, result, v, footprint_radius, uncertainty_mode, region_mode in zip(
        scenarios, joint.results, max_drift_speeds, footprint_radii, uncertainty_modes, region_modes,
    ):
        slabs = result.slabs
        for slab in slabs:
            slab.mode = uncertainty_mode
        key_uncertainty_slabs.append(slabs)

        log(f"Eroding key's (jointly-calibrated) confidence tube into a guaranteed-reachable region "
            f"D_t^m (mode={region_mode!r})...")
        regions = _erode(scenario, result, footprint_radius, v, region_mode)
        log(f"    built {len(regions)} eroded key region(s) (rho={footprint_radius})")
        key_regions.append(regions)

    return JointUncertainKeyPipelineResult(
        joint=joint, key_uncertainty_slabs=key_uncertainty_slabs, key_regions=key_regions,
    )
