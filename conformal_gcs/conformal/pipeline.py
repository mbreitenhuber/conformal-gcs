"""Open-loop conformal pipeline shared by the toy examples: trajectory generation -> mean predictor -> calibration
-> shape simplification -> rate bounds -> spacetime slabs (Ch. 5). Forward-only propagation is used everywhere; the
two-sided variant only in `compare_guarantee_options.py`.

Calibration runs in the obstacle-relative frame; `place_interval_shapes_at_instance` moves the result to world
coordinates for one obstacle instance.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
from conformal_region_designer.utils import conformalized_quantile

from .. import geometry
from ..config import CalibrationConfig, ScenarioConfig
from ..trajectory_generator import TrajectoryBatch, generate_calibration_batches, split_calibration_sets, stack_modes
from ..trajectory_predictor import MeanTrajectoryPredictor
from .calibration import CalibratedShape, TimeSeriesCalibrator, simplify_shape
from .interval_calibration import (
    IntervalShapes,
    finalize_timestep_shapes,
    fit_interval_beta,
    pooled_score,
    raw_timestep_scores,
)
from .regularity import fixed_bridging_regularity, fixed_regularity
from .spacetime_obstacle import (
    SpacetimeSlab,
    assemble_union_forward_only,
    assemble_union_mismatched_modes,
)


    # Dcal,1 residuals, kept for visualization only


def place_interval_shapes_at_instance(
    predictor: MeanTrajectoryPredictor,
    interval_shapes: IntervalShapes,
    instance_position: np.ndarray,
    instance_heading: float,
) -> Tuple[MeanTrajectoryPredictor, IntervalShapes]:
    """Moves `mean_future` and the shapes from the relative frame to world coordinates of one instance: the mean is
    rotated and translated, the shapes (residual space) only rotated."""
    instance_position = np.asarray(instance_position, dtype=float)

    world_predictor = MeanTrajectoryPredictor()
    world_predictor.mean_future = geometry.rotate_translate(predictor.mean_future, instance_heading, instance_position)

    def _place(shape: CalibratedShape) -> CalibratedShape:
        A_world, b_world = geometry.rotate_translate_hrep(shape.A, shape.b, instance_heading, np.zeros(2))
        interior_world = geometry.rotate_translate(shape.interior_point, instance_heading, np.zeros(2))
        return CalibratedShape(
            timestep_index=shape.timestep_index, A=A_world, b=b_world, interior_point=interior_world,
        )

    world_interval_shapes: IntervalShapes = {
        j: (
            {name: _place(shape) for name, shape in left.items()},
            {name: _place(shape) for name, shape in right.items()},
        )
        for j, (left, right) in interval_shapes.items()
    }
    return world_predictor, world_interval_shapes


def _fit_predictor_and_calibrator(
    scenario: ScenarioConfig, cal_cfg: CalibrationConfig, verbose: bool,
    mode_names: Optional[List[str]] = None,
    batch_generator: Optional[Callable[[ScenarioConfig, int, int], Dict[str, TrajectoryBatch]]] = None,
) -> Tuple[MeanTrajectoryPredictor, TimeSeriesCalibrator, Dict[str, np.ndarray], Dict[str, np.ndarray], List[str]]:
    """Fits the predictor, generates Dcal,1/Dcal,2 and fits the per-timestep shapes on Dcal,1. Shared by the
    single-object and joint pipelines. `mode_names`/`batch_generator` replace the per-mode batches (e.g. the fork
    dataset); the generator takes `(scenario, n_per_batch, seed)`.

    Returns `(predictor, calibrator, Z_cal_1_by_mode, Z_cal_2_by_mode, mode_names)`.
    """
    def log(msg: str) -> None:
        if verbose:
            print(msg)

    mode_names = mode_names if mode_names is not None else [m.name for m in scenario.modes]
    batch_generator = batch_generator if batch_generator is not None else generate_calibration_batches

    log("Generating training data for the mean predictor h (disjoint from calibration)...")
    train_batches = batch_generator(scenario, cal_cfg.n_train_per_mode, cal_cfg.seed + 1000)
    Y_train, _ = stack_modes(train_batches)
    predictor = MeanTrajectoryPredictor().fit(Y_train)

    log("Generating calibration data (Dcal,1 / Dcal,2)...")
    cal_batches = batch_generator(scenario, cal_cfg.n_trajectories_per_mode, cal_cfg.seed)
    dcal1_batches, dcal2_batches = split_calibration_sets(cal_batches, cal_cfg.cal_split_fraction, seed=cal_cfg.seed + 1)

    Z_cal_1_by_mode = {m: predictor.residuals(b.coarse) for m, b in dcal1_batches.items()}
    Z_cal_2_by_mode = {m: predictor.residuals(b.coarse) for m, b in dcal2_batches.items()}
    Z_cal_1 = np.concatenate([Z_cal_1_by_mode[m] for m in mode_names], axis=0)

    log("Fitting multi-modal shape templates (ConformalRegionTimeSeries.fit)...")
    calibrator = TimeSeriesCalibrator(scenario.n_future_coarse, cal_cfg)
    calibrator.fit(Z_cal_1)

    return predictor, calibrator, Z_cal_1_by_mode, Z_cal_2_by_mode, mode_names


@dataclass
class ForwardOnlyPipelineResult:
    """Result of `run_conformal_pipeline_forward_only` (the `L_back` half of the regularity is unused)."""

    predictor: MeanTrajectoryPredictor  # relative frame
    calibrator: TimeSeriesCalibrator
    timestep_shapes: Dict[int, Dict[str, CalibratedShape]]  # RELATIVE frame,
    regularity: Dict[str, List[Tuple[np.ndarray, np.ndarray]]]
    bridging_regularity: Dict[str, Tuple[np.ndarray, np.ndarray]]
    slabs: List[SpacetimeSlab]  # WORLD frame
    empirical_coverage: float
    Z_cal_1_by_mode: Dict[str, np.ndarray]  # relative frame, true mode label per trajectory
    Z_cal_2_by_mode: Dict[str, np.ndarray]


def _finish_pipeline_forward_only(
    scenario: ScenarioConfig,
    predictor: MeanTrajectoryPredictor,
    calibrator: TimeSeriesCalibrator,
    target_score: float,
    beta: np.ndarray,
    n_timesteps: int,
    L_fwd: float,
    n_facets: int,
    verbose: bool,
) -> Tuple[
    Dict[int, Dict[str, CalibratedShape]],
    Dict[str, List[Tuple[np.ndarray, np.ndarray]]],
    Dict[str, Tuple[np.ndarray, np.ndarray]],
    List[SpacetimeSlab],
]:
    """Forward-only steps after the quantile `C` is known: offsets (5.6), facet simplification, rate bounds and
    `assemble_union_forward_only`. Returns `(timestep_shapes, regularity, bridging_regularity, slabs)`, shapes in the
    relative frame, slabs in world coordinates."""
    def log(msg: str) -> None:
        if verbose:
            print(msg)

    log("Finalizing per-timestep calibrated offsets (5.6)...")
    timestep_shapes = finalize_timestep_shapes(calibrator, target_score, beta, n_timesteps)
    # simplify before the rate bounds (they are indexed by the facets)
    timestep_shapes = {
        t: {name: simplify_shape(s, n_facets) for name, s in shapes.items()}
        for t, shapes in timestep_shapes.items()
    }

    log("Estimating forward-only regularity constant (5.16)...")
    regularity = fixed_regularity(scenario, timestep_shapes, L_fwd, 0.0)  # L_back unused
    bridging_regularity = fixed_bridging_regularity(scenario, timestep_shapes, L_fwd, 0.0)

    log("Assembling forward-only spacetime obstacle slabs (5.18), (5.24)...")
    world_predictor, world_timestep_shapes = place_interval_shapes_at_instance(
        predictor, {t: (shapes, {}) for t, shapes in timestep_shapes.items()},
        scenario.obstacle_initial_position, scenario.obstacle_initial_heading,
    )
    world_timestep_shapes = {t: left for t, (left, _right) in world_timestep_shapes.items()}
    slabs = assemble_union_forward_only(
        scenario, world_predictor, world_timestep_shapes, regularity, bridging_regularity,
    )
    n_tracks_found = len({s.mode for s in slabs})
    log(f"    built {len(slabs)} spacetime slabs across {n_tracks_found} (timestep, cluster) sources")

    return timestep_shapes, regularity, bridging_regularity, slabs


def run_conformal_pipeline_forward_only(
    scenario: ScenarioConfig,
    cal_cfg: CalibrationConfig,
    L_fwd: float,
    n_facets: int = 4,
    n_check_per_mode: int = 200,
    verbose: bool = True,
    mode_names: Optional[List[str]] = None,
    batch_generator: Optional[Callable[[ScenarioConfig, int, int], Dict[str, TrajectoryBatch]]] = None,
) -> ForwardOnlyPipelineResult:
    """Open-loop pipeline with per-timestep calibration (5.7)-(5.13) and forward-only tubes (5.18). Needs no mode
    identity across timesteps, so a forking population is processed over the full horizon. `mode_names` /
    `batch_generator` select another dataset (e.g. `generate_fork_batches_from_start`)."""
    def log(msg: str) -> None:
        if verbose:
            print(msg)

    n_intervals = scenario.n_future_coarse - 1
    prep = _prepare_forward_only(scenario, cal_cfg, verbose, mode_names, batch_generator)
    cal2_scores = prep["cal2_scores"]
    conf_delta = conformalized_quantile(cal2_scores.shape[0], cal_cfg.coverage_level)
    target_score = float(np.quantile(cal2_scores, conf_delta))
    log(f"    target_score C = {target_score:.4f}")

    timestep_shapes, regularity, bridging_regularity, slabs = _finish_pipeline_forward_only(
        scenario, prep["predictor"], prep["calibrator"], target_score, prep["beta"], n_intervals, L_fwd, n_facets,
        verbose,
    )

    check_scores = _forward_only_check_scores(scenario, cal_cfg, prep, n_check_per_mode, batch_generator)
    empirical_coverage = float(np.mean(check_scores <= target_score))
    log(
        f"    empirical coverage on {check_scores.shape[0]} fresh trajectories: {empirical_coverage:.3f} "
        f"(target 1-delta = {cal_cfg.coverage_level:.3f})"
    )

    return ForwardOnlyPipelineResult(
        predictor=prep["predictor"],
        calibrator=prep["calibrator"],
        timestep_shapes=timestep_shapes,
        regularity=regularity,
        bridging_regularity=bridging_regularity,
        slabs=slabs,
        empirical_coverage=empirical_coverage,
        Z_cal_1_by_mode=prep["Z_cal_1_by_mode"],
        Z_cal_2_by_mode=prep["Z_cal_2_by_mode"],
    )


def _prepare_forward_only(
    scenario: ScenarioConfig,
    cal_cfg: CalibrationConfig,
    verbose: bool,
    mode_names: Optional[List[str]],
    batch_generator: Optional[Callable[[ScenarioConfig, int, int], Dict[str, TrajectoryBatch]]],
) -> Dict[str, object]:
    """Per-object steps up to the quantile: predictor and per-timestep shapes on Dcal,1, normalization beta (5.11),
    and the Dcal,2 scores (max over timesteps). Shared by the single-object and joint pipelines."""
    if verbose:
        print("Pooling non-conformity scores per timestep ((5.7)-(5.11), mismatched modes allowed)...")
    n_intervals = scenario.n_future_coarse - 1
    predictor, calibrator, Z_cal_1_by_mode, Z_cal_2_by_mode, mode_names = _fit_predictor_and_calibrator(
        scenario, cal_cfg, verbose, mode_names=mode_names, batch_generator=batch_generator,
    )
    Z_cal_1 = np.concatenate([Z_cal_1_by_mode[m] for m in mode_names], axis=0)
    Z_cal_2 = np.concatenate([Z_cal_2_by_mode[m] for m in mode_names], axis=0)
    R_dcal1 = raw_timestep_scores(calibrator, n_intervals, Z_cal_1)
    beta = fit_interval_beta(R_dcal1, cal_cfg.coverage_level)
    # per-column normalization of the (N, n_timesteps) score matrix (5.11)
    R_dcal2 = raw_timestep_scores(calibrator, n_intervals, Z_cal_2)
    return dict(
        predictor=predictor, calibrator=calibrator, Z_cal_1_by_mode=Z_cal_1_by_mode,
        Z_cal_2_by_mode=Z_cal_2_by_mode, beta=beta, cal2_scores=pooled_score(R_dcal2, beta),
    )


def _forward_only_check_scores(
    scenario: ScenarioConfig,
    cal_cfg: CalibrationConfig,
    prep: Dict[str, object],
    n_check_per_mode: int,
    batch_generator: Optional[Callable[[ScenarioConfig, int, int], Dict[str, TrajectoryBatch]]],
) -> np.ndarray:
    """Pooled scores of fresh held-out trajectories (seed `cal_cfg.seed + 2000`), one per trajectory."""
    n_intervals = scenario.n_future_coarse - 1
    check_generator = batch_generator if batch_generator is not None else generate_calibration_batches
    check_batches = check_generator(scenario, n_check_per_mode, cal_cfg.seed + 2000)
    Y_check, _ = stack_modes(check_batches)
    Z_check = prep["predictor"].residuals(Y_check)
    R_check = raw_timestep_scores(prep["calibrator"], n_intervals, Z_check)
    return pooled_score(R_check, prep["beta"])


@dataclass
class JointForwardOnlyPipelineResult:
    """`run_joint_conformal_pipeline_forward_only`'s return type: one `ForwardOnlyPipelineResult` per object (same
    order as the inputs), all inflated with ONE shared `target_score`, plus the joint held-out coverage (fraction
    of fresh scenes in which every object's region held at once). Each result's own `empirical_coverage` is the
    marginal coverage of that object at the shared score."""

    results: List[ForwardOnlyPipelineResult]
    target_score: float
    joint_empirical_coverage: float


def run_joint_conformal_pipeline_forward_only(
    scenarios: List[ScenarioConfig],
    cal_cfgs: List[CalibrationConfig],
    L_fwds: List[float],
    batch_generators: Optional[List[Optional[Callable[[ScenarioConfig, int, int], Dict[str, TrajectoryBatch]]]]] = None,
    n_facets: int = 4,
    n_check_per_mode: int = 200,
    verbose: bool = True,
) -> JointForwardOnlyPipelineResult:
    """Joint calibration over timesteps and objects (5.12): the Dcal,2 scores of the n-th draw of every object are
    max-pooled into one scene score, and one quantile inflates all objects. Needs the same number of Dcal,2 and check
    trajectories per object (checked). Everything else is per object."""
    def log(msg: str) -> None:
        if verbose:
            print(msg)

    n_obj = len(scenarios)
    if batch_generators is None:
        batch_generators = [None] * n_obj
    if {len(cal_cfgs), len(L_fwds), len(batch_generators)} != {n_obj}:
        raise ValueError("scenarios/cal_cfgs/L_fwds/batch_generators must have matching lengths")
    if len({round(cfg.coverage_level, 12) for cfg in cal_cfgs}) != 1:
        raise ValueError("every object's CalibrationConfig.delta must match for one shared target_score")

    preps = []
    for k, (scenario, cal_cfg, gen) in enumerate(zip(scenarios, cal_cfgs, batch_generators)):
        log(f"--- object {k + 1}/{n_obj}: fitting predictor and per-timestep shapes ---")
        preps.append(_prepare_forward_only(scenario, cal_cfg, verbose, None, gen))

    sizes = [p["cal2_scores"].shape[0] for p in preps]
    if len(set(sizes)) != 1:
        raise ValueError(f"every object needs the same number of Dcal,2 trajectories to pair scenes; got {sizes}")
    scene_scores = np.maximum.reduce([p["cal2_scores"] for p in preps])
    conf_delta = conformalized_quantile(sizes[0], cal_cfgs[0].coverage_level)
    target_score = float(np.quantile(scene_scores, conf_delta))
    log(f"    shared target_score C = {target_score:.4f} (pooled over {n_obj} objects, {sizes[0]} scenes)")

    results: List[ForwardOnlyPipelineResult] = []
    check_scores_list = []
    for scenario, cal_cfg, L_fwd, gen, prep in zip(scenarios, cal_cfgs, L_fwds, batch_generators, preps):
        n_intervals = scenario.n_future_coarse - 1
        timestep_shapes, regularity, bridging_regularity, slabs = _finish_pipeline_forward_only(
            scenario, prep["predictor"], prep["calibrator"], target_score, prep["beta"], n_intervals, L_fwd,
            n_facets, verbose,
        )
        check_scores = _forward_only_check_scores(scenario, cal_cfg, prep, n_check_per_mode, gen)
        check_scores_list.append(check_scores)
        results.append(ForwardOnlyPipelineResult(
            predictor=prep["predictor"], calibrator=prep["calibrator"], timestep_shapes=timestep_shapes,
            regularity=regularity, bridging_regularity=bridging_regularity, slabs=slabs,
            empirical_coverage=float(np.mean(check_scores <= target_score)),
            Z_cal_1_by_mode=prep["Z_cal_1_by_mode"], Z_cal_2_by_mode=prep["Z_cal_2_by_mode"],
        ))

    check_sizes = [len(s) for s in check_scores_list]
    if len(set(check_sizes)) != 1:
        raise ValueError(f"every object's held-out check batch must have the same size; got {check_sizes}")
    joint_empirical_coverage = float(np.mean(np.maximum.reduce(check_scores_list) <= target_score))
    log(
        f"    JOINT empirical coverage on {check_sizes[0]} fresh scenes (all {n_obj} objects at once): "
        f"{joint_empirical_coverage:.3f} (target 1-delta = {cal_cfgs[0].coverage_level:.3f})"
    )
    return JointForwardOnlyPipelineResult(
        results=results, target_score=target_score, joint_empirical_coverage=joint_empirical_coverage,
    )


@dataclass
class MismatchedModesPipelineResult:
    """Result of `run_conformal_pipeline_mismatched_modes` (two-sided propagation, `L_back` used)."""

    predictor: MeanTrajectoryPredictor  # relative frame
    calibrator: TimeSeriesCalibrator
    timestep_shapes: Dict[int, Dict[str, CalibratedShape]]  # RELATIVE frame,
    # keys 0..n_future_coarse-1: all timesteps
    regularity: Dict[str, List[Tuple[np.ndarray, np.ndarray]]]
    bridging_regularity: Dict[str, Tuple[np.ndarray, np.ndarray]]
    slabs: List[SpacetimeSlab]  # WORLD frame
    empirical_coverage: float
    Z_cal_1_by_mode: Dict[str, np.ndarray]
    Z_cal_2_by_mode: Dict[str, np.ndarray]


def run_conformal_pipeline_mismatched_modes(
    scenario: ScenarioConfig,
    cal_cfg: CalibrationConfig,
    L_fwd: float,
    L_back: float,
    n_facets: int = 4,
    n_check_per_mode: int = 200,
    verbose: bool = True,
    mode_names: Optional[List[str]] = None,
    batch_generator: Optional[Callable[[ScenarioConfig, int, int], Dict[str, TrajectoryBatch]]] = None,
) -> MismatchedModesPipelineResult:
    """Per-timestep calibration with two-sided propagation (Remark 5.4.4) over every (left, right) cluster pair
    (`assemble_union_mismatched_modes`). Uses all timesteps, since each can be a right endpoint."""
    def log(msg: str) -> None:
        if verbose:
            print(msg)

    n_timesteps = scenario.n_future_coarse
    predictor, calibrator, Z_cal_1_by_mode, Z_cal_2_by_mode, mode_names = _fit_predictor_and_calibrator(
        scenario, cal_cfg, verbose, mode_names=mode_names, batch_generator=batch_generator,
    )
    Z_cal_1 = np.concatenate([Z_cal_1_by_mode[m] for m in mode_names], axis=0)
    Z_cal_2 = np.concatenate([Z_cal_2_by_mode[m] for m in mode_names], axis=0)

    log("Pooling non-conformity scores per timestep ((5.7)-(5.11), mismatched modes allowed)...")
    R_dcal1 = raw_timestep_scores(calibrator, n_timesteps, Z_cal_1)
    beta = fit_interval_beta(R_dcal1, cal_cfg.coverage_level)
    R_dcal2 = raw_timestep_scores(calibrator, n_timesteps, Z_cal_2)
    cal2_scores = pooled_score(R_dcal2, beta)
    conf_delta = conformalized_quantile(cal2_scores.shape[0], cal_cfg.coverage_level)
    target_score = float(np.quantile(cal2_scores, conf_delta))
    log(f"    target_score C = {target_score:.4f}")

    log("Finalizing per-timestep calibrated offsets (5.6)...")
    timestep_shapes = finalize_timestep_shapes(calibrator, target_score, beta, n_timesteps)
    timestep_shapes = {
        t: {name: simplify_shape(s, n_facets) for name, s in shapes.items()}
        for t, shapes in timestep_shapes.items()
    }

    log("Estimating bidirectional regularity constants (5.16)...")
    regularity = fixed_regularity(scenario, timestep_shapes, L_fwd, L_back)
    bridging_regularity = fixed_bridging_regularity(scenario, timestep_shapes, L_fwd, L_back)

    log("Assembling mismatched-modes spacetime obstacle slabs (cross product union, Remark 5.4.4, (5.24))...")
    world_predictor, world_timestep_shapes = place_interval_shapes_at_instance(
        predictor, {t: (shapes, {}) for t, shapes in timestep_shapes.items()},
        scenario.obstacle_initial_position, scenario.obstacle_initial_heading,
    )
    world_timestep_shapes = {t: left for t, (left, _right) in world_timestep_shapes.items()}
    slabs = assemble_union_mismatched_modes(
        scenario, world_predictor, world_timestep_shapes, regularity, bridging_regularity,
    )
    log(f"    built {len(slabs)} spacetime slabs (mismatched-modes cross product)")

    check_generator = batch_generator if batch_generator is not None else generate_calibration_batches
    check_batches = check_generator(scenario, n_check_per_mode, cal_cfg.seed + 2000)
    Y_check, _ = stack_modes(check_batches)
    Z_check = predictor.residuals(Y_check)
    R_check = raw_timestep_scores(calibrator, n_timesteps, Z_check)
    check_scores = pooled_score(R_check, beta)
    empirical_coverage = float(np.mean(check_scores <= target_score))
    log(
        f"    empirical coverage on {Z_check.shape[0]} fresh trajectories: {empirical_coverage:.3f} "
        f"(target 1-delta = {cal_cfg.coverage_level:.3f})"
    )

    return MismatchedModesPipelineResult(
        predictor=predictor,
        calibrator=calibrator,
        timestep_shapes=timestep_shapes,
        regularity=regularity,
        bridging_regularity=bridging_regularity,
        slabs=slabs,
        empirical_coverage=empirical_coverage,
        Z_cal_1_by_mode=Z_cal_1_by_mode,
        Z_cal_2_by_mode=Z_cal_2_by_mode,
    )
