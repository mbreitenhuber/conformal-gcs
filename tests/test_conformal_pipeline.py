"""Monte-Carlo coverage check of the library's per-timestep calibration (`TimeSeriesCalibrator`, with the axis fix of
`FixedConformalRegionTimeSeries`). A sanity check, not the thesis guarantee (that is `test_interval_calibration.py`):
it asserts only a loose bound so a broken pipeline fails loudly."""
from __future__ import annotations

import numpy as np

from conformal_gcs.config import CalibrationConfig, Mode, ScenarioConfig
from conformal_gcs.conformal.calibration import TimeSeriesCalibrator

from conformal_gcs.trajectory_generator import (
    generate_calibration_batches,
    split_calibration_sets,
    stack_modes,
)
from conformal_gcs.trajectory_predictor import MeanTrajectoryPredictor

_SCENARIO = ScenarioConfig(
    field_bounds=(0.0, 20.0, 0.0, 20.0),
    start=np.array([2.0, 2.0]),
    goal=np.array([18.0, 18.0]),
    obstacle_vertices_local=np.array(
        [[1.6, 0.0], [0.5, 1.4], [-1.3, 0.9], [-1.1, -1.0], [0.4, -1.3]]
    ),
    obstacle_initial_position=np.array([9.5, 6.5]),
    obstacle_initial_heading=np.deg2rad(65.0),
    modes=[Mode("straight", 0.0), Mode("left", 0.35), Mode("right", -0.35)],
    speed=1.6,
    heading_noise_std=0.05,
    speed_noise_std=0.08,
    dt_coarse=0.6,
    n_future_coarse=6,  # smaller than the full toy example, for test speed
    fine_substeps=4,
)

_CAL_CFG = CalibrationConfig(
    delta=0.1,
    n_trajectories_per_mode=150,
    n_train_per_mode=150,
    cal_split_fraction=0.5,
    seed=7,
)


def test_empirical_coverage_sanity():
    mode_names = [m.name for m in _SCENARIO.modes]

    train_batches = generate_calibration_batches(_SCENARIO, _CAL_CFG.n_train_per_mode, seed=_CAL_CFG.seed + 1000)
    Y_train, _ = stack_modes(train_batches)
    predictor = MeanTrajectoryPredictor().fit(Y_train)

    cal_batches = generate_calibration_batches(_SCENARIO, _CAL_CFG.n_trajectories_per_mode, seed=_CAL_CFG.seed)
    dcal1, dcal2 = split_calibration_sets(cal_batches, _CAL_CFG.cal_split_fraction, seed=_CAL_CFG.seed + 1)

    Z_cal_1_by_mode = {m: predictor.residuals(b.coarse) for m, b in dcal1.items()}
    Z_cal_1 = np.concatenate([Z_cal_1_by_mode[m] for m in mode_names], axis=0)
    Z_cal_2 = np.concatenate([predictor.residuals(dcal2[m].coarse) for m in mode_names], axis=0)

    calibrator = TimeSeriesCalibrator(_SCENARIO.n_future_coarse, _CAL_CFG)
    calibrator.fit(Z_cal_1)
    calibrator.conformalize(Z_cal_2)



    check_batches = generate_calibration_batches(_SCENARIO, 200, seed=_CAL_CFG.seed + 2000)
    Y_check, _ = stack_modes(check_batches)
    Z_check = predictor.residuals(Y_check)
    scores = calibrator.calculate_scores(Z_check)
    coverage = float(np.mean(scores <= 0))

    print(f"\nempirical coverage: {coverage:.3f} (target 1-delta = {_CAL_CFG.coverage_level:.3f})")
    assert np.isfinite(coverage)
    assert 0.05 < coverage <= 1.0  # catches a badly broken pipeline, not a strict guarantee
