"""Unit + integration tests for `conformal_gcs.conformal.interval_calibration`
(the per-timestep joint calibration used by Options 1 and 3).

Hand-computed synthetic cases for the pure functions (`fit_interval_beta`,
`pooled_score`, `offset_shape`), plus a real-fitting
regression/coverage sanity check reusing `test_conformal_pipeline.py`'s own
scenario, to catch indexing/axis bugs that a purely synthetic test could miss.
"""
from __future__ import annotations

import numpy as np

from conformal_gcs.config import CalibrationConfig
from conformal_gcs.conformal.calibration import CalibratedShape, TimeSeriesCalibrator
from conformal_gcs.conformal.interval_calibration import (
    fit_interval_beta,
    offset_shape,
    pooled_score,
    raw_timestep_scores,
)
from conformal_gcs.trajectory_generator import generate_calibration_batches, stack_modes
from conformal_gcs.trajectory_predictor import MeanTrajectoryPredictor

from .test_conformal_pipeline import _CAL_CFG, _SCENARIO


def test_fit_interval_beta_matches_hand_formula_and_zeros_out_all_inf_column():
    # Column 0: finite [1.0, 2.0, 3.0]. Column 1: all +inf (no track ever
    # bridges this interval) -> must get the inert beta=0.0 placeholder, not
    # a divide-by-zero or NaN.
    R = np.array([[1.0, np.inf], [2.0, np.inf], [3.0, np.inf]])
    beta = fit_interval_beta(R, target_coverage=0.5)
    expected_beta0 = 1.0 / (1e-8 + np.quantile([1.0, 2.0, 3.0], 0.5) - 1.0)
    assert np.isclose(beta[0], expected_beta0)
    assert beta[1] == 0.0


def test_pooled_score_nan_guard_ignores_structurally_excluded_interval():
    # Column 1 is structurally excluded (R=inf, beta=0) -- naive R*beta would
    # produce 0*inf = NaN there; pooled_score must not let that contaminate
    # the max.
    R = np.array([[1.0, np.inf], [2.0, np.inf]])
    beta = np.array([0.5, 0.0])
    scores = pooled_score(R, beta)
    assert np.all(np.isfinite(scores))
    np.testing.assert_allclose(scores, [0.5, 1.0])


def test_offset_shape_sign_and_magnitude():
    shape = CalibratedShape(
        timestep_index=0, A=np.eye(2), b=np.array([1.0, 2.0]), interior_point=np.zeros(2),
    )
    out = offset_shape(shape, alpha=2.0, beta_k=0.5, target_score=1.0)
    # margin = target_score / (alpha * beta_k) = 1.0 / (2.0 * 0.5) = 1.0
    np.testing.assert_allclose(out.b, [2.0, 3.0])
    np.testing.assert_allclose(out.A, shape.A)
    np.testing.assert_allclose(out.interior_point, shape.interior_point)
    assert out.timestep_index == shape.timestep_index
    # original untouched -- offset_shape must not mutate its input
    np.testing.assert_allclose(shape.b, [1.0, 2.0])


def test_per_timestep_calibration_real_fit_sanity():
    """Regression/integration check on a real fitted calibrator (reusing
    test_conformal_pipeline.py's own scenario): beta has one entry per
    calibrated timestep (not silently degenerate), and the
    resulting empirical coverage on a held-out batch is finite and in a
    loose sane range -- catches indexing/axis bugs a purely synthetic test
    could miss, same spirit as test_conformal_pipeline.py's own sanity bound.
    """
    mode_names = [m.name for m in _SCENARIO.modes]
    n_timesteps = _SCENARIO.n_future_coarse - 1  # forward-only: the last anchor is not calibrated

    train_batches = generate_calibration_batches(_SCENARIO, _CAL_CFG.n_train_per_mode, seed=_CAL_CFG.seed + 1000)
    Y_train, _ = stack_modes(train_batches)
    predictor = MeanTrajectoryPredictor().fit(Y_train)

    from conformal_gcs.trajectory_generator import split_calibration_sets

    cal_batches = generate_calibration_batches(_SCENARIO, _CAL_CFG.n_trajectories_per_mode, seed=_CAL_CFG.seed)
    dcal1, dcal2 = split_calibration_sets(cal_batches, _CAL_CFG.cal_split_fraction, seed=_CAL_CFG.seed + 1)
    Z_cal_1 = np.concatenate([predictor.residuals(dcal1[m].coarse) for m in mode_names], axis=0)
    Z_cal_2 = np.concatenate([predictor.residuals(dcal2[m].coarse) for m in mode_names], axis=0)

    calibrator = TimeSeriesCalibrator(_SCENARIO.n_future_coarse, _CAL_CFG)
    calibrator.fit(Z_cal_1)

    beta = fit_interval_beta(raw_timestep_scores(calibrator, n_timesteps, Z_cal_1), _CAL_CFG.coverage_level)
    assert beta.shape == (n_timesteps,)
    assert np.all(np.isfinite(beta)) and np.all(beta > 0)

    from conformal_region_designer.utils import conformalized_quantile

    cal2_scores = pooled_score(raw_timestep_scores(calibrator, n_timesteps, Z_cal_2), beta)
    n_cal = cal2_scores.shape[0]
    conf_delta = conformalized_quantile(n_cal, _CAL_CFG.coverage_level)
    target_score = float(np.quantile(cal2_scores, conf_delta))

    check_batches = generate_calibration_batches(_SCENARIO, 200, seed=_CAL_CFG.seed + 2000)
    Y_check, _ = stack_modes(check_batches)
    Z_check = predictor.residuals(Y_check)
    check_scores = pooled_score(raw_timestep_scores(calibrator, n_timesteps, Z_check), beta)
    coverage = float(np.mean(check_scores <= target_score))

    print(f"\nper-timestep empirical coverage: {coverage:.3f} (target 1-delta = {_CAL_CFG.coverage_level:.3f})")
    assert np.isfinite(coverage)
    assert 0.05 < coverage <= 1.0
