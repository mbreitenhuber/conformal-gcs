"""Per-timestep joint calibration (Sec. 5.4.2, (5.7)-(5.13)).

The score of a trajectory at anchor tau is the minimum over that anchor's clusters (5.9), normalized per anchor by
beta (5.11) and pooled by a max over anchors (and objects) (5.12). One quantile C (5.13) of the pooled scores sets the
offsets (5.6) of every cluster. Only `.fit()` and `conformalized_quantile` of `conformal_region_designer` are used.
All functions are pure: the fitted calibrator is never mutated, so several target scores can be evaluated.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Dict, Tuple

import numpy as np

from .calibration import CalibratedShape, TimeSeriesCalibrator


# {interval j: (left_shapes_by_name, right_shapes_by_name)} over raw timesteps [j, j+1]; the left and right roles of
# one timestep are independent objects with different offsets.
IntervalShapes = Dict[int, Tuple[Dict[str, CalibratedShape], Dict[str, CalibratedShape]]]


def raw_timestep_scores(calibrator: TimeSeriesCalibrator, n_timesteps: int, Z: np.ndarray) -> np.ndarray:
    """`(N, n_timesteps)` per-timestep minimum over the clusters of that timestep (5.9), without mode identity across
    timesteps."""
    out = np.full((Z.shape[0], n_timesteps), np.inf)
    for t in range(n_timesteps):
        shapes = calibrator.shapes_at(t)
        if not shapes:
            continue
        per_shape = np.full((Z.shape[0], len(shapes)), np.inf)
        for i, shape in enumerate(shapes):
            alpha = float(calibrator.region.cregions[t].normalizing_constant[i])
            per_shape[:, i] = alpha * np.max(Z[:, t, :] @ shape.A.T - shape.b[None, :], axis=1)
        out[:, t] = per_shape.min(axis=1)
    return out


def finalize_timestep_shapes(
    calibrator: TimeSeriesCalibrator, target_score, beta: np.ndarray, n_timesteps: int,
) -> Dict[int, Dict[str, CalibratedShape]]:
    """Offsets (5.6) for every (timestep, cluster), named "t<k>_c<i>". `target_score` is the pooled quantile C, or one
    threshold per timestep (with `beta = 1`: Bonferroni over timesteps). A negative threshold shrinks the shapes."""
    per_timestep = np.ndim(target_score) > 0
    out: Dict[int, Dict[str, CalibratedShape]] = {}
    for t in range(n_timesteps):
        shapes = calibrator.shapes_at(t)
        C_t = float(target_score[t]) if per_timestep else float(target_score)
        out[t] = {}
        for i, shape in enumerate(shapes):
            alpha = float(calibrator.region.cregions[t].normalizing_constant[i])
            out[t][f"t{t}_c{i}"] = offset_shape(shape, alpha, float(beta[t]), C_t)
    return out


def fit_interval_beta(R_dcal1: np.ndarray, target_coverage: float) -> np.ndarray:
    """Normalization beta per column (5.11), fit on Dcal,1 at `target_coverage = 1 - delta` over the finite scenes.
    A column without finite scenes gets beta = 0 (handled by `pooled_score`)."""
    n_intervals = R_dcal1.shape[1]
    beta = np.zeros(n_intervals)
    for j in range(n_intervals):
        col = R_dcal1[:, j]
        finite = col[np.isfinite(col)]
        if finite.size == 0:
            continue
        beta[j] = 1.0 / (1e-8 + np.quantile(finite, target_coverage) - np.min(finite))
    return beta


def pooled_score(R: np.ndarray, beta: np.ndarray) -> np.ndarray:
    """`max_k beta_k R_k(Z)`, shape `(N,)` (5.12) for one object; infinite entries never contribute (0 * inf)."""
    if R.shape[0] == 0:
        return np.zeros(0)
    finite = np.isfinite(R)
    # multiply only finite entries (inf * 0 is NaN)
    safe_R = np.where(finite, R, 0.0)
    weighted = np.where(finite, safe_R * beta[None, :], -np.inf)
    return weighted.max(axis=1)


def offset_shape(raw_shape: CalibratedShape, alpha: float, beta_k: float, target_score: float) -> CalibratedShape:
    """Offsets (5.6): `b_tilde = b + C / (alpha beta)`, returned as a new shape."""
    margin = target_score / (alpha * beta_k)
    return replace(raw_shape, b=raw_shape.b + margin)


