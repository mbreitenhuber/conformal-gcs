"""Wrapper around `conformal_region_designer.ConformalRegionTimeSeries`.

Only `.fit()` (per-timestep density estimation, clustering and shape fitting) is used by the pipelines; the scores
and normalizations are computed in `interval_calibration.py`. `.conformalize()` / `.calculate_scores()` remain for
the library sanity test. `fit()` patches an axis mix-up of the library's time normalization beta_tau.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
from conformal_region_designer import ConformalRegionTimeSeries

from .. import geometry
from ..config import CalibrationConfig


def fit_region_robust(cregion, Z: np.ndarray, verbose: bool = False, max_tries: int = 4) -> None:
    """`cregion.fit(Z)`, retried with a finer grid and a larger bandwidth if a fringe cluster has too few points for
    a convex hull (Qhull QH6214). Fits that succeed at once are unchanged."""
    grid0 = getattr(getattr(cregion, "de", None), "grid_size", None)
    bw0 = getattr(getattr(cregion, "cl", None), "bandwidth", None)
    for attempt in range(max_tries):
        try:
            cregion.fit(Z, verbose=verbose)
            return
        except Exception as exc:  # noqa: BLE001 (only Qhull failures are retried)
            if type(exc).__name__ != "QhullError" or attempt == max_tries - 1:
                raise
            if grid0 is not None:
                cregion.de.grid_size = int(grid0 * (attempt + 2))
            if bw0 is not None:
                cregion.cl.bandwidth = bw0 * (1.0 + 0.5 * (attempt + 1))
            if verbose:
                print(f"  degenerate cluster (attempt {attempt + 1}): grid {grid0}->{cregion.de.grid_size}, "
                      f"bandwidth {bw0}->{cregion.cl.bandwidth}")


class FixedConformalRegionTimeSeries(ConformalRegionTimeSeries):
    """`ConformalRegionTimeSeries` with the time normalization beta_tau (5.11) reduced over samples (`axis=0`) instead
    of over timesteps (`axis=1`), as `conformalize()` indexes it per timestep. Reported upstream."""

    def fit(self, Z_cal_one: np.ndarray, verbose: bool = False) -> None:
        for i, cregion in enumerate(self.cregions):
            if verbose:
                print(f"Fitting timestep {i}")
            fit_region_robust(cregion, Z_cal_one[:, i].reshape(Z_cal_one.shape[0], -1), verbose=verbose)
        scores = np.zeros((Z_cal_one.shape[0], self.timesteps))
        for i, cregion in enumerate(self.cregions):
            scores[:, i] = cregion.calculate_scores(Z_cal_one[:, i].reshape(Z_cal_one.shape[0], -1))
        self.time_normalizing_constant = 1 / (
            1e-8 + np.quantile(scores, self.delta, axis=0) - np.min(scores, axis=0)
        )  # axis=0, was axis=1 in the published library



@dataclass
class CalibratedShape:
    """One calibrated convex shape at one coarse timestep, as `A x <= b` (the library stores `A x + hyp_b <= 0`)."""

    timestep_index: int
    A: np.ndarray  # (r, 2)
    b: np.ndarray  # (r,)
    interior_point: np.ndarray  # (2,) cluster mean; interior-point guess


def simplify_shape(shape: CalibratedShape, n_facets: int = 8) -> CalibratedShape:
    """Outer approximation of `shape` with `n_facets` evenly spaced normals; offsets are the support function of
    `shape`, so the result contains it (Sec. 7.2.1). Shapes with `<= n_facets` facets are returned unchanged. Call
    before the rate bounds, which are indexed by the facets."""
    if shape.A.shape[0] <= n_facets:
        return shape
    verts = geometry.polytope_vertices(shape.A, shape.b, shape.interior_point)
    angles = np.linspace(0.0, 2.0 * np.pi, n_facets, endpoint=False)
    A_new = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    b_new = (verts @ A_new.T).max(axis=0)
    return CalibratedShape(
        timestep_index=shape.timestep_index, A=A_new, b=b_new, interior_point=shape.interior_point.copy(),
    )




class TimeSeriesCalibrator:
    """Runs `ConformalRegionTimeSeries` with the patched `fit()`."""

    def __init__(self, n_timesteps: int, cfg: CalibrationConfig) -> None:
        self.region = FixedConformalRegionTimeSeries(
            timesteps=n_timesteps,
            de=cfg.density_estimator,
            cl=cfg.clustering,
            st=cfg.shape_template,
            delta=cfg.coverage_level,  # library delta = target coverage 1 - delta
        )
        self.n_timesteps = n_timesteps

    def fit(self, Z_cal_1: np.ndarray, verbose: bool = False) -> None:
        """`Z_cal_1` has shape (N, T, 2): residuals Y - h(X), pooled across all modes."""
        self.region.fit(Z_cal_1, verbose=verbose)

    def conformalize(self, Z_cal_2: np.ndarray, debug: bool = False) -> None:
        """The library's own conformalization (library sanity test only)."""
        self.region.conformalize(Z_cal_2, debug=debug)

    @property
    def coverage_level(self) -> float:
        """Target coverage of this calibrator (library `delta` = 1 - delta)."""
        return float(self.region.delta)

    def calculate_scores(self, Z_test: np.ndarray) -> np.ndarray:
        """The library's own score, <= 0 inside the region after `.conformalize()` (library sanity test only)."""
        return self.region.calculate_scores(Z_test)

    def shapes_at(self, timestep_index: int) -> List[CalibratedShape]:
        """Shapes at coarse timestep `timestep_index`, one per cluster, no mode identity across timesteps. Called after
        `.fit()`, so `.b` is the raw offset."""
        cregion = self.region.cregions[timestep_index]
        shapes = []
        for shape in cregion.shapes:
            shapes.append(
                CalibratedShape(
                    timestep_index=timestep_index,
                    A=np.array(shape.hyp_a, dtype=float),
                    b=-np.array(shape.hyp_b, dtype=float),
                    interior_point=np.array(shape.interior_point, dtype=float),
                )
            )
        return shapes
