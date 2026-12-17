"""Rate bounds `L_fwd`, `L_back` (5.16).

`fixed_regularity` / `fixed_bridging_regularity` set a known a-priori bound for every face, interval and mode (used by
all pipelines). `estimate_regularity` / `estimate_bridging_regularity` estimate them from the fine-grid calibration
trajectories; they are not used and assume world-frame inputs.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

from ..config import ScenarioConfig
from ..trajectory_generator import TrajectoryBatch
from ..trajectory_predictor import MeanTrajectoryPredictor
from .calibration import CalibratedShape


def _all_names(aligned_shapes: Dict[int, Dict[str, CalibratedShape]]) -> List[str]:
    """All names in `aligned_shapes` at any timestep, sorted."""
    names = set()
    for shapes_by_name in aligned_shapes.values():
        names |= set(shapes_by_name)
    return sorted(names)


def _window_regularity(
    fine_traj_mode: np.ndarray,  # (N, n_future_fine + 1, 2)
    fine_times: np.ndarray,  # (n_future_fine + 1,)
    lo: int,
    hi: int,
    t0: float,
    t1: float,
    y0: np.ndarray,  # (2,)
    y1: np.ndarray,  # (2,)
    A_dirs: np.ndarray,  # (r, 2) face normals of the interval
) -> Tuple[np.ndarray, np.ndarray]:
    """Empirical rates over the fine-grid window `[lo, hi]` with the given endpoints."""
    times = fine_times[lo : hi + 1]  # (M,)
    Y = fine_traj_mode[:, lo : hi + 1, :]  # (N, M, 2)
    frac = (times - t0) / (t1 - t0)
    Yhat_interp = y0[None, :] + frac[:, None] * (y1 - y0)[None, :]  # (M, 2)
    Z = Y - Yhat_interp[None, :, :]  # (N, M, 2)
    proj = np.einsum("nmc,rc->nmr", Z, A_dirs)  # (N, M, r)

    M = times.shape[0]
    iu = np.triu_indices(M, k=1)  # pairs (a, b), a < b  =>  t=a, s=b
    dt_pairs = times[iu[1]] - times[iu[0]]  # (P,)
    val_a = proj[:, iu[0], :]  # (N, P, r)
    val_b = proj[:, iu[1], :]  # (N, P, r)
    fwd_rate = (val_b - val_a) / dt_pairs[None, :, None]
    back_rate = (val_a - val_b) / dt_pairs[None, :, None]
    L_fwd = np.maximum(fwd_rate.max(axis=(0, 1)), 0.0)
    L_back = np.maximum(back_rate.max(axis=(0, 1)), 0.0)
    return L_fwd, L_back


def _interval_regularity(
    fine_traj_mode: np.ndarray,
    fine_times: np.ndarray,
    mean_future: np.ndarray,  # (T, 2)
    tau_grid: np.ndarray,  # (T,)
    interval_index: int,
    fine_substeps: int,
    A_dirs: np.ndarray,  # (r, 2) face normals of the left shape
) -> Tuple[np.ndarray, np.ndarray]:
    j = interval_index
    lo, hi = j * fine_substeps, (j + 1) * fine_substeps
    return _window_regularity(
        fine_traj_mode, fine_times, lo, hi, tau_grid[j], tau_grid[j + 1],
        mean_future[j], mean_future[j + 1], A_dirs,
    )


def estimate_bridging_regularity(
    scenario: ScenarioConfig,
    fine_batches_dcal1: Dict[str, TrajectoryBatch],
    predictor: MeanTrajectoryPredictor,
    aligned_shapes: Dict[int, Dict[str, CalibratedShape]],
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Empirical `(L_fwd, L_back)` on `[0, tau_1]` from the known start position, with the face normals of the first
    shape. Returns `{mode_name: (L_fwd, L_back)}`."""
    fine_times = scenario.dt_fine * np.arange(scenario.n_future_fine + 1)
    tau_1 = float(scenario.tau_grid[0])
    y0 = np.asarray(scenario.obstacle_initial_position, dtype=float)
    out: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for mode in scenario.modes:
        shape0 = aligned_shapes[0].get(mode.name)
        if shape0 is None:
            out[mode.name] = (np.zeros(0), np.zeros(0))
            continue
        batch = fine_batches_dcal1[mode.name]
        L_fwd, L_back = _window_regularity(
            batch.fine, fine_times, 0, scenario.fine_substeps, 0.0, tau_1,
            y0, predictor.mean_future[0], shape0.A,
        )
        out[mode.name] = (L_fwd, L_back)
    return out


def estimate_regularity(
    scenario: ScenarioConfig,
    fine_batches_dcal1: Dict[str, TrajectoryBatch],
    predictor: MeanTrajectoryPredictor,
    aligned_shapes: Dict[int, Dict[str, CalibratedShape]],
) -> Dict[str, List[Tuple[np.ndarray, np.ndarray]]]:
    """Returns `{mode_name: [(L_fwd_0, L_back_0), (L_fwd_1, L_back_1), ...]}`,
    one `(L_fwd, L_back)` pair per coarse interval `j = 0 .. T-2`, each of
    shape `(r_j,)` matching interval `j`'s left-endpoint shape's row count.
    """
    fine_times = scenario.dt_fine * np.arange(scenario.n_future_fine + 1)
    tau_grid = scenario.tau_grid
    n_intervals = scenario.n_future_coarse - 1
    out: Dict[str, List[Tuple[np.ndarray, np.ndarray]]] = {}
    for mode in scenario.modes:
        batch = fine_batches_dcal1[mode.name]
        per_interval = []
        for j in range(n_intervals):
            left_shape = aligned_shapes[j].get(mode.name)
            if left_shape is None:
                per_interval.append((np.zeros(0), np.zeros(0)))
                continue
            L_fwd, L_back = _interval_regularity(
                batch.fine, fine_times, predictor.mean_future, tau_grid, j,
                scenario.fine_substeps, left_shape.A,
            )
            per_interval.append((L_fwd, L_back))
        out[mode.name] = per_interval
    return out


def fixed_regularity(
    scenario: ScenarioConfig,
    aligned_shapes: Dict[int, Dict[str, CalibratedShape]],
    L_fwd: float,
    L_back: float,
) -> Dict[str, List[Tuple[np.ndarray, np.ndarray]]]:
    """A fixed a-priori rate bound (5.16) for every face, interval and name in `aligned_shapes`, in the format of
    `estimate_regularity` (an `(L_fwd, L_back)` pair per interval, broadcast to the facet count)."""
    n_intervals = scenario.n_future_coarse - 1
    names = _all_names(aligned_shapes)
    out: Dict[str, List[Tuple[np.ndarray, np.ndarray]]] = {}
    for name in names:
        per_interval = []
        for j in range(n_intervals):
            left_shape = aligned_shapes[j].get(name)
            if left_shape is None:
                per_interval.append((np.zeros(0), np.zeros(0)))
                continue
            r = left_shape.A.shape[0]
            per_interval.append((np.full(r, L_fwd), np.full(r, L_back)))
        out[name] = per_interval
    return out


def fixed_bridging_regularity(
    scenario: ScenarioConfig,
    aligned_shapes: Dict[int, Dict[str, CalibratedShape]],
    L_fwd: float,
    L_back: float,
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """`fixed_regularity` for the `[0, tau_1]` window."""
    out: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for name in _all_names(aligned_shapes):
        shape0 = aligned_shapes[0].get(name)
        if shape0 is None:
            out[name] = (np.zeros(0), np.zeros(0))
            continue
        r = shape0.A.shape[0]
        out[name] = (np.full(r, L_fwd), np.full(r, L_back))
    return out
