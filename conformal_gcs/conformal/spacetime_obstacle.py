"""Spacetime obstacle assembly (Sec. 5.4.3, 5.5.1).

Per mode and interval, a polytope in (x, y, t) as rows `[ax, ay, at, c]`:
  * forward-only (default): the forward tube (5.18) from the left anchor, `assemble_union_forward_only`;
  * two-sided (Remark 5.4.4, (5.21)): forward and backward rows, one slab per (left, right) cluster pair,
    `assemble_union_mismatched_modes`.
Every slab is dilated by the footprint circumradius (5.24); the union over modes and intervals (5.25) is the slab list.
The backward offset uses the support function of the right shape along the left shape's normals, since the two
shapes need not share face normals.

`bounding_cone_slab` collapses the two rows per direction into one time-affine row that contains the slab.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from .. import geometry
from ..config import ScenarioConfig
from ..trajectory_predictor import MeanTrajectoryPredictor
from .calibration import CalibratedShape


@dataclass
class SpacetimeSlab:
    """One O~_m^(k): a convex polytope in (x, y, t)."""

    mode: str
    interval_index: int
    t_start: float
    t_end: float
    constraints: np.ndarray  # (m, 4): rows [ax, ay, at, c], meaning ax*x + ay*y + at*t <= c
    center_start: np.ndarray  # Yhat(tau_k), shape (2,)
    center_end: np.ndarray  # Yhat(tau_k+1), shape (2,)


def fixed_box_slab(mode: str, lower: np.ndarray, upper: np.ndarray, t_horizon: float) -> SpacetimeSlab:
    """Certain axis-aligned box over `[0, t_horizon]` (doors, keys, walls)."""
    center = 0.5 * (lower + upper)
    constraints = np.array([
        [1.0, 0.0, 0.0, upper[0]],
        [-1.0, 0.0, 0.0, -lower[0]],
        [0.0, 1.0, 0.0, upper[1]],
        [0.0, -1.0, 0.0, -lower[1]],
        [0.0, 0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0, t_horizon],
    ])
    return SpacetimeSlab(mode, -1, 0.0, t_horizon, constraints, center, center)


def _support_offsets(A_dirs: np.ndarray, right_shape: CalibratedShape, center_right: np.ndarray) -> np.ndarray:
    """max over x in `right_shape` of `A_dirs[j] . (x - center_right)` for every row j. The shape is in residual
    coordinates, so its vertices already are `x - center_right`."""
    verts = geometry.polytope_vertices(right_shape.A, right_shape.b, right_shape.interior_point)
    return (verts @ A_dirs.T).max(axis=0)


def _hexagon_footprint_vertices(radius: float, n_sides: int = 6) -> np.ndarray:
    """Vertices of a regular `n_sides`-gon with circumradius `radius`, centred at the origin."""
    angles = np.linspace(0.0, 2.0 * np.pi, n_sides, endpoint=False)
    return radius * np.stack([np.cos(angles), np.sin(angles)], axis=1)


def _polygon_dilate(constraints_xyt: np.ndarray, footprint_vertices: np.ndarray) -> np.ndarray:
    """Minkowski sum of the spatial part of every row with the convex polygon `footprint_vertices`: the offset of
    row `[ax, ay, at, c]` grows by the polygon's support function at `[ax, ay]`. Time rows are unchanged."""
    out = constraints_xyt.copy()
    spatial = out[:, :2]
    support = (footprint_vertices @ spatial.T).max(axis=0)  # (n_rows,)
    out[:, 3] = out[:, 3] + support
    return out


def build_slab(
    mode: str,
    interval_index: int,
    left_shape: CalibratedShape,
    right_shape: CalibratedShape,
    center_left: np.ndarray,
    center_right: np.ndarray,
    t_start: float,
    t_end: float,
    L_fwd: np.ndarray,
    L_back: np.ndarray,
    rho: float,
) -> SpacetimeSlab:
    A = left_shape.A  # (r, 2), fixed over the interval
    b_fwd0 = left_shape.b  # b_tilde_{m,tau_k}, already calibrated
    b_back0 = _support_offsets(A, right_shape, center_right)  # generalized b_tilde_{m,tau_k+1}

    rows = []
    for j in range(A.shape[0]):
        ax, ay = A[j]
        c_fwd = b_fwd0[j] + A[j] @ center_left - L_fwd[j] * t_start
        rows.append([ax, ay, -L_fwd[j], c_fwd])
        c_back = b_back0[j] + A[j] @ center_right + L_back[j] * t_end
        rows.append([ax, ay, L_back[j], c_back])
    rows.append([0.0, 0.0, -1.0, -t_start])  # t >= t_start
    rows.append([0.0, 0.0, 1.0, t_end])  # t <= t_end
    constraints = np.array(rows)
    # dilation by the circumradius rho (5.24)
    if rho > 0:
        constraints = geometry.minkowski_dilate(constraints, rho)
    return SpacetimeSlab(mode, interval_index, t_start, t_end, constraints, center_left, center_right)


def build_slab_forward_only(
    mode: str,
    interval_index: int,
    left_shape: CalibratedShape,
    center_left: np.ndarray,
    center_right: np.ndarray,
    t_start: float,
    t_end: float,
    L_fwd: np.ndarray,
    rho: float,
) -> SpacetimeSlab:
    """Forward-only slab (5.18): one forward row per direction from the left anchor, growing with `L_fwd`.
    `center_right` is kept for bookkeeping only."""
    A = left_shape.A
    b_fwd0 = left_shape.b
    rows = []
    for j in range(A.shape[0]):
        ax, ay = A[j]
        c_fwd = b_fwd0[j] + A[j] @ center_left - L_fwd[j] * t_start
        rows.append([ax, ay, -L_fwd[j], c_fwd])
    rows.append([0.0, 0.0, -1.0, -t_start])  # t >= t_start
    rows.append([0.0, 0.0, 1.0, t_end])  # t <= t_end
    constraints = np.array(rows)
    if rho > 0:
        constraints = geometry.minkowski_dilate(constraints, rho)
    return SpacetimeSlab(mode, interval_index, t_start, t_end, constraints, center_left, center_right)


def point_anchor_shape(directions: np.ndarray) -> CalibratedShape:
    """Zero-size anchor shape `{z : directions z <= 0}` (the point z = 0 in the residual frame) for intervals that
    start at an observed position ((5.19); closed loop: `[tau_s, tau_{s+1}]`)."""
    A = np.asarray(directions, dtype=float)
    return CalibratedShape(timestep_index=-1, A=A, b=np.zeros(A.shape[0]), interior_point=np.zeros(2))


def assemble_union_forward_only(
    scenario: ScenarioConfig,
    predictor: MeanTrajectoryPredictor,
    timestep_shapes: Dict[int, Dict[str, CalibratedShape]],
    regularity_by_name: Dict[str, List[Tuple[np.ndarray, np.ndarray]]],
    bridging_regularity_by_name: Optional[Dict[str, Tuple[np.ndarray, np.ndarray]]] = None,
) -> List[SpacetimeSlab]:
    """Forward-only tubes: interval `j` comes from the calibrated shapes at timestep `j` (`timestep_shapes[j]`),
    propagated with `L_fwd`; `L_back` is not read. Every shape gets its own slab."""
    tau_grid = scenario.tau_grid
    mean_future = predictor.mean_future
    rho = scenario.obstacle_circumradius
    slabs: List[SpacetimeSlab] = []

    # [0, tau_1]: forward-only slab from the observed start position (5.19), dilated by rho (heading-independent,
    # since the heading noise is unbounded). Directions taken from the first calibrated shape.
    if bridging_regularity_by_name is not None:
        for name, shape0 in timestep_shapes.get(0, {}).items():
            bridging = bridging_regularity_by_name.get(name)
            if bridging is None:
                continue
            L_fwd, _L_back = bridging
            if L_fwd.shape[0] != shape0.A.shape[0]:
                continue
            slabs.append(build_slab_forward_only(
                name, -1, point_anchor_shape(shape0.A), np.asarray(scenario.obstacle_initial_position, dtype=float),
                mean_future[0], 0.0, tau_grid[0], L_fwd, rho,
            ))

    for j in range(len(tau_grid) - 1):
        for name, left in timestep_shapes.get(j, {}).items():
            per_interval = regularity_by_name.get(name)
            if per_interval is None or j >= len(per_interval):
                continue
            L_fwd, _L_back = per_interval[j]
            if L_fwd.shape[0] != left.A.shape[0]:
                continue
            slabs.append(build_slab_forward_only(
                name, j, left, mean_future[j], mean_future[j + 1], tau_grid[j], tau_grid[j + 1], L_fwd, rho,
            ))
    return slabs


def assemble_union_mismatched_modes(
    scenario: ScenarioConfig,
    predictor: MeanTrajectoryPredictor,
    timestep_shapes: Dict[int, Dict[str, CalibratedShape]],
    regularity_by_name: Dict[str, List[Tuple[np.ndarray, np.ndarray]]],
    bridging_regularity_by_name: Optional[Dict[str, Tuple[np.ndarray, np.ndarray]]] = None,
) -> List[SpacetimeSlab]:
    """Two-sided propagation (Remark 5.4.4): `build_slab` for every (left cluster, right cluster) pair of an
    interval, unioned. Valid since, on the coverage event, some cluster explains the truth at each endpoint. More
    slabs per interval, each tighter than the forward-only one."""
    tau_grid = scenario.tau_grid
    mean_future = predictor.mean_future
    rho = scenario.obstacle_circumradius
    slabs: List[SpacetimeSlab] = []

    if bridging_regularity_by_name is not None:
        for name, shape0 in timestep_shapes.get(0, {}).items():
            bridging = bridging_regularity_by_name.get(name)
            if bridging is None:
                continue
            L_fwd, L_back = bridging
            if L_fwd.shape[0] != shape0.A.shape[0]:
                continue
            slabs.append(build_bridging_slab(
                name, shape0, scenario.obstacle_initial_position, mean_future[0], tau_grid[0], L_fwd, L_back, rho,
            ))

    for j in range(len(tau_grid) - 1):
        left_shapes = timestep_shapes.get(j, {})
        right_shapes = timestep_shapes.get(j + 1, {})
        for left_name, left in left_shapes.items():
            per_interval = regularity_by_name.get(left_name)
            if per_interval is None or j >= len(per_interval):
                continue
            L_fwd, L_back = per_interval[j]
            if L_fwd.shape[0] != left.A.shape[0]:
                continue
            for right_name, right in right_shapes.items():
                slabs.append(build_slab(
                    f"{left_name}__{right_name}", j, left, right, mean_future[j], mean_future[j + 1],
                    tau_grid[j], tau_grid[j + 1], L_fwd, L_back, rho,
                ))
    return slabs


def build_bridging_slab(
    mode: str,
    shape0: CalibratedShape,
    initial_position: np.ndarray,
    center_right: np.ndarray,
    t_end: float,
    L_fwd: np.ndarray,
    L_back: np.ndarray,
    rho: float,
) -> SpacetimeSlab:
    """Two-sided `[0, tau_1]` slab: the observed start position as left anchor (`point_anchor_shape`) and `shape0`
    as right shape, dilated by rho (5.24)."""
    return build_slab(
        mode, -1, point_anchor_shape(shape0.A), shape0, np.asarray(initial_position, dtype=float),
        np.asarray(center_right, dtype=float), 0.0, t_end, L_fwd, L_back, rho,
    )


def _direction_groups(constraints: np.ndarray) -> Tuple[np.ndarray, List[Tuple[np.ndarray, List[np.ndarray]]]]:
    """Splits `constraints` into time rows and spatial rows grouped by direction."""
    is_time_row = np.all(np.isclose(constraints[:, :2], 0.0), axis=1)
    time_rows = constraints[is_time_row]
    spatial_rows = constraints[~is_time_row]

    groups: List[Tuple[np.ndarray, List[np.ndarray]]] = []
    for row in spatial_rows:
        direction = row[:2]
        match = next((g for g in groups if np.allclose(g[0], direction)), None)
        if match is None:
            groups.append((direction, [row]))
        else:
            match[1].append(row)
    return time_rows, groups


def _bound_at(row: np.ndarray, t: float) -> float:
    return row[3] - row[2] * t


def _envelope(group: List[np.ndarray], t0: float, t1: float):
    """For a group of affine rows of one direction, the bound `f(t) = min(row(t))` (concave). Returns
    `(f0, f1, slope, worst_t, worst_f)`: values at the endpoints, chord slope, and the maximum of `f` minus the chord,
    found exactly among the endpoints and pairwise crossings."""
    def f_at(t: float) -> float:
        return min(_bound_at(row, t) for row in group)

    f0, f1 = f_at(t0), f_at(t1)
    slope = 0.0 if t1 == t0 else (f1 - f0) / (t1 - t0)

    candidates = {t0, t1}
    for i in range(len(group)):
        for k in range(i + 1, len(group)):
            d_at = group[i][2] - group[k][2]  # at_i - at_k
            if abs(d_at) > 1e-12:
                t_star = (group[i][3] - group[k][3]) / d_at  # (c_i - c_k) / (at_i - at_k)
                if t0 - 1e-9 <= t_star <= t1 + 1e-9:
                    candidates.add(min(max(t_star, t0), t1))

    worst_t = max(candidates, key=f_at)
    return f0, f1, slope, worst_t, f_at(worst_t)


def bounding_cone_slab(slab: SpacetimeSlab) -> SpacetimeSlab:
    """One time-affine row per direction instead of the forward/backward pair: the chord of `f` (see `_envelope`)
    shifted up by its largest gap to `f`, so it contains the slab over the interval."""
    time_rows, groups = _direction_groups(slab.constraints)
    t0, t1 = slab.t_start, slab.t_end

    new_rows = []
    for direction, group in groups:
        f0, _f1, slope, worst_t, worst_f = _envelope(group, t0, t1)
        chord_val = f0 + slope * (worst_t - t0)
        max_gap = max(0.0, worst_f - chord_val)
        # h(t) = chord(t) + max_gap = (f0 - slope*t0 + max_gap) + slope*t
        #      = c_new - at_new*t  =>  at_new = -slope, c_new = f0 - slope*t0 + max_gap
        c_new = f0 - slope * t0 + max_gap
        new_rows.append([direction[0], direction[1], -slope, c_new])

    constraints = np.array(new_rows + time_rows.tolist())
    return SpacetimeSlab(
        slab.mode, slab.interval_index, slab.t_start, slab.t_end, constraints, slab.center_start, slab.center_end,
    )


def assemble_bounding_slabs(slabs: List[SpacetimeSlab]) -> List[SpacetimeSlab]:
    """`bounding_cone_slab` over a list of slabs."""
    return [bounding_cone_slab(s) for s in slabs]


def assemble_full_tube(slabs: List[SpacetimeSlab]) -> List[SpacetimeSlab]:
    """Identity: the unsimplified tube (see `PLANNING_REGION_STRATEGIES`)."""
    return list(slabs)


PLANNING_REGION_STRATEGIES: Dict[str, Callable[[List[SpacetimeSlab]], List[SpacetimeSlab]]] = {
    "full": assemble_full_tube,
    "cone": assemble_bounding_slabs,
}
"""Named registry of planning-region strategies -- what `AugmentedGCSPlanner`
actually solves against, built from the real per-(mode, interval) tube:

  "full": the real, uncollapsed tube (most accurate, most hyperplanes).
  "cone": bounding_cone_slab -- 1 sloped row/direction (current default).

Used by `examples/toy_example/run_moving_obstacle.py` to pick a strategy by
name, so adding a new one here makes it available to every entry file without
touching them.
"""


def slab_time_varying_halfspace(slab: SpacetimeSlab):
    """`(A, b0, rate)` with `A x <= b0 + rate (t - t_start)` on the slab's interval."""
    A = slab.constraints[:, :2]
    at = slab.constraints[:, 2]
    c = slab.constraints[:, 3]
    b0 = c - at * slab.t_start
    rate = -at
    return A, b0, rate


def find_blocking_slabs(point_xyt: np.ndarray, slabs: List[SpacetimeSlab], tol: float = 1e-9) -> List[SpacetimeSlab]:
    """Slabs that contain `point_xyt` (debugging "start/goal not in any free cell")."""
    hits = []
    for slab in slabs:
        if np.all(slab.constraints[:, :3] @ point_xyt <= slab.constraints[:, 3] + tol):
            hits.append(slab)
    return hits
