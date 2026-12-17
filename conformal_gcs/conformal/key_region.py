"""Inner key certificates by erosion (Sec. 5.5.2), the counterpart of the obstacle dilation (5.24).

For a confidence region C of the key centroid and a square footprint F = [-rho, rho]^2, the robot certainly reaches
the key at x iff C fits in x + F:

    D = {x | C subseteq x (+) F} = intersection over vertices v of C of (v + F),

an axis-aligned box with `lower = max_v v - rho`, `upper = min_v v + rho` (empty if rho is below the L_inf radius of
C), see the eroded tube (5.28). Across modes the boxes are intersected (5.29). No extra delta is spent.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

from .. import geometry
from ..config import ScenarioConfig

from .calibration import CalibratedShape

from .spacetime_obstacle import SpacetimeSlab

# Key certificates use the half-width rho_key - KEY_MARGIN: the planned path grazes the key region and ends up
# slightly outside it within solver tolerance (0.0006 - 0.002); the margin keeps every planned pickup inside.
KEY_MARGIN = 0.02


def _absolute_vertices(shape: CalibratedShape, center: np.ndarray) -> np.ndarray:
    """World-frame vertices of `shape` (residual space) placed at `center`."""
    verts = geometry.polytope_vertices(shape.A, shape.b, shape.interior_point)
    return verts + center


def eroded_box(vertices_xy: np.ndarray, rho: float) -> Tuple[np.ndarray, np.ndarray]:
    """`(lower, upper)` of `D = intersection_v (v - F)`, F = [-rho, rho]^2; `lower > upper` on an axis means D is
    empty (not raised)."""
    lower = vertices_xy.max(axis=0) - rho
    upper = vertices_xy.min(axis=0) + rho
    return lower, upper


def _shrinking_box_slab(
    mode: str, interval_index: int, lower: np.ndarray, upper: np.ndarray, L: float, t_start: float, t_end: float,
) -> Optional[SpacetimeSlab]:
    """The box `[lower + L(t - t_start), upper - L(t - t_start)]` on `[t_start, t_end]`, cut off where it becomes
    empty. None if it is already empty at `t_start` (or empties at once)."""
    width = float(np.min(upper - lower))
    if width < 0.0:
        return None
    if L > 0.0:
        t_end = min(t_end, t_start + width / (2.0 * L))
    if t_end <= t_start + 1e-9:
        return None
    # x <= upper_x - L (t - t_start)  <=>  x + L t <= upper_x + L t_start, etc.
    rows = [
        [1.0, 0.0, L, float(upper[0]) + L * t_start],
        [-1.0, 0.0, L, float(-lower[0]) + L * t_start],
        [0.0, 1.0, L, float(upper[1]) + L * t_start],
        [0.0, -1.0, L, float(-lower[1]) + L * t_start],
        [0.0, 0.0, -1.0, -t_start],
        [0.0, 0.0, 1.0, t_end],
    ]
    center = 0.5 * (np.asarray(lower, dtype=float) + np.asarray(upper, dtype=float))
    return SpacetimeSlab(mode, interval_index, t_start, t_end, np.array(rows), center, center.copy())


def erode_key_union_forward_only(
    scenario: ScenarioConfig,
    world_mean_future: np.ndarray,
    world_timestep_shapes: Dict[int, Dict[str, CalibratedShape]],
    rho: float,
    L: float,
    mode: str = "key",
    include_bridging: bool = True,
) -> List[SpacetimeSlab]:
    """Inner key certificate with forward-only propagation: on `[tau_k, tau_k+1]` the confidence region is the
    calibrated region at `tau_k` grown by `L (t - tau_k)` (5.17), so the eroded box is

        lower(t) = max_v v - rho + s,   upper(t) = min_v v + rho - s,   s = L (t - tau_k),

    affine in t and cut off where empty. Across clusters at one timestep the boxes are intersected (5.29).

    `include_bridging`: on `[0, tau_1]` the box of half-width `rho - L t` around the observed start position (5.19).
    Inputs in world coordinates (`pipeline.place_interval_shapes_at_instance`); timestep k is at `tau_grid[k]`.
    """
    tau_grid = scenario.tau_grid
    slabs: List[SpacetimeSlab] = []
    n_empty = 0

    if include_bridging:
        p0 = np.asarray(scenario.obstacle_initial_position, dtype=float)
        slab = _shrinking_box_slab(mode, -1, p0 - rho, p0 + rho, L, 0.0, float(tau_grid[0]))
        if slab is None:
            n_empty += 1
        else:
            slabs.append(slab)

    for k in range(len(tau_grid) - 1):
        shapes = world_timestep_shapes.get(k, {})
        if not shapes:
            continue
        boxes = [eroded_box(_absolute_vertices(s, world_mean_future[k]), rho) for s in shapes.values()]
        lower = np.max(np.stack([lo for lo, _ in boxes]), axis=0)
        upper = np.min(np.stack([up for _, up in boxes]), axis=0)
        slab = _shrinking_box_slab(mode, k, lower, upper, L, float(tau_grid[k]), float(tau_grid[k + 1]))
        if slab is None:
            n_empty += 1
        else:
            slabs.append(slab)

    if n_empty:
        print(
            f"    [key_region] WARNING: {n_empty} interval(s) have an EMPTY eroded key region at their start -- "
            f"rho={rho} is smaller than the confidence region's half-width there (or than the cross-cluster "
            "intersection, (5.29)). Increase rho or lower the speed bound."
        )
    return slabs
