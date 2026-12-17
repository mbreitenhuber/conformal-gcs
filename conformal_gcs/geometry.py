"""Polytope helpers. Halfspaces are stored as `A x <= b` (scipy uses `A x + b <= 0`, see `to_scipy_halfspaces`)."""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
from scipy.optimize import linprog
from scipy.spatial import ConvexHull, HalfspaceIntersection


def rotate_translate(vertices_local: np.ndarray, heading: float, position: np.ndarray) -> np.ndarray:
    """Rotate a local-frame polygon by `heading` and translate to `position`."""
    c, s = np.cos(heading), np.sin(heading)
    rot = np.array([[c, -s], [s, c]])
    return vertices_local @ rot.T + position


def to_relative_frame(points_world: np.ndarray, heading: float, position: np.ndarray) -> np.ndarray:
    """Inverse of `rotate_translate`: `x_local = R^T (x_world - position)`."""
    c, s = np.cos(heading), np.sin(heading)
    rot = np.array([[c, -s], [s, c]])
    return (np.asarray(points_world, dtype=float) - position) @ rot


def rotate_translate_hrep(A: np.ndarray, b: np.ndarray, heading: float, position: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Rotates and translates `{x : A x <= b}`: `A_world = A R^T`, `b_world = b + A_world position`. With
    `position = 0` it only rotates (for residual-space shapes)."""
    c, s = np.cos(heading), np.sin(heading)
    rot = np.array([[c, -s], [s, c]])
    A_world = A @ rot.T
    b_world = b + A_world @ position
    return A_world, b_world


def to_scipy_halfspaces(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Convert `A x <= b` rows to scipy's `[A | b'] x <= 0` stacked format."""
    return np.hstack([A, -np.asarray(b).reshape(-1, 1)])


def find_interior_point(A: np.ndarray, b: np.ndarray, guess: np.ndarray, n_dims: int) -> Optional[np.ndarray]:
    """`guess` if it is strictly interior to `A x <= b`, else None."""
    margins = b - A @ guess
    if np.all(margins > 1e-9):
        return guess
    return None


def chebyshev_center(A: np.ndarray, b: np.ndarray) -> Optional[np.ndarray]:
    """Interior point of `{x : A x <= b}` from the Chebyshev-centre LP (max r s.t. `A_i x + r |A_i| <= b_i`). None if
    infeasible, unbounded or without interior. Fallback when a guess fails."""
    m, n = A.shape
    norms = np.linalg.norm(A, axis=1)
    A_ub = np.hstack([A, norms[:, None]])
    c = np.zeros(n + 1)
    c[-1] = -1.0  # maximize r == minimize -r
    bounds = [(None, None)] * n + [(0, None)]
    result = linprog(c, A_ub=A_ub, b_ub=b, bounds=bounds, method="highs")
    if not result.success or result.x[-1] <= 1e-9:
        return None
    return result.x[:n]


def polytope_vertices(A: np.ndarray, b: np.ndarray, interior_point: np.ndarray) -> np.ndarray:
    """Vertices of the polytope `{x : A x <= b}` via scipy's HalfspaceIntersection."""
    hs = HalfspaceIntersection(to_scipy_halfspaces(A, b), interior_point)
    return hs.intersections


def convex_hull_mesh3d(vertices: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Triangulate a 3D point cloud's convex hull for plotly's `Mesh3d`.

    Returns (x, y, z, triangles) where `triangles` is an (n_tri, 3) index array.
    """
    hull = ConvexHull(vertices)
    x, y, z = vertices[:, 0], vertices[:, 1], vertices[:, 2]
    return x, y, z, hull.simplices


def slice_hrep_at_t(
    constraints_xyt: np.ndarray, t: float, tol: float = 1e-9,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """2D H-rep `(A2, b2)` of a spacetime H-rep at time `t` (`b2 = c - at t`), or None if `t` is outside its time
    window. Rows without spatial part are checked against `t` and then dropped."""
    ax, ay, at, c = constraints_xyt[:, 0], constraints_xyt[:, 1], constraints_xyt[:, 2], constraints_xyt[:, 3]
    A2 = np.stack([ax, ay], axis=1)
    b2 = c - at * t
    keep = np.linalg.norm(A2, axis=1) > 1e-12
    if np.any(at[~keep] * t > c[~keep] + tol):
        return None
    return A2[keep], b2[keep]


def cross_section_2d(constraints_xyt: np.ndarray, t: float, interior_point_xy: np.ndarray) -> Optional[np.ndarray]:
    """Slice a spacetime polytope's constraints (rows `[ax, ay, at, c]`, meaning
    `ax*x + ay*y + at*t <= c`) at a fixed time `t`, returning the resulting 2D
    polygon's vertices (in plot order), or None if `t` is outside the slab / the
    interior point isn't valid at this `t`.
    """
    sliced = slice_hrep_at_t(constraints_xyt, t)
    if sliced is None:
        return None
    A2, b2 = sliced
    if A2.shape[0] < 3:
        return None
    pt = find_interior_point(A2, b2, interior_point_xy, 2)
    if pt is None:
        # fall back to a small search around the guess
        for scale in (0.5, 0.1, 0.01):
            for _ in range(8):
                cand = interior_point_xy + scale * (np.random.rand(2) - 0.5)
                pt = find_interior_point(A2, b2, cand, 2)
                if pt is not None:
                    break
            if pt is not None:
                break
    if pt is None:
        # fallback: Chebyshev-centre LP
        pt = chebyshev_center(A2, b2)
    if pt is None:
        return None
    try:
        verts = polytope_vertices(A2, b2, pt)
    except Exception:
        return None
    # order vertices angularly around their centroid for a clean polygon patch
    center = verts.mean(axis=0)
    angles = np.arctan2(verts[:, 1] - center[1], verts[:, 0] - center[0])
    return verts[np.argsort(angles)]


def minkowski_dilate(constraints_xyt: np.ndarray, rho: float) -> np.ndarray:
    """Minkowski dilation by a ball of radius `rho` (5.24), on the spatial part of each row."""
    out = constraints_xyt.copy()
    spatial_norm = np.linalg.norm(out[:, :2], axis=1)
    out[:, 3] = out[:, 3] + rho * spatial_norm
    return out


def obstacle_circumradius(vertices_local: np.ndarray) -> float:
    return float(np.max(np.linalg.norm(vertices_local, axis=1)))
