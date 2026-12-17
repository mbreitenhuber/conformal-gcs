"""Helpers for convex polytopes in (x, y, t), stored as `(m, 4)` rows `[ax, ay, at, c]` meaning `a . (x, y, t) <= c`
(the same convention as `SpacetimeSlab.constraints`)."""
from __future__ import annotations

from typing import List, Optional

import numpy as np
from scipy.spatial import ConvexHull, HalfspaceIntersection

from .. import geometry

Poly = np.ndarray  # (m, 4)


def vertices(C: Poly) -> Optional[np.ndarray]:
    """Vertices of the polytope, or None if it is empty / has empty interior / is unbounded."""
    center = geometry.chebyshev_center(C[:, :3], C[:, 3])
    if center is None:
        return None
    try:
        return HalfspaceIntersection(geometry.to_scipy_halfspaces(C[:, :3], C[:, 3]), center).intersections
    except Exception:  # degenerate / numerically unbounded -> treat as unusable
        return None


def prune(C: Poly, tol: float = 1e-7) -> Optional[Poly]:
    """Drops redundant rows (a row is kept iff >= 3 vertices lie on it) and returns None for an empty polytope.

    Intersecting tubes stacks their rows, so without pruning the number of hyperplanes the free-space
    decomposition has to enumerate grows with every replanning step."""
    V = vertices(C)
    if V is None:
        return None
    norms = np.linalg.norm(C[:, :3], axis=1)
    on_row = np.abs(V @ C[:, :3].T - C[:, 3][None, :]) <= tol * np.maximum(norms, 1.0)[None, :]
    keep = on_row.sum(axis=0) >= 3
    # dedupe identical (normalized) rows
    seen, rows = set(), []
    for j in np.flatnonzero(keep):
        key = tuple(np.round(np.append(C[j, :3], C[j, 3]) / max(norms[j], 1e-12), 6))
        if key not in seen:
            seen.add(key)
            rows.append(C[j])
    return np.array(rows) if len(rows) >= 4 else None


def intersect(A: Poly, B: Poly) -> Optional[Poly]:
    return prune(np.vstack([A, B]))


def hull_of_union(polys: List[Poly], tol: float = 1e-7) -> Optional[Poly]:
    """Smallest convex polytope containing every polytope in `polys` (an outer approximation of their union --
    safe for OUTER certificates, used only to cap the combinatorial growth of running intersections)."""
    pts = [vertices(P) for P in polys]
    pts = [p for p in pts if p is not None]
    if not pts:
        return None
    hull = ConvexHull(np.vstack(pts))
    return prune(np.hstack([hull.equations[:, :3], -hull.equations[:, 3:4]]), tol)


def contains(C: Poly, points: np.ndarray, tol: float = 1e-6) -> np.ndarray:
    """Boolean mask: which `(n, 3)` points (x, y, t) satisfy every row (within `tol`)."""
    return np.all(points @ C[:, :3].T <= C[:, 3][None, :] + tol, axis=1)


def times_at_point(C: Poly, xy: np.ndarray, t0: float, t1: float, tol: float = 1e-9) -> Optional[tuple]:
    """The set of times in `[t0, t1]` at which the fixed point `xy` lies in `C`, as `(lo, hi)`, or None if empty.

    Exact, no sampling: fixing `(x, y)` turns every row `ax x + ay y + at t <= c` into `at t <= g` with
    `g = c - ax x - ay y`, i.e. an upper bound on t (at > 0), a lower bound (at < 0) or a condition that holds for
    every t or none (at = 0). The set of times is the intersection of these half-lines with `[t0, t1]`. `tol`
    counts the boundary as inside (conservative for an OUTER certificate)."""
    g = C[:, 3] - C[:, :2] @ np.asarray(xy, dtype=float)
    at = C[:, 2]
    flat = np.abs(at) <= 1e-12
    if np.any(g[flat] < -tol):
        return None
    lo, hi = float(t0), float(t1)
    up, down = at > 1e-12, at < -1e-12
    if np.any(up):
        hi = min(hi, float(np.min(g[up] / at[up])))
    if np.any(down):
        lo = max(lo, float(np.max(g[down] / at[down])))
    return (lo, hi) if lo <= hi + tol else None


def shift_time(C: Poly, shift: float) -> Poly:
    """Re-express in a clock `t' = t - shift`: `a_t * t = a_t * (t' + shift)` so `c' = c - a_t * shift`."""
    out = C.copy()
    out[:, 3] = out[:, 3] - out[:, 2] * shift
    return out


def clip_time(C: Poly, t_lo: float, t_hi: float) -> Optional[Poly]:
    """Adds `t >= t_lo` and `t <= t_hi`."""
    extra = np.array([[0.0, 0.0, -1.0, -t_lo], [0.0, 0.0, 1.0, t_hi]])
    return prune(np.vstack([C, extra]))
