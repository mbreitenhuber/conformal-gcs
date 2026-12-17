"""Per-step tubes and running certificates (Def. 6.3.1, Lemma 6.3.2).

At step s, interval I_s is anchored at the observed position (a ball of radius L (t - tau_s)); each later interval
I_k is anchored at the calibrated shape of pair (k|s) and grown forward with L = v_max (5.17), once per cluster m.

Obstacles: outer certificate = union over m of the dilated slabs (5.24); the running outer certificate intersects over
steps (a union of polytopes per interval, pruned; it collapses to the revealed branch once the mode is known).
Keys: inner certificate = intersection over m of the eroded regions (5.29), shrinking at rate L across the interval;
the running inner certificate is the union over steps.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from .. import geometry
from ..conformal.calibration import CalibratedShape
from ..conformal.spacetime_obstacle import SpacetimeSlab, build_slab_forward_only, point_anchor_shape
from . import polytopes as pt
from .calibration_cl import ClosedLoopCalibration

Poly = np.ndarray


def _ball_shape(n_facets: int) -> CalibratedShape:
    """Point anchor at the observed position with `n_facets` evenly spread directions (shared with the open loop's
    [0, tau_1] slab, `spacetime_obstacle.point_anchor_shape`)."""
    angles = np.linspace(0.0, 2.0 * np.pi, n_facets, endpoint=False)
    return point_anchor_shape(np.stack([np.cos(angles), np.sin(angles)], axis=1))


def obstacle_step_tubes(
    calib: ClosedLoopCalibration, s: int, y_s: np.ndarray, pred: np.ndarray, tau: np.ndarray, v_max: float, rho: float,
) -> Dict[int, List[Poly]]:
    """`{k: [polytope, ...]}` for k = s..N-1: the outer certificate of step s (already dilated by `rho`)."""
    N = calib.n_anchor
    out: Dict[int, List[Poly]] = {}
    ball = _ball_shape(calib.n_facets)
    L = np.full(ball.A.shape[0], v_max)
    slab = build_slab_forward_only("bridge", s, ball, y_s, pred[0], tau[s], tau[s + 1], L, rho)
    out[s] = [slab.constraints]
    for k in range(s + 1, N):
        for name, shape in calib.shapes[(k, s)].items():
            slab = build_slab_forward_only(
                name, k, shape, pred[k - s - 1], pred[k - s], tau[k], tau[k + 1], np.full(shape.A.shape[0], v_max), rho,
            )
            out.setdefault(k, []).append(slab.constraints)
    return out


def _key_box_rows(lower0: np.ndarray, upper0: np.ndarray, L: float, t0: float, t1: float) -> Poly:
    """Box `[lower0, upper0]` at t0 whose faces move inward at rate L (see module docstring)."""
    return np.array([
        [1.0, 0.0, L, upper0[0] + L * t0], [-1.0, 0.0, L, -lower0[0] + L * t0],
        [0.0, 1.0, L, upper0[1] + L * t0], [0.0, -1.0, L, -lower0[1] + L * t0],
        [0.0, 0.0, -1.0, -t0], [0.0, 0.0, 1.0, t1],
    ])


def key_step_pieces(
    calib: ClosedLoopCalibration, s: int, y_s: np.ndarray, pred: np.ndarray, tau: np.ndarray, v_max: float,
    rho_key: float,
) -> Dict[int, Poly]:
    """`{k: polytope}`: inner certificate of step s per interval (intersection over clusters); empty ones omitted."""
    N = calib.n_anchor
    out: Dict[int, Poly] = {}
    first = pt.prune(_key_box_rows(y_s - rho_key, y_s + rho_key, v_max, tau[s], tau[s + 1]))
    if first is not None:
        out[s] = first
    for k in range(s + 1, N):
        piece: Optional[Poly] = None
        for shape in calib.shapes[(k, s)].values():
            verts = geometry.polytope_vertices(shape.A, shape.b, shape.interior_point) + pred[k - s - 1]
            lower0, upper0 = verts.max(axis=0) - rho_key, verts.min(axis=0) + rho_key
            if np.any(lower0 > upper0):
                piece = None
                break
            box = _key_box_rows(lower0, upper0, v_max, tau[k], tau[k + 1])
            piece = pt.prune(box) if piece is None else pt.intersect(piece, box)
            if piece is None:
                break
        if piece is not None:
            out[k] = piece
    return out


@dataclass
class RunningObstacleCertificate:
    """bar O_s: per interval, a union of polytopes; `update` intersects with the new step's tubes."""

    max_polys: int = 24  # per interval; above this, pieces are merged per OLD piece (see `update`)
    intervals: Dict[int, List[Poly]] = field(default_factory=dict)

    def update(self, tubes: Dict[int, List[Poly]]) -> None:
        """`bar O_s(t) = bar O_{s-1}(t) cap (union_m Gamma_m(t))`, as a union of convex pieces. Above `max_polys`
        pieces, the intersections that come from the same old piece are replaced by their convex hull, which stays
        inside that old piece (monotonicity, Lemma 6.3.2) and still contains the exact intersection (validity)."""
        for k, polys in tubes.items():
            if k not in self.intervals:
                pruned = [pt.prune(p) for p in polys]
                self.intervals[k] = [p for p in pruned if p is not None]
                continue
            per_old = []
            for old in self.intervals[k]:
                per_old.append([i for i in (pt.intersect(old, p) for p in polys) if i is not None])
            if sum(len(p) for p in per_old) > self.max_polys:
                merged = []
                for pieces in per_old:
                    if len(pieces) > 1:
                        hull = pt.hull_of_union(pieces)
                        pieces = [hull] if hull is not None else pieces
                    merged.append(pieces)
                per_old = merged
            self.intervals[k] = [p for pieces in per_old for p in pieces]

    def slabs(self, s: int, tau: np.ndarray) -> List[SpacetimeSlab]:
        """Spacetime obstacles for planning at step s: every interval k >= s."""
        out = []
        for k in sorted(self.intervals):
            if k < s:
                continue
            for i, poly in enumerate(self.intervals[k]):
                c = np.zeros(2)
                out.append(SpacetimeSlab(f"run{k}_{i}", k, float(tau[k]), float(tau[k + 1]), poly, c, c))
        return out

    def contains(self, xyt: np.ndarray) -> np.ndarray:
        """(n,) bool: which (x, y, t) points lie inside the running outer certificate."""
        hit = np.zeros(xyt.shape[0], dtype=bool)
        for polys in self.intervals.values():
            for poly in polys:
                hit |= pt.contains(poly, xyt, tol=1e-9)
        return hit

    def occupancy(self, grid: np.ndarray) -> float:
        """Fraction of the `(n, 3)` grid points (x, y, t) inside the certificate (a union-aware size measure;
        summing piece volumes would double-count overlapping pieces)."""
        return float(np.mean(self.contains(grid))) if grid.shape[0] else 0.0


@dataclass
class RunningKeyCertificate:
    """bar K_s: the UNION of every step's inner pieces."""

    pieces: List[Tuple[int, int, Poly]] = field(default_factory=list)  # (step, interval k, polytope)

    def update(self, s: int, pieces: Dict[int, Poly]) -> None:
        for k, poly in pieces.items():
            self.pieces.append((s, k, poly))

    def slabs(self, s: int, tau: np.ndarray) -> List[SpacetimeSlab]:
        out = []
        for step, k, poly in self.pieces:
            if k < s:
                continue
            c = np.zeros(2)
            out.append(SpacetimeSlab(f"key{step}_{k}", k, float(tau[k]), float(tau[k + 1]), poly, c, c))
        return out

    def contains(self, xyt: np.ndarray, tol: float = 1e-4) -> np.ndarray:
        hit = np.zeros(xyt.shape[0], dtype=bool)
        for _, _, poly in self.pieces:
            hit |= pt.contains(poly, xyt, tol=tol)
        return hit

    def occupancy(self, grid: np.ndarray) -> float:
        """Fraction of the `(n, 3)` grid points (x, y, t) inside the certificate (cf. the obstacle certificate)."""
        return float(np.mean(self.contains(grid))) if grid.shape[0] and self.pieces else 0.0
