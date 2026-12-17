"""Spacetime GCS planner on top of augmented-gcs (Sec. 7.1).

Pipeline of `AugmentedGCSPlanner`:
  1. `enumerate_cells` partitions `field_bounds x [0, T]` by the hyperplanes of the obstacle slabs (Gurobi solution
     pool), separately per interval (`build_partitioned_raw_gcs`).
  2. `merge_leaves` drops the covered cells and merges the free ones (`merge_level`).
  3. The cells become a `RawGCS`; consecutive intervals are stitched across their shared time boundary.
  4. Start and goal are injected as point vertices; keys and doors add layers (`build_key_door_raw_gcs`).
  5. `STBezierGCS` builds Drake's `GraphOfConvexSets` and solves the relaxation with rounding.

Terminal conditions (`solver_kwargs["terminal"]`):
  * "free_arrival" (default, open loop): one convex target vertex `{goal} x [0, T]`; the path ends at a free arrival
    time t_a, cost = path length + t_a.
  * "candidate_times": one solve per candidate arrival time, the earliest feasible wins (used in the replays).
  * "fixed_time" (closed loop, Sec. 6.4): the path ends at (goal, T) and enters the goal's target chain at a free t_a.
"""
from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .. import geometry
from ..conformal.spacetime_obstacle import SpacetimeSlab, find_blocking_slabs


def _leaves_to_gcs_no_minimize(merged_leaves: np.ndarray, H_all: np.ndarray, f_all: np.ndarray, tol: float = 1e-9):
    """`leaves_to_gcs` of augmented-gcs without its per-cell H-rep minimization (one LP per row, the dominant
    cost). Redundant rows do not change the cells."""
    from gcs.core.graph import HPolytope, RawGCS

    leaves_arr = np.asarray(merged_leaves, dtype=float)
    H_arr = np.asarray(H_all, dtype=float)
    f_arr = np.asarray(f_all, dtype=float).reshape(-1)
    n_cols = leaves_arr.shape[1]

    vertices = []
    for j in range(n_cols):
        marking = leaves_arr[:, j]
        active_mask = np.abs(marking) > tol
        if not np.any(active_mask):
            vertices.append(HPolytope(A=np.zeros((0, H_arr.shape[1]), dtype=float), b=np.zeros(0)))
            continue
        active_signs = marking[active_mask].reshape(-1, 1)
        A_cell = H_arr[active_mask] * active_signs
        b_cell = f_arr[active_mask] * marking[active_mask]
        vertices.append(HPolytope(A=A_cell, b=b_cell))

    edges: list[tuple[int, int]] = []
    for i in range(n_cols - 1):
        col_i = leaves_arr[:, i]
        for j in range(i + 1, n_cols):
            col_j = leaves_arr[:, j]
            active_mask = (np.abs(col_i) > tol) & (np.abs(col_j) > tol)
            diff_count = int(np.count_nonzero(np.abs(col_i[active_mask] - col_j[active_mask]) > tol))
            if diff_count == 1:
                edges.append((i, j))
                edges.append((j, i))

    vertex_names = [f"cell_{i}" for i in range(n_cols)]
    return RawGCS(vertices=vertices, edges=edges, vertex_names=vertex_names)


def _inject_point_vertex(point_xyt: np.ndarray, raw_gcs, H_all: np.ndarray, f_all: np.ndarray,
                          merged: np.ndarray, tol: float = 1e-9) -> int:
    """Makes sure `raw_gcs` has a vertex containing `point_xyt`: the capped cell enumeration may miss the cell, so it
    is built from the point's sign vector and connected to the existing cells. Call before `STBezierGCS` is built."""
    from gcs.core.graph import HPolytope
    from gcs.geometry.partition import find_containing_sets

    existing_idx = find_containing_sets(point_xyt, raw_gcs, first_only=True)
    if existing_idx is not None:
        return existing_idx

    margins = f_all - H_all @ point_xyt
    sign_vec = np.where(margins >= -tol, 1.0, -1.0)
    new_vertex = HPolytope(A=H_all * sign_vec[:, None], b=f_all * sign_vec)
    new_idx = raw_gcs.add_vertex(new_vertex, name=f"injected_{len(raw_gcs.vertices)}")

    n_new_edges = 0
    best_diff_count = None
    best_diff_j = None
    best_diff_rows = None
    best_active_count = None
    for j in range(merged.shape[1]):
        col = merged[:, j]
        # diff_count == 0: the point lies in this cell; cells without active rows are skipped
        active = np.abs(col) > tol
        active_count = int(active.sum())
        diff_rows = np.flatnonzero(active)[sign_vec[active] != col[active]]
        diff_count = int(diff_rows.size)
        contained = diff_count == 0 and active_count > 0
        if contained or diff_count == 1:
            raw_gcs.add_edge(new_idx, j)
            raw_gcs.add_edge(j, new_idx)
            n_new_edges += 1
        if best_diff_count is None or diff_count < best_diff_count:
            best_diff_count, best_diff_j, best_diff_rows, best_active_count = diff_count, j, diff_rows, active_count

    print(f"    [AugmentedGCSPlanner] injected free cell for point {tuple(point_xyt)}: "
          f"vertex {new_idx}, {n_new_edges} adjacency edges to existing cells")
    if n_new_edges == 0:
        if best_diff_j is not None:
            rows_desc = [tuple(H_all[r]) + (f_all[r],) for r in (best_diff_rows if best_diff_rows is not None else [])]
            print(f"    [AugmentedGCSPlanner] WARNING: injected vertex {new_idx} has NO edges to "
                  f"the rest of the graph -- it will be unreachable even though it's geometrically free. "
                  f"Closest existing free cell (column {best_diff_j}, {best_active_count} of its own rows "
                  f"active) differs by {best_diff_count} row(s) (need 1 for adjacency, or 0 WITH active "
                  f"rows > 0 for containment): disagreeing [ax, ay, at, c] rows = {rows_desc}")
        else:
            print(f"    [AugmentedGCSPlanner] WARNING: injected vertex {new_idx} has NO edges to "
                  f"the rest of the graph -- it will be unreachable even though it's geometrically free "
                  f"(no other free cells exist to compare against).")
    return new_idx


def _split_cell_by_points(raw_gcs, cell_idx: int, point_a_xyt: np.ndarray, point_b_xyt: np.ndarray) -> tuple:
    """Splits cell `cell_idx` by the bisector of two points so that they lie in different, adjacent cells
    (`STBezierGCS` cannot route between a source and target in the same region). Neighbours are connected to both
    halves. Returns `(idx_a, idx_b)`."""
    from gcs.core.graph import HPolytope

    vertex = raw_gcs.vertices[cell_idx]
    hpolytope = vertex.set if hasattr(vertex, "set") else vertex
    A, b = hpolytope.A, hpolytope.b

    point_a = np.asarray(point_a_xyt, dtype=float)
    point_b = np.asarray(point_b_xyt, dtype=float)
    direction = point_b - point_a
    norm = np.linalg.norm(direction)
    if norm < 1e-9:
        raise ValueError("Cannot split a cell between two (near-)coincident points.")
    n = direction / norm
    c = float(n @ (0.5 * (point_a + point_b)))

    A_a = np.vstack([A, n[None, :]])
    b_a = np.concatenate([b, [c]])
    A_b = np.vstack([A, -n[None, :]])
    b_b = np.concatenate([b, [-c]])

    neighbors = sorted({e.v if e.u == cell_idx else e.u for e in raw_gcs.edges if cell_idx in (e.u, e.v)})

    hpolytope.A = A_a
    hpolytope.b = b_a

    idx_b = raw_gcs.add_vertex(HPolytope(A=A_b, b=b_b), name=f"split_{len(raw_gcs.vertices)}")
    raw_gcs.add_edge(cell_idx, idx_b)
    raw_gcs.add_edge(idx_b, cell_idx)
    for neighbor_idx in neighbors:
        raw_gcs.add_edge(idx_b, neighbor_idx)
        raw_gcs.add_edge(neighbor_idx, idx_b)

    return cell_idx, idx_b


def _add_fixed_point_vertex(raw_gcs, point_xyt: np.ndarray, cell_idx: int) -> int:
    """Adds a degenerate region containing only `point_xyt`, connected to `cell_idx`, so the path starts/ends exactly
    at the point (as in augmented-gcs's `drone.py`). Returns its vertex index."""
    from gcs.core.graph import HPolytope

    point_vertex = HPolytope.make_box(point_xyt, point_xyt)
    idx = raw_gcs.add_vertex(point_vertex, name=f"point_{len(raw_gcs.vertices)}")
    raw_gcs.add_edge(cell_idx, idx)
    raw_gcs.add_edge(idx, cell_idx)
    return idx


def _add_merged_point_vertex(raw_gcs, point_xyt: np.ndarray, cell_indices: Sequence[int]) -> int:
    """`_add_fixed_point_vertex` connected to several cells (e.g. one per key layer), like augmented-gcs's
    `merged_target`."""
    unique = list(dict.fromkeys(int(c) for c in cell_indices))
    idx = _add_fixed_point_vertex(raw_gcs, point_xyt, unique[0])
    for cell_idx in unique[1:]:
        raw_gcs.add_edge(cell_idx, idx)
        raw_gcs.add_edge(idx, cell_idx)
    return idx


def _end_description(terminal: str, t_horizon: float) -> str:
    """How the path of a single-solve terminal condition ends, for log and error messages."""
    if terminal == "free_arrival":
        return "ending on the goal at its arrival time"
    return f"ending on the goal at t = {t_horizon:g}"


def _goal_injection_times(t_horizon: float, boundaries: Sequence[float], n_grid: int = 15) -> List[float]:
    """Times at which the goal is injected before `_add_goal_segment_target`: interval midpoints plus `n_grid` evenly
    spaced times. Only makes sure the cells along the goal's spacetime line exist."""
    T = float(t_horizon)
    bounds = sorted({0.0, T} | {float(b) for b in boundaries if 0.0 <= b <= T})
    mids = [0.5 * (a + b) for a, b in zip(bounds[:-1], bounds[1:]) if b - a > 1e-9]
    grid = [float(f * T) for f in np.linspace(0.0, 1.0, n_grid + 1)[1:]]
    return sorted(set(mids) | set(grid))


def _inject_goal_points(goal_xy: np.ndarray, times: Sequence[float], blocking_slabs: Sequence[SpacetimeSlab],
                        inject_fns: Sequence) -> int:
    """Injects `(goal, t)` for every `t` in `times` at which no slab of `blocking_slabs` contains it, once per
    `inject_fns` entry (one per layer of a key-door graph). Returns the number of injected points."""
    n = 0
    for t in times:
        point = np.array([float(goal_xy[0]), float(goal_xy[1]), float(t)])
        if find_blocking_slabs(point, list(blocking_slabs)):
            continue
        for inject in inject_fns:
            inject(point)
        n += 1
    return n


def _add_goal_segment_target(raw_gcs, goal_xy: np.ndarray, t_horizon: float, exclude: Sequence[int] = ()) -> int:
    """Terminal condition "free_arrival": adds `{goal} x [0, T]` as one convex target vertex, entered from every cell
    (except `exclude`) that contains `(goal, t)` for some t. The arrival time is a continuous variable. Call after
    the goal injections and before `STBezierGCS` is built."""
    from gcs.core.graph import HPolytope

    gx, gy = float(goal_xy[0]), float(goal_xy[1])
    T = float(t_horizon)
    skip = {int(i) for i in exclude}
    entries = []
    for j, vertex in enumerate(list(raw_gcs.vertices)):
        if j in skip:
            continue
        hp = vertex.set if hasattr(vertex, "set") else vertex
        if hp.A.shape[0] == 0:
            continue
        if _time_range_at_xy(hp.A, hp.b, np.array([gx, gy]), 0.0, T) is not None:
            entries.append(j)
    if not entries:
        raise RuntimeError(f"No free cell contains the goal {(gx, gy)} at any time in [0, {T:g}]: the goal is never free.")
    idx = raw_gcs.add_vertex(HPolytope.make_box([gx, gy, 0.0], [gx, gy, T]), name="target_segment")
    for j in entries:
        raw_gcs.add_edge(j, idx)
    print(f"    [AugmentedGCSPlanner] goal segment {{goal}} x [0, {T:g}] as target vertex {idx}, "
          f"entered from {len(entries)} cell(s); the arrival time is free")
    return idx


def _candidate_goal_times(solver_kwargs: dict, t_horizon: float, t_min_feasible: float) -> List[float]:
    """Candidate arrival times of "candidate_times": `n_goal_time_candidates` times over (0, T], ascending, without
    those below the straight-line time `t_min_feasible`."""
    n_candidates = solver_kwargs.get("n_goal_time_candidates", 15)
    times = [float(frac * t_horizon) for frac in np.linspace(0.0, 1.0, n_candidates + 1)[1:]]
    skipped = [t for t in times if t < t_min_feasible]
    if skipped:
        print(f"    [AugmentedGCSPlanner] skipping {len(skipped)} goal-time candidate(s) below "
              f"the unobstructed feasibility floor ({t_min_feasible:.2f}s): {[round(t, 2) for t in skipped]}")
    return [t for t in times if t >= t_min_feasible]


def _solve_candidate_targets(planner, source_idx: int, candidate_targets, options, samples_per_segment: int,
                             tag: str = ""):
    """Solves against each candidate target in ascending time; returns `(trajectory, attempts)` for the first feasible
    one, or `(None, attempts)`."""
    attempts = []
    for t_candidate, target_idx, label in candidate_targets:
        print(f"    [AugmentedGCSPlanner] {tag}solving: goal cell {target_idx} ({label}) at t={t_candidate:.2f}...")
        start_time = time.time()
        solution = planner.solve(source_idx, target_idx, options=options)
        # is_feasible(), not result.is_success(): the latter can be True although every rounding candidate failed
        found_path = solution.is_feasible()
        print(f"    [AugmentedGCSPlanner] {tag}solve finished in {time.time() - start_time:.1f}s: success={found_path}")
        if found_path:
            samples = solution.sample_path(samples_per_segment=samples_per_segment)
            print(f"    [AugmentedGCSPlanner] {tag}SUCCESS via {label} at t={t_candidate:.2f}")
            return PlannedTrajectory(times=samples[:, 2], positions=samples[:, :2], is_placeholder=False), attempts
        attempts.append(round(t_candidate, 2))
    return None, attempts


# ----------------------------------------------------------------------------------------------------------------------
# Terminal condition "fixed_time": the path ends at (goal, T); the arrival time t_a is free. The target is the goal's
# spacetime lift minus the obstacles, cut at the interval boundaries into a chain of cells. Waiting in the chain costs
# no time, so the cost is path length + t_a. One chain serves every key layer as long as the goal overlaps no door.
# ----------------------------------------------------------------------------------------------------------------------
_TARGET_MIN_LEN = 1e-6


def _time_range_at_xy(A: np.ndarray, b: np.ndarray, xy: np.ndarray, t_lo: float, t_hi: float,
                      tol: float = 1e-9) -> Optional[Tuple[float, float]]:
    """`{t in [t_lo, t_hi] : A [xy; t] <= b}` for an H-rep over (x, y, t): an interval, or `None` when empty."""
    A = np.asarray(A, dtype=float)
    rhs = np.asarray(b, dtype=float) - A[:, :2] @ np.asarray(xy, dtype=float)
    a_t = A[:, 2]
    flat = np.abs(a_t) <= tol
    if np.any(rhs[flat] < -1e-7):
        return None
    lo, hi = float(t_lo), float(t_hi)
    up, down = a_t > tol, a_t < -tol
    if up.any():
        hi = min(hi, float(np.min(rhs[up] / a_t[up])))
    if down.any():
        lo = max(lo, float(np.max(rhs[down] / a_t[down])))
    return (lo, hi) if hi >= lo else None


def _time_boundaries(slabs: Sequence[SpacetimeSlab], t_horizon: float) -> List[float]:
    """The interval boundaries the free-space decomposition cuts time at (the same set `build_partitioned_raw_gcs` uses)."""
    return sorted({0.0, float(t_horizon)} | {float(s.t_start) for s in slabs} | {float(s.t_end) for s in slabs})


def _assert_target_clear_of_doors(goal_xy: np.ndarray, door_slabs: Sequence[SpacetimeSlab], t_horizon: float) -> None:
    """The shared target chain is only valid if the goal never lies inside a locked door (see the header above)."""
    for slab in door_slabs:
        rng = _time_range_at_xy(slab.constraints[:, :3], slab.constraints[:, 3], goal_xy, 0.0, t_horizon)
        if rng is not None and rng[1] - rng[0] > _TARGET_MIN_LEN:
            raise ValueError(
                f"The goal {tuple(np.round(goal_xy, 3))} lies inside a locked door (door slab {slab.mode!r}, for "
                f"t in [{rng[0]:.2f}, {rng[1]:.2f}]). The shared target chain needs a goal that overlaps no door; with one "
                "that does, the chain would have to be copied per key layer."
            )


def _add_target_chain(raw_gcs, goal_xy: np.ndarray, t_horizon: float, boundaries: Sequence[float]) -> Tuple[int, List[int]]:
    """Adds the target chain for `goal_xy` and returns `(terminal_idx, chain_indices)`. Per interval, the stretches of
    time in which cells contain the goal are merged into degenerate cells `{goal} x [lo, hi]`, wired to their cells and
    to the next run; the terminal point `(goal, T)` hangs off the last run. Raises RuntimeError if the goal is occupied
    at T. Call after all cells are in the graph and before `STBezierGCS` is built."""
    from gcs.core.graph import HPolytope

    gx, gy = float(goal_xy[0]), float(goal_xy[1])
    T = float(t_horizon)
    bounds = [b for b in boundaries if -1e-12 <= b <= T + 1e-12]
    spans: List[List[Tuple[float, float, int]]] = [[] for _ in range(len(bounds) - 1)]
    for j, vertex in enumerate(list(raw_gcs.vertices)):
        hp = vertex.set if hasattr(vertex, "set") else vertex
        if hp.A.shape[0] == 0:
            continue
        rng = _time_range_at_xy(hp.A, hp.b, np.array([gx, gy]), 0.0, T)
        if rng is None or rng[1] - rng[0] <= _TARGET_MIN_LEN:
            continue
        for k, (b0, b1) in enumerate(zip(bounds[:-1], bounds[1:])):
            lo, hi = max(rng[0], b0), min(rng[1], b1)
            if hi - lo > _TARGET_MIN_LEN:
                spans[k].append((lo if lo > b0 + _TARGET_MIN_LEN else b0, hi if hi < b1 - _TARGET_MIN_LEN else b1, j))

    runs: List[Tuple[int, float, float, List[int]]] = []  # (interval, lo, hi, cells)
    for k, items in enumerate(spans):
        cur = None
        for lo, hi, j in sorted(items):
            if cur is not None and lo <= cur[1] + _TARGET_MIN_LEN:
                cur[1] = max(cur[1], hi)
                cur[2].append(j)
            else:
                if cur is not None:
                    runs.append((k, cur[0], cur[1], cur[2]))
                cur = [lo, hi, [j]]
        if cur is not None:
            runs.append((k, cur[0], cur[1], cur[2]))

    chain: List[int] = []
    for k, lo, hi, cells in runs:
        idx = raw_gcs.add_vertex(HPolytope.make_box([gx, gy, lo], [gx, gy, hi]), name=f"target_{len(raw_gcs.vertices)}")
        for j in cells:
            raw_gcs.add_edge(j, idx)
            raw_gcs.add_edge(idx, j)
        chain.append(idx)
    n_chain_edges = 0
    for a, (ka, _, hi_a, _) in enumerate(runs):
        for b, (kb, lo_b, _, _) in enumerate(runs):
            if kb == ka + 1 and abs(hi_a - lo_b) <= _TARGET_MIN_LEN:
                raw_gcs.add_edge(chain[a], chain[b])
                n_chain_edges += 1

    last = [chain[i] for i, (_, _, hi, _) in enumerate(runs) if hi >= T - 1e-9]
    if not last:
        raise RuntimeError(
            f"The goal {(gx, gy)} is not free at the end of the horizon (t = {T:g}): no target cell reaches it. With a fixed "
            "final time the robot has to be able to stand on the goal at T."
        )
    terminal = raw_gcs.add_vertex(HPolytope.make_box([gx, gy, T], [gx, gy, T]), name="target_end")
    for idx in last:
        raw_gcs.add_edge(idx, terminal)
    print(f"    [AugmentedGCSPlanner] target chain: {len(runs)} target cell(s) over {len(bounds) - 1} interval(s), "
          f"{n_chain_edges} chain edge(s), terminal point (goal, t={T:g}) as vertex {terminal}")
    return terminal, chain + [terminal]


_TARGET_AWARE_CLASS = None


def _target_aware_stbezier(raw_gcs, free_time_keys: Sequence[int], **kwargs):
    """`STBezierGCS` in which the segments of `free_time_keys` (the target chain) carry no time cost, so the time term
    becomes the arrival time t_a."""
    global _TARGET_AWARE_CLASS
    from gcs.solvers.spacetime_gcs import STBezierGCS

    if _TARGET_AWARE_CLASS is None:
        if not (hasattr(STBezierGCS, "_add_segment_costs") and hasattr(STBezierGCS, "_vertex_name")):
            raise RuntimeError("This augmented-gcs version has no STBezierGCS._add_segment_costs/_vertex_name hooks; "
                               "the target chain's free waiting cannot be installed.")

        class _TargetAwareSTBezierGCS(STBezierGCS):
            def __init__(self, *args, free_time_keys=(), **kw):
                self._free_time_names = {self._vertex_name(k) for k in free_time_keys}
                super().__init__(*args, **kw)

            def _add_segment_costs(self, vertex):
                if vertex.name() in self._free_time_names:
                    weight = self.time_cost_weight
                    self.time_cost_weight = 0.0
                    try:
                        super()._add_segment_costs(vertex)
                    finally:
                        self.time_cost_weight = weight
                else:
                    super()._add_segment_costs(vertex)

        _TARGET_AWARE_CLASS = _TargetAwareSTBezierGCS
    return _TARGET_AWARE_CLASS.from_raw_gcs(raw_gcs, free_time_keys=tuple(free_time_keys), **kwargs)


def _build_stbezier(stbezier_cls, raw_gcs, chain_idx, time_cost_weight: float, path_length_weight: float,
                    pass_weights: bool = False, **kwargs):
    """The planner's STBezierGCS: unmodified (with the cost weights if `pass_weights`), or, with a target chain
    ("fixed_time"), the variant without time cost on the chain."""
    if chain_idx is None:
        if pass_weights:
            return stbezier_cls.from_raw_gcs(raw_gcs, time_cost_weight=time_cost_weight,
                                             path_length_weight=path_length_weight, **kwargs)
        return stbezier_cls.from_raw_gcs(raw_gcs, **kwargs)
    return _target_aware_stbezier(raw_gcs, chain_idx, time_cost_weight=time_cost_weight,
                                  path_length_weight=path_length_weight, **kwargs)


@dataclass
class _IntervalPartition:
    """The free-space decomposition of one interval, as built by `build_partitioned_raw_gcs`."""

    t_lo: float
    t_hi: float
    H_all: np.ndarray
    f_all: np.ndarray
    merged: np.ndarray  # this interval's own free-cell columns (LOCAL indices)
    vertex_offset: int  # index into the combined raw_gcs.vertices where this interval's cells start
    n_vertices: int


def _stitch_interval_edges(
    hpolytopes_a: List, offset_a: int, hpolytopes_b: List, offset_b: int, t_boundary: float,
) -> List[Tuple[int, int]]:
    """Edges between the free cells of consecutive intervals: two cells are adjacent if their cross-sections at
    `t_boundary` overlap with positive area (Chebyshev-centre LP)."""
    edges: List[Tuple[int, int]] = []
    slices_a = [geometry.slice_hrep_at_t(np.hstack([hp.A, hp.b.reshape(-1, 1)]), t_boundary) for hp in hpolytopes_a]
    slices_b = [geometry.slice_hrep_at_t(np.hstack([hp.A, hp.b.reshape(-1, 1)]), t_boundary) for hp in hpolytopes_b]
    for local_i, slice_a in enumerate(slices_a):
        if slice_a is None:
            continue
        A_a, b_a = slice_a
        for local_j, slice_b in enumerate(slices_b):
            if slice_b is None:
                continue
            A_b, b_b = slice_b
            A2 = np.vstack([A_a, A_b])
            b2 = np.concatenate([b_a, b_b])
            if geometry.chebyshev_center(A2, b2) is not None:
                gi, gj = offset_a + local_i, offset_b + local_j
                edges.append((gi, gj))
                edges.append((gj, gi))
    return edges


def build_partitioned_raw_gcs(
    field_bounds: Sequence[float],
    t_horizon: float,
    spacetime_obstacles: List[SpacetimeSlab],
    method: str,
    max_solutions: int,
    use_reference_leaves_to_gcs: bool,
    merge_level: int = 2,
) -> Tuple[object, List[_IntervalPartition]]:
    """Free-space graph built per interval (Sec. 7.2.1): the hyperplane arrangement of each interval's active slabs is
    enumerated and merged separately, then consecutive intervals are stitched with `_stitch_interval_edges`.

    `merge_level` is passed to `merge_leaves`: 2 (default) also merges across several rows (LP-checked), 1 merges
    face-adjacent cells, 0 only removes covered cells.
    """
    from gcs.core.graph import HPolytope, RawGCS
    from gcs.geometry.partition import _free_space_leaves, enumerate_cells, leaves_to_gcs, merge_leaves

    xmin, xmax, ymin, ymax = field_bounds
    boundaries = sorted(
        {0.0, t_horizon} | {s.t_start for s in spacetime_obstacles} | {s.t_end for s in spacetime_obstacles}
    )
    eps = 1e-6

    all_vertices: List = []
    all_names: List[str] = []
    all_edges: List[Tuple[int, int]] = []
    partitions: List[_IntervalPartition] = []
    prev_hpolytopes: Optional[List] = None
    prev_offset = 0

    for k, (t_lo, t_hi) in enumerate(zip(boundaries[:-1], boundaries[1:])):
        interval_obstacles = [
            s for s in spacetime_obstacles if s.t_start <= t_lo + eps and s.t_end >= t_hi - eps
        ]
        domain_k = HPolytope.make_box([xmin, ymin, t_lo], [xmax, ymax, t_hi])
        obstacles_k = [
            HPolytope(s.constraints[:, :3].copy(), s.constraints[:, 3].copy()) for s in interval_obstacles
        ]
        n_hyperplanes_k = sum(o.A.shape[0] for o in obstacles_k)
        tag = f"[interval {k}: t=[{t_lo:.2f},{t_hi:.2f}]]"
        print(f"    [AugmentedGCSPlanner] {tag} enumerate_cells: {len(obstacles_k)} obstacle slabs, "
              f"{n_hyperplanes_k} hyperplanes, method={method!r}, max_solutions={max_solutions}")
        start_time = time.time()
        leaves_k, H_all_k, f_all_k, obstacle_row_indices_k = enumerate_cells(
            domain_k, obstacles_k, method=method, max_solutions=max_solutions, verbose=(method == "reverse_search"),
        )
        print(f"    [AugmentedGCSPlanner] {tag} enumerate_cells finished in "
              f"{time.time() - start_time:.1f}s, {leaves_k.shape[1]} cells found")
        if merge_level == 0:
            merged_k = _free_space_leaves(leaves_k, obstacle_row_indices_k)
        else:
            merge_kwargs_k = {"merge_level": merge_level}
            if merge_level == 2:
                merge_kwargs_k["H_all"] = H_all_k
                merge_kwargs_k["f_all"] = f_all_k
            merged_k = merge_leaves(leaves_k, obstacle_row_indices_k, **merge_kwargs_k)
        print(f"    [AugmentedGCSPlanner] {tag} merge_leaves (level {merge_level}): {merged_k.shape[1]} free cells remain")
        if merged_k.shape[1] == 0:
            raise RuntimeError(
                f"Free-space decomposition is empty in interval t=[{t_lo:.2f}, {t_hi:.2f}]: its "
                "active spacetime obstacles cover the entire field_bounds slice."
            )
        if use_reference_leaves_to_gcs:
            raw_gcs_k = leaves_to_gcs(merged_k, H_all_k, f_all_k)
        else:
            raw_gcs_k = _leaves_to_gcs_no_minimize(merged_k, H_all_k, f_all_k)
        print(f"    [AugmentedGCSPlanner] {tag} leaves_to_gcs: {len(raw_gcs_k.vertices)} vertices, "
              f"{len(raw_gcs_k.edges)} edges")

        offset = len(all_vertices)
        hpolytopes_k = [v.set if hasattr(v, "set") else v for v in raw_gcs_k.vertices]
        all_vertices.extend(hpolytopes_k)
        all_names.extend([f"interval{k}_cell{i}" for i in range(len(hpolytopes_k))])
        for e in raw_gcs_k.edges:
            all_edges.append((offset + e.u, offset + e.v))
        partitions.append(_IntervalPartition(
            t_lo=t_lo, t_hi=t_hi, H_all=H_all_k, f_all=f_all_k, merged=merged_k,
            vertex_offset=offset, n_vertices=len(hpolytopes_k),
        ))

        if prev_hpolytopes is not None:
            stitch_edges = _stitch_interval_edges(prev_hpolytopes, prev_offset, hpolytopes_k, offset, t_lo)
            print(f"    [AugmentedGCSPlanner] [boundary t={t_lo:.2f}] stitched "
                  f"{len(stitch_edges) // 2} adjacent free-cell pair(s) across intervals {k - 1}|{k}")
            all_edges.extend(stitch_edges)

        prev_hpolytopes, prev_offset = hpolytopes_k, offset

    raw_gcs = RawGCS(vertices=all_vertices, edges=all_edges, vertex_names=all_names)
    print(f"    [AugmentedGCSPlanner] partition_by_interval: {len(boundaries) - 1} interval(s), "
          f"{len(all_vertices)} total free cells, {len(all_edges)} total edges (incl. stitching)")
    return raw_gcs, partitions


def _inject_point_vertex_multi(
    point_xyt: np.ndarray, raw_gcs, partitions: List[_IntervalPartition], tol: float = 1e-9,
) -> int:
    """`_inject_point_vertex` for a graph built per interval: uses the partition that covers the point's time."""
    from gcs.core.graph import HPolytope
    from gcs.geometry.partition import find_containing_sets

    existing_idx = find_containing_sets(point_xyt, raw_gcs, first_only=True)
    if existing_idx is not None:
        return existing_idx

    t = float(point_xyt[2])
    part = next((p for p in partitions if p.t_lo - tol <= t <= p.t_hi + tol), None)
    if part is None:
        raise ValueError(
            f"point {tuple(point_xyt)} at t={t} falls outside every partitioned interval "
            f"({[(p.t_lo, p.t_hi) for p in partitions]})"
        )

    margins = part.f_all - part.H_all @ point_xyt
    sign_vec = np.where(margins >= -tol, 1.0, -1.0)
    new_vertex = HPolytope(A=part.H_all * sign_vec[:, None], b=part.f_all * sign_vec)
    new_idx = raw_gcs.add_vertex(new_vertex, name=f"injected_{len(raw_gcs.vertices)}")

    n_new_edges = 0
    best_diff_count = None
    best_diff_local_j = None
    best_diff_rows = None
    best_active_count = None
    for local_j in range(part.merged.shape[1]):
        col = part.merged[:, local_j]
        active = np.abs(col) > tol
        active_count = int(active.sum())
        diff_rows = np.flatnonzero(active)[sign_vec[active] != col[active]]
        diff_count = int(diff_rows.size)
        # diff_count == 0: the point lies in this cell; cells without active rows are skipped
        contained = diff_count == 0 and active_count > 0
        if contained or diff_count == 1:
            global_j = part.vertex_offset + local_j
            raw_gcs.add_edge(new_idx, global_j)
            raw_gcs.add_edge(global_j, new_idx)
            n_new_edges += 1
        if best_diff_count is None or diff_count < best_diff_count:
            best_diff_count, best_diff_local_j, best_diff_rows, best_active_count = diff_count, local_j, diff_rows, active_count

    print(f"    [AugmentedGCSPlanner] injected free cell for point {tuple(point_xyt)} "
          f"(interval t=[{part.t_lo:.2f},{part.t_hi:.2f}]): vertex {new_idx}, {n_new_edges} adjacency edges")
    if n_new_edges == 0:
        # diagnostic: closest cell and the rows that disagree
        if best_diff_local_j is not None:
            rows_desc = [tuple(part.H_all[r]) + (part.f_all[r],) for r in (best_diff_rows if best_diff_rows is not None else [])]
            print(f"    [AugmentedGCSPlanner] WARNING: injected vertex {new_idx} has NO edges to "
                  f"the rest of the graph -- it will be unreachable even though it's geometrically free. "
                  f"Closest existing free cell (local column {best_diff_local_j}, {best_active_count} of "
                  f"its own rows active) differs by {best_diff_count} row(s) (need 1 for adjacency, or 0 "
                  f"WITH active rows > 0 for containment): disagreeing [ax, ay, at, c] rows = {rows_desc}")
        else:
            print(f"    [AugmentedGCSPlanner] WARNING: injected vertex {new_idx} has NO edges to "
                  f"the rest of the graph -- it will be unreachable even though it's geometrically free "
                  f"(no other free cells exist in this interval to compare against).")
    return new_idx


def _copy_raw_gcs(raw_gcs):
    """Deep copy of `raw_gcs` (own `A`, `b` per vertex), so injections into a reused graph do not affect other copies.
    Vertex order is preserved."""
    from gcs.core.graph import HPolytope, RawGCS

    vertices = []
    for v in raw_gcs.vertices:
        hp = v.set if hasattr(v, "set") else v
        vertices.append(HPolytope(A=hp.A.copy(), b=hp.b.copy()))
    edges = [(e.u, e.v) for e in raw_gcs.edges]
    names = [f"copy_{i}" for i in range(len(vertices))]
    return RawGCS(vertices=vertices, edges=edges, vertex_names=names)


def _configure_solver(options, solver_kwargs: dict) -> None:
    """Selects MOSEK (`solver_kwargs["solver"]`, default "mosek") and falls back to Drake's default solver if MOSEK is
    not licensed. `None` uses Drake's default."""
    from pydrake.solvers import MosekSolver, SolverOptions

    solver_name = solver_kwargs.get("solver", "mosek")
    if solver_name is None:
        return
    if solver_name != "mosek":
        raise ValueError(f"Unknown solver {solver_name!r} -- expected 'mosek' or None (Drake's own default).")

    mosek_solver = MosekSolver()
    if not mosek_solver.enabled():
        print(
            "    [AugmentedGCSPlanner] solver='mosek' (default) requested, but no MOSEK "
            "license was found (MosekSolver().enabled() is False) -- falling back to "
            "Drake's own default solver for this run. Pass solver_kwargs['solver']=None "
            "explicitly to silence this message."
        )
        return

    options.solver = mosek_solver
    solver_options = SolverOptions()
    solver_options.SetOption(MosekSolver.id(), "MSK_DPAR_INTPNT_CO_TOL_REL_GAP", 1e-3)
    options.solver_options = solver_options


def _box_constraints_xyt(lower_xy: np.ndarray, upper_xy: np.ndarray, t_lo: float, t_hi: float) -> np.ndarray:
    """`[ax, ay, at, c]` rows of an axis-aligned box in (x, y), constant over `[t_lo, t_hi]`."""
    return np.array([
        [1.0, 0.0, 0.0, upper_xy[0]],
        [-1.0, 0.0, 0.0, -lower_xy[0]],
        [0.0, 1.0, 0.0, upper_xy[1]],
        [0.0, -1.0, 0.0, -lower_xy[1]],
        [0.0, 0.0, -1.0, -t_lo],
        [0.0, 0.0, 1.0, t_hi],
    ])


def _inject_region_vertex(raw_gcs, region_A: np.ndarray, region_b: np.ndarray) -> int:
    """Injects a full-dimensional region (e.g. a key box) as a vertex and connects it to every cell it overlaps with
    positive volume."""
    from gcs.core.graph import HPolytope

    new_vertex = HPolytope(A=region_A, b=region_b)
    new_idx = raw_gcs.add_vertex(new_vertex, name=f"region_{len(raw_gcs.vertices)}")

    n_new_edges = 0
    for j, vertex in enumerate(raw_gcs.vertices):
        if j == new_idx:
            continue
        hpolytope = vertex.set if hasattr(vertex, "set") else vertex
        A2 = np.vstack([region_A, hpolytope.A])
        b2 = np.concatenate([region_b, hpolytope.b])
        if geometry.chebyshev_center(A2, b2) is not None:
            raw_gcs.add_edge(new_idx, j)
            raw_gcs.add_edge(j, new_idx)
            n_new_edges += 1

    print(f"    [AugmentedGCSPlanner] injected region vertex {new_idx}: {n_new_edges} adjacency edges")
    return new_idx


def _inject_point_vertex_scoped(
    point_xyt: np.ndarray, raw_gcs, partitions: List[_IntervalPartition], tol: float = 1e-9,
) -> int:
    """Like `_inject_point_vertex_multi` but always builds a new vertex, so that in a layered graph the point is never
    attached to a coincident cell of the wrong layer."""
    from gcs.core.graph import HPolytope

    t = float(point_xyt[2])
    part = next((p for p in partitions if p.t_lo - tol <= t <= p.t_hi + tol), None)
    if part is None:
        raise ValueError(
            f"point {tuple(point_xyt)} at t={t} falls outside every partitioned interval "
            f"({[(p.t_lo, p.t_hi) for p in partitions]})"
        )

    margins = part.f_all - part.H_all @ point_xyt
    sign_vec = np.where(margins >= -tol, 1.0, -1.0)
    new_vertex = HPolytope(A=part.H_all * sign_vec[:, None], b=part.f_all * sign_vec)
    new_idx = raw_gcs.add_vertex(new_vertex, name=f"injected_{len(raw_gcs.vertices)}")

    n_new_edges = 0
    best_diff_count = None
    best_diff_local_j = None
    best_diff_rows = None
    best_active_count = None
    for local_j in range(part.merged.shape[1]):
        col = part.merged[:, local_j]
        active = np.abs(col) > tol
        active_count = int(active.sum())
        diff_rows = np.flatnonzero(active)[sign_vec[active] != col[active]]
        diff_count = int(diff_rows.size)
        # diff_count == 0: the point lies in this cell; cells without active rows are skipped
        contained = diff_count == 0 and active_count > 0
        if contained or diff_count == 1:
            global_j = part.vertex_offset + local_j
            raw_gcs.add_edge(new_idx, global_j)
            raw_gcs.add_edge(global_j, new_idx)
            n_new_edges += 1
        if best_diff_count is None or diff_count < best_diff_count:
            best_diff_count, best_diff_local_j, best_diff_rows, best_active_count = diff_count, local_j, diff_rows, active_count

    print(f"    [AugmentedGCSPlanner] injected free cell for point {tuple(point_xyt)} "
          f"(interval t=[{part.t_lo:.2f},{part.t_hi:.2f}]): vertex {new_idx}, {n_new_edges} adjacency edges")
    if n_new_edges == 0:
        # diagnostic: closest cell and the rows that disagree
        if best_diff_local_j is not None:
            rows_desc = [tuple(part.H_all[r]) + (part.f_all[r],) for r in (best_diff_rows if best_diff_rows is not None else [])]
            print(f"    [AugmentedGCSPlanner] WARNING: injected vertex {new_idx} has NO edges to "
                  f"the rest of the graph -- it will be unreachable even though it's geometrically free. "
                  f"Closest existing free cell (local column {best_diff_local_j}, {best_active_count} of "
                  f"its own rows active) differs by {best_diff_count} row(s) (need 1 for adjacency, or 0 "
                  f"WITH active rows > 0 for containment): disagreeing [ax, ay, at, c] rows = {rows_desc}")
        else:
            print(f"    [AugmentedGCSPlanner] WARNING: injected vertex {new_idx} has NO edges to "
                  f"the rest of the graph -- it will be unreachable even though it's geometrically free "
                  f"(no other free cells exist in this interval to compare against).")
    return new_idx


def build_key_door_raw_gcs(
    field_bounds: Sequence[float],
    t_horizon: float,
    obstacle_slabs: List[SpacetimeSlab],
    door_slab: SpacetimeSlab,
    key_lower: Optional[np.ndarray] = None,
    key_upper: Optional[np.ndarray] = None,
    method: str = "gurobi",
    max_solutions: int = 2000,
    use_reference_leaves_to_gcs: bool = False,
    key_regions: Optional[List[SpacetimeSlab]] = None,
    merge_level: int = 1,
) -> Tuple[object, List[_IntervalPartition], List[_IntervalPartition], List[int], List[int]]:
    """Two-layer free-space graph for one key and one door: a locked layer (door as obstacle) and an unlocked layer,
    joined by one directed edge per key region, injected into both layers (as in augmented-gcs).

    The key is either the box `key_lower`/`key_upper` over the whole horizon or `key_regions`, one slab per interval
    (inner key certificate). Returns `(raw_gcs, locked_partitions, unlocked_partitions, key_idx_locked,
    key_idx_unlocked)`. Inject the start into the locked layer.
    """
    from gcs.core.graph import RawGCS

    if key_regions is None:
        if key_lower is None or key_upper is None:
            raise ValueError("build_key_door_raw_gcs needs either key_regions, or both key_lower and key_upper.")
        key_constraints = _box_constraints_xyt(key_lower, key_upper, 0.0, t_horizon)
        key_region_pairs = [(key_constraints[:, :3], key_constraints[:, 3])]
    else:
        key_region_pairs = [(s.constraints[:, :3], s.constraints[:, 3]) for s in key_regions]

    locked_raw_gcs, locked_partitions = build_partitioned_raw_gcs(
        field_bounds, t_horizon, obstacle_slabs + [door_slab], method, max_solutions, use_reference_leaves_to_gcs,
        merge_level,
    )
    unlocked_raw_gcs, unlocked_partitions = build_partitioned_raw_gcs(
        field_bounds, t_horizon, obstacle_slabs, method, max_solutions, use_reference_leaves_to_gcs,
        merge_level,
    )

    key_idx_locked = [_inject_region_vertex(locked_raw_gcs, A, b) for A, b in key_region_pairs]
    key_idx_unlocked = [_inject_region_vertex(unlocked_raw_gcs, A, b) for A, b in key_region_pairs]

    # merge both layers into one graph and add one-way key transitions
    locked_hpolytopes = [v.set if hasattr(v, "set") else v for v in locked_raw_gcs.vertices]
    unlocked_hpolytopes = [v.set if hasattr(v, "set") else v for v in unlocked_raw_gcs.vertices]
    unlocked_offset = len(locked_hpolytopes)

    all_vertices = list(locked_hpolytopes) + list(unlocked_hpolytopes)
    all_names = (
        [f"locked_{i}" for i in range(len(locked_hpolytopes))]
        + [f"unlocked_{i}" for i in range(len(unlocked_hpolytopes))]
    )
    all_edges = [(e.u, e.v) for e in locked_raw_gcs.edges]
    all_edges += [(unlocked_offset + e.u, unlocked_offset + e.v) for e in unlocked_raw_gcs.edges]
    key_idx_unlocked_combined = [unlocked_offset + idx for idx in key_idx_unlocked]
    for locked_idx, unlocked_idx in zip(key_idx_locked, key_idx_unlocked_combined):
        all_edges.append((locked_idx, unlocked_idx))

    for partition in unlocked_partitions:
        partition.vertex_offset += unlocked_offset

    raw_gcs = RawGCS(vertices=all_vertices, edges=all_edges, vertex_names=all_names)
    print(f"    [AugmentedGCSPlanner] key-door graph: {len(locked_hpolytopes)} locked cells + "
          f"{len(unlocked_hpolytopes)} unlocked cells + {len(key_region_pairs)} key region(s) per layer, "
          f"{len(all_edges)} edges total (incl. {len(key_region_pairs)} key transition(s))")
    return raw_gcs, locked_partitions, unlocked_partitions, key_idx_locked, key_idx_unlocked_combined


def build_two_key_door_raw_gcs(
    field_bounds: Sequence[float],
    t_horizon: float,
    obstacle_slabs: List[SpacetimeSlab],
    door_a_slab: SpacetimeSlab,
    door_b_slab: SpacetimeSlab,
    key_a_regions: List[SpacetimeSlab],
    key_b_regions: List[SpacetimeSlab],
    method: str = "gurobi",
    max_solutions: int = 2000,
    use_reference_leaves_to_gcs: bool = False,
    merge_level: int = 1,
) -> Tuple[object, Dict[int, List[_IntervalPartition]]]:
    """Free-space graph for two keys and two doors: four layers, one per key state (have key 1?, have key 2?),
    encoded as a bit mask (bit 0 = have key 1, bit 1 = have key 2). Each layer has the doors that are still locked as
    obstacles; key 1 leads from states 0 -> 1 and 2 -> 3, key 2 from 0 -> 2 and 1 -> 3. Tracking which key was
    collected (not how many) keeps a key from counting twice.

    Returns `(raw_gcs, partitions_by_state)`. Inject the start into state 0, the goal into state 3.
    """
    from gcs.core.graph import RawGCS

    state_obstacles = {
        0: list(obstacle_slabs) + [door_a_slab, door_b_slab],
        1: list(obstacle_slabs) + [door_b_slab],
        2: list(obstacle_slabs) + [door_a_slab],
        3: list(obstacle_slabs),
    }
    state_raw_gcs = {}
    state_partitions: Dict[int, List[_IntervalPartition]] = {}
    for state in (0, 1, 2, 3):
        print(f"    [AugmentedGCSPlanner] (two-key-door) building state {state:02b} "
              f"({len(state_obstacles[state])} obstacle slab(s))...")
        state_raw_gcs[state], state_partitions[state] = build_partitioned_raw_gcs(
            field_bounds, t_horizon, state_obstacles[state], method, max_solutions, use_reference_leaves_to_gcs,
            merge_level,
        )

    key_a_pairs = [(s.constraints[:, :3], s.constraints[:, 3]) for s in key_a_regions]
    key_b_pairs = [(s.constraints[:, :3], s.constraints[:, 3]) for s in key_b_regions]

    # inject the key regions into both layers of each transition (local indices, made global below)
    transitions = [(0, 1, key_a_pairs), (0, 2, key_b_pairs), (1, 3, key_b_pairs), (2, 3, key_a_pairs)]
    local_key_edges: List[Tuple[int, int, int, int]] = []
    for from_state, to_state, pairs in transitions:
        for A, b in pairs:
            idx_from = _inject_region_vertex(state_raw_gcs[from_state], A, b)
            idx_to = _inject_region_vertex(state_raw_gcs[to_state], A, b)
            local_key_edges.append((from_state, idx_from, to_state, idx_to))

    all_vertices: List = []
    all_names: List[str] = []
    all_edges: List[Tuple[int, int]] = []
    offsets: Dict[int, int] = {}
    for state in (0, 1, 2, 3):
        rg = state_raw_gcs[state]
        offset = len(all_vertices)
        offsets[state] = offset
        hpolytopes = [v.set if hasattr(v, "set") else v for v in rg.vertices]
        all_vertices.extend(hpolytopes)
        all_names.extend([f"s{state:02b}_{i}" for i in range(len(hpolytopes))])
        all_edges += [(offset + e.u, offset + e.v) for e in rg.edges]
        for partition in state_partitions[state]:
            partition.vertex_offset += offset

    n_key_transitions = 0
    for from_state, idx_from, to_state, idx_to in local_key_edges:
        all_edges.append((offsets[from_state] + idx_from, offsets[to_state] + idx_to))
        n_key_transitions += 1

    raw_gcs = RawGCS(vertices=all_vertices, edges=all_edges, vertex_names=all_names)
    cell_counts = ", ".join(f"{state:02b}={len(state_raw_gcs[state].vertices)}" for state in (0, 1, 2, 3))
    print(f"    [AugmentedGCSPlanner] two-key-door graph: cells per state ({cell_counts}), "
          f"{len(all_edges)} edges total (incl. {n_key_transitions} key transition(s))")
    return raw_gcs, state_partitions


@dataclass
class PlannedTrajectory:
    """A robot trajectory: positions sampled at `times`."""

    times: np.ndarray  # (M,)
    positions: np.ndarray  # (M, 2)
    is_placeholder: bool = False


class SpacetimeGCSPlanner(ABC):
    """Common interface for anything that can plan a robot trajectory through
    a field containing spacetime obstacles."""

    @abstractmethod
    def plan(
        self,
        start: np.ndarray,
        goal: np.ndarray,
        field_bounds: Sequence[float],
        spacetime_obstacles: List[SpacetimeSlab],
        t_horizon: float,
    ) -> PlannedTrajectory:
        """Plan a start -> goal trajectory over `[0, t_horizon]` that avoids
        every slab in `spacetime_obstacles` for the slab's own `[t_start,
        t_end]` window. `field_bounds` is `(xmin, xmax, ymin, ymax)`.
        """
        raise NotImplementedError


class AugmentedGCSPlanner(SpacetimeGCSPlanner):
    """Spacetime GCS planner through augmented-gcs.

    `solver_kwargs` (all optional):
        cell_method: "gurobi" (default) or "reverse_search" (only for tiny problems).
        max_solutions: cap on the Gurobi solution pool (default 2000).
        use_reference_leaves_to_gcs: use augmented-gcs's `leaves_to_gcs` with H-rep minimization (default False).
        solver: "mosek" (default) or None (Drake's default).
        merge_level: 0, 1 or 2 (default), see `build_partitioned_raw_gcs`.
        order, speed_limit, continuity: passed to `STBezierGCS` (defaults 3, 5.0, 1).
        convex_relaxation, max_rounded_paths: passed to `GraphOfConvexSetsOptions`.
        samples_per_segment: samples per segment of the output trajectory (default 50).
        terminal: "free_arrival" (default), "candidate_times" or "fixed_time", see the module docstring.
        time_cost_weight, path_length_weight: weights of arrival time and path length (default 1.0 each).
        partition_by_interval: build the free space per interval (default True).
        precomputed_graph: `(raw_gcs, partitions)` from `build_partitioned_raw_gcs`, reused via a copy.
    """

    def __init__(self, **solver_kwargs) -> None:
        self.solver_kwargs = solver_kwargs

    def _terminal_mode(self) -> str:
        """`solver_kwargs["terminal"]`: "free_arrival" (default, open loop), "candidate_times" (former open-loop
        default) or "fixed_time" (recursive)."""
        mode = self.solver_kwargs.get("terminal", "free_arrival")
        if mode not in ("free_arrival", "candidate_times", "fixed_time"):
            raise ValueError(f"terminal must be 'free_arrival', 'candidate_times' or 'fixed_time', got {mode!r}")
        return mode

    def plan(self, start, goal, field_bounds, spacetime_obstacles, t_horizon) -> PlannedTrajectory:
        try:
            from gcs.core.graph import HPolytope
            from gcs.geometry.partition import enumerate_cells, find_containing_sets, leaves_to_gcs, merge_leaves
            from gcs.solvers.spacetime_gcs import STBezierGCS
            from pydrake.geometry.optimization import GraphOfConvexSetsOptions
        except ImportError as exc:
            raise ImportError(
                "augmented-gcs (and/or its `drake`/`networkx` dependencies) is not "
                "installed in this environment. See README.md: "
                "pip install -e ~/repos/augmented-gcs"
            ) from exc


        # cheap check before the cell enumeration: the start must not lie in a slab
        start_xyt = np.array([start[0], start[1], 0.0])
        blocking = find_blocking_slabs(start_xyt, spacetime_obstacles)
        if blocking:
            b = blocking[0]
            raise RuntimeError(
                f"Start {tuple(start)} at t=0 is directly inside {len(blocking)} "
                f"obstacle slab(s) -- e.g. mode={b.mode!r}, interval={b.interval_index}, "
                f"t=[{b.t_start:.3f}, {b.t_end:.3f}]. This means t=0 is >= that "
                "slab's t_start, which should never happen for scenario.tau_grid "
                "starting at tau_1 > 0 -- check ScenarioConfig.tau_grid / "
                "spacetime_obstacle.assemble_union's interval indexing before "
                "re-running the (slow) free-space decomposition."
            )

        # necessary condition: the straight line must be coverable within T at the speed limit
        speed_limit = self.solver_kwargs.get("speed_limit", 5.0)
        d_straight = float(np.linalg.norm(np.asarray(goal) - np.asarray(start)))
        t_min_feasible = d_straight / speed_limit
        if t_min_feasible > t_horizon:
            raise RuntimeError(
                f"Infeasible before even considering obstacles: straight-line distance "
                f"{d_straight:.3f} from {tuple(start)} to {tuple(goal)} needs at least "
                f"{t_min_feasible:.3f}s at speed_limit={speed_limit}, but t_horizon is only "
                f"{t_horizon:.3f}s. Raise t_horizon, raise speed_limit, or move start/goal "
                f"closer together."
            )
        print(f"    [AugmentedGCSPlanner] feasibility floor: straight-line distance {d_straight:.2f} "
              f"needs >= {t_min_feasible:.2f}s at speed_limit={speed_limit} (horizon {t_horizon:.2f}s, "
              f"{100 * (1 - t_min_feasible / t_horizon):.1f}% slack even before any detour)")

        method = self.solver_kwargs.get("cell_method", "gurobi")
        # far below augmented-gcs's default (20000): every cell has objective 0, so Gurobi cannot prune
        max_solutions = self.solver_kwargs.get("max_solutions", 2000)
        use_reference_leaves_to_gcs = self.solver_kwargs.get("use_reference_leaves_to_gcs", False)
        merge_level = self.solver_kwargs.get("merge_level", 2)
        start_xyt = np.array([start[0], start[1], 0.0])
        partitions: Optional[List[_IntervalPartition]] = None

        precomputed_graph = self.solver_kwargs.get("precomputed_graph")
        if precomputed_graph is not None:
            # reuse a graph built earlier (copied, so injections do not leak)
            base_raw_gcs, partitions = precomputed_graph
            if partitions is None:
                raise ValueError(
                    "precomputed_graph must come with a partitioned graph's own "
                    "`partitions` list (e.g. from build_partitioned_raw_gcs) -- "
                    "a precomputed flat/global graph isn't supported yet."
                )
            raw_gcs = _copy_raw_gcs(base_raw_gcs)
            print(f"    [AugmentedGCSPlanner] reusing precomputed free-space graph: "
                  f"{len(raw_gcs.vertices)} cells, {len(raw_gcs.edges)} edges")
        elif self.solver_kwargs.get("partition_by_interval", True):
            raw_gcs, partitions = build_partitioned_raw_gcs(
                field_bounds, t_horizon, spacetime_obstacles, method, max_solutions, use_reference_leaves_to_gcs,
                merge_level,
            )
        else:
            xmin, xmax, ymin, ymax = field_bounds
            domain = HPolytope.make_box([xmin, ymin, 0.0], [xmax, ymax, t_horizon])
            obstacles = [
                HPolytope(slab.constraints[:, :3].copy(), slab.constraints[:, 3].copy())
                for slab in spacetime_obstacles
            ]

            n_hyperplanes = sum(o.A.shape[0] for o in obstacles)
            print(
                f"    [AugmentedGCSPlanner] enumerate_cells: {len(obstacles)} obstacle slabs, "
                f"{n_hyperplanes} hyperplanes, method={method!r}, max_solutions={max_solutions}. "
                + (
                    "augmented-gcs sets Gurobi's OutputFlag=0, so expect ZERO console output "
                    "until this finishes (or errors) -- silence here does not mean it's stuck."
                    if method == "gurobi"
                    else "reverse_search: passing verbose=True so it prints its own AllAdj/ParentSearch timing counters as it goes."
                )
            )
            start_time = time.time()
            leaves, H_all, f_all, obstacle_row_indices = enumerate_cells(
                domain, obstacles, method=method, max_solutions=max_solutions,
                verbose=(method == "reverse_search"),
            )
            print(f"    [AugmentedGCSPlanner] enumerate_cells finished in {time.time() - start_time:.1f}s, {leaves.shape[1]} cells found")
            merge_kwargs = {"merge_level": merge_level}
            if merge_level == 2:
                merge_kwargs["H_all"] = H_all
                merge_kwargs["f_all"] = f_all
            merged = merge_leaves(leaves, obstacle_row_indices, **merge_kwargs)
            print(f"    [AugmentedGCSPlanner] merge_leaves (level {merge_level}): {merged.shape[1]} free cells remain")

            # diagnostic: was the start's cell missed by enumerate_cells or removed by merge_leaves?
            start_margins = f_all - H_all @ start_xyt
            start_sign = np.where(start_margins >= -1e-7, 1.0, -1.0)

            def _sign_matches(column: np.ndarray, sign_vec: np.ndarray, tol: float = 1e-9) -> bool:
                active = np.abs(column) > tol
                return bool(np.all(column[active] == sign_vec[active]))

            found_in_raw = any(_sign_matches(leaves[:, j], start_sign) for j in range(leaves.shape[1]))
            found_in_merged = any(_sign_matches(merged[:, j], start_sign) for j in range(merged.shape[1]))
            min_start_margin = float(np.min(start_margins))
            print(
                f"    [AugmentedGCSPlanner] diagnostic: start's true sign vector found in raw "
                f"enumerate_cells output: {found_in_raw}; in merged output: {found_in_merged}; "
                f"min margin over all {len(start_margins)} hyperplanes: {min_start_margin:.6g} "
                f"(negative/near-zero would mean start is ON or OUTSIDE some hyperplane boundary)"
            )

            if merged.shape[1] == 0:
                raise RuntimeError(
                    "Free-space decomposition is empty: the spacetime obstacles cover "
                    "the entire field_bounds x [0, t_horizon] domain."
                )
            print(f"    [AugmentedGCSPlanner] leaves_to_gcs: building graph over {merged.shape[1]} free cells "
                  f"(O(n^2) edge search, ~{merged.shape[1] * (merged.shape[1] - 1) // 2} pairs)...")
            start_time = time.time()
            if use_reference_leaves_to_gcs:
                raw_gcs = leaves_to_gcs(merged, H_all, f_all)
            else:
                raw_gcs = _leaves_to_gcs_no_minimize(merged, H_all, f_all)
            print(f"    [AugmentedGCSPlanner] leaves_to_gcs finished in {time.time() - start_time:.1f}s: "
                  f"{len(raw_gcs.vertices)} vertices, {len(raw_gcs.edges)} edges")

        if partitions is not None:
            source_cell_idx = _inject_point_vertex_multi(start_xyt, raw_gcs, partitions)
        else:
            source_cell_idx = _inject_point_vertex(start_xyt, raw_gcs, H_all, f_all, merged)
        # start and goal enter as degenerate point vertices, see _add_fixed_point_vertex
        source_idx = _add_fixed_point_vertex(raw_gcs, start_xyt, source_cell_idx)
        print(f"    [AugmentedGCSPlanner] start is in cell {source_cell_idx}, "
              f"pinned as point-vertex {source_idx}")

        terminal = self._terminal_mode()
        candidate_targets = None  # candidate_times: [(arrival time, vertex, label)]; otherwise None
        target_idx = chain_idx = None
        if terminal == "free_arrival":
            # free arrival: one target vertex {goal} x [0, T], one solve
            goal_xy = np.asarray(goal[:2], dtype=float)
            if partitions is not None:
                inject = lambda p: _inject_point_vertex_multi(p, raw_gcs, partitions)  # noqa: E731
            else:
                inject = lambda p: _inject_point_vertex(p, raw_gcs, H_all, f_all, merged)  # noqa: E731
            _inject_goal_points(goal_xy, _goal_injection_times(t_horizon, _time_boundaries(spacetime_obstacles, t_horizon)),
                                spacetime_obstacles, [inject])
            target_idx = _add_goal_segment_target(raw_gcs, goal_xy, t_horizon, exclude=[source_idx])
        elif terminal == "fixed_time":
            # fixed final time T, free arrival time t_a: target chain, one solve
            goal_xy = np.asarray(goal[:2], dtype=float)
            goal_end_xyt = np.array([goal_xy[0], goal_xy[1], float(t_horizon)])
            blocking_end = find_blocking_slabs(goal_end_xyt, spacetime_obstacles)
            if blocking_end:
                b = blocking_end[0]
                raise RuntimeError(
                    f"The goal {tuple(goal_xy)} is inside {len(blocking_end)} obstacle slab(s) at the end of the horizon "
                    f"(t = {t_horizon:g}; e.g. mode={b.mode!r}, interval={b.interval_index}): with a fixed final time the robot "
                    "must be able to stand on the goal at T."
                )
            # make sure a free cell containing (goal, T) exists in the graph (enumerate_cells samples, it may miss it)
            if partitions is not None:
                _inject_point_vertex_multi(goal_end_xyt, raw_gcs, partitions)
            else:
                _inject_point_vertex(goal_end_xyt, raw_gcs, H_all, f_all, merged)
            target_idx, chain_idx = _add_target_chain(raw_gcs, goal_xy, t_horizon, _time_boundaries(spacetime_obstacles, t_horizon))
            print(f"    [AugmentedGCSPlanner] terminal vertex {target_idx} ({len(raw_gcs.vertices)} total vertices after "
                  f"injection); the robot reaches the goal at a free time t_a <= T and stays there until T")
        else:
            # candidate arrival times, ascending; the earliest feasible wins
            candidate_targets = []
            for t_candidate in _candidate_goal_times(self.solver_kwargs, t_horizon, t_min_feasible):
                goal_xyt = np.array([goal[0], goal[1], t_candidate])
                if partitions is not None:
                    target_cell_idx = _inject_point_vertex_multi(goal_xyt, raw_gcs, partitions)
                else:
                    target_cell_idx = _inject_point_vertex(goal_xyt, raw_gcs, H_all, f_all, merged)
                if target_cell_idx == source_cell_idx:
                    # start and goal share a cell: split it
                    _, target_cell_idx = _split_cell_by_points(raw_gcs, source_cell_idx, start_xyt, goal_xyt)
                    print(f"    [AugmentedGCSPlanner] start and goal (candidate t={t_candidate:.2f}) shared "
                          f"cell {source_cell_idx} -- split into cell {source_cell_idx} (start side) and "
                          f"cell {target_cell_idx} (goal side)")
                candidate_targets.append((t_candidate, _add_fixed_point_vertex(raw_gcs, goal_xyt, target_cell_idx),
                                          "goal cell"))
            print(f"    [AugmentedGCSPlanner] {len(candidate_targets)} goal-cell candidates ready "
                  f"({len(raw_gcs.vertices)} total vertices after injection)")

        # optional diagnostic plots of the free-space graph (free_space_debug.py)
        if self.solver_kwargs.get("debug_free_space_snapshots", False):
            from ..visualization.free_space_debug import debug_snapshot_times, render_free_space_snapshots
            debug_dir = self.solver_kwargs.get("debug_output_dir", "outputs/free_space_debug")
            debug_times = debug_snapshot_times(
                {0.0, t_horizon} | {s.t_start for s in spacetime_obstacles} | {s.t_end for s in spacetime_obstacles}
            )
            target_idx_set = {target_idx} if candidate_targets is None else {idx for _, idx, _ in candidate_targets}
            paths = render_free_space_snapshots(
                debug_dir, raw_gcs, spacetime_obstacles, field_bounds, start, goal, debug_times,
                source_idx=source_idx, target_indices=target_idx_set,
            )
            print(f"    [AugmentedGCSPlanner] wrote {len(paths)} free-space debug snapshots to {debug_dir}/")

        print("    [AugmentedGCSPlanner] building STBezierGCS (Drake GraphOfConvexSets)...")
        start_time = time.time()
        planner = _build_stbezier(
            STBezierGCS, raw_gcs, chain_idx,
            # free_arrival and fixed_time: cost = path length + t_a (fixed_time: waiting inside the target is free)
            pass_weights=(terminal == "free_arrival"),
            time_cost_weight=self.solver_kwargs.get("time_cost_weight", 1.0),
            path_length_weight=self.solver_kwargs.get("path_length_weight", 1.0),
            order=self.solver_kwargs.get("order", 3),
            speed_limit=self.solver_kwargs.get("speed_limit", 5.0),
            continuity=self.solver_kwargs.get("continuity", 1),
            # opt-in: uniform time progression within each segment (made the fork scene infeasible, off by default)
            equal_time_spacing=self.solver_kwargs.get("equal_time_spacing", False),
            # opt-in: soft penalty on uneven control-point spacing (off by default)
            energy_weight=self.solver_kwargs.get("energy_weight", 0.0),
            # rounding strategy of augmented-gcs (e.g. "dijkstra-flow") instead of Drake's randomized rounding
            rounding_strategy=self.solver_kwargs.get("rounding_strategy"),
            rounding_kwargs=self.solver_kwargs.get("rounding_kwargs"),
        )
        print(f"    [AugmentedGCSPlanner] STBezierGCS built in {time.time() - start_time:.1f}s")
        options = GraphOfConvexSetsOptions()
        _configure_solver(options, self.solver_kwargs)
        options.convex_relaxation = self.solver_kwargs.get("convex_relaxation", True)
        options.max_rounded_paths = self.solver_kwargs.get("max_rounded_paths", 10)


        # max_rounded_paths only keeps paths; the number of attempts is max_rounding_trials
        options.max_rounding_trials = self.solver_kwargs.get(
            "max_rounding_trials", options.max_rounded_paths
        )
        # preprocessing removes edges that cannot lie on a source-target path (much faster)
        options.preprocessing = self.solver_kwargs.get("preprocessing", True)
        options.rounding_seed = self.solver_kwargs.get("rounding_seed", options.rounding_seed)

        samples_per_segment = self.solver_kwargs.get("samples_per_segment", 50)
        if candidate_targets is not None:  # open loop: the path ends at the earliest feasible candidate arrival time
            trajectory, attempts = _solve_candidate_targets(
                planner, source_idx, candidate_targets, options, samples_per_segment)
            if trajectory is not None:
                return trajectory
            raise RuntimeError(
                f"No feasible spacetime path found from {tuple(start)} to {tuple(goal)} "
                f"over [0, {t_horizon}]. Tried goal-cell candidates at t = {attempts}."
            )
        print(f"    [AugmentedGCSPlanner] solving once: source {source_idx} -> terminal {target_idx} "
              f"({_end_description(terminal, t_horizon)}, arrival time free)...")
        start_time = time.time()
        solution = planner.solve(source_idx, target_idx, options=options)
        # is_feasible(), not result.is_success(): the latter can be True although every rounding
        # candidate failed
        found_path = solution.is_feasible()
        print(f"    [AugmentedGCSPlanner] solve finished in {time.time() - start_time:.1f}s: "
              f"success={found_path}")
        if found_path:
            samples = solution.sample_path(samples_per_segment=samples_per_segment)
            return PlannedTrajectory(times=samples[:, 2], positions=samples[:, :2], is_placeholder=False)

        raise RuntimeError(
            f"No feasible spacetime path found from {tuple(start)} to {tuple(goal)} "
            f"over [0, {t_horizon}] {_end_description(terminal, t_horizon)}."
        )

    def plan_key_door(
        self,
        start: np.ndarray,
        goal: np.ndarray,
        field_bounds: Sequence[float],
        obstacle_slabs: List[SpacetimeSlab],
        door_slab: SpacetimeSlab,
        key_lower: Optional[np.ndarray] = None,
        key_upper: Optional[np.ndarray] = None,
        t_horizon: float = 0.0,
        key_regions: Optional[List[SpacetimeSlab]] = None,
        key_uncertainty_slabs: Optional[List[SpacetimeSlab]] = None,
    ) -> PlannedTrajectory:
        """`plan()` with one key and one door: `door_slab` blocks the field until the robot has visited the key region,
        either the box `[key_lower, key_upper]` or the per-interval `key_regions` (see `build_key_door_raw_gcs`).
        `key_uncertainty_slabs` are only drawn in the debug plots. The goal must not overlap the door.
        `solver_kwargs["precomputed_key_door_graph"]` reuses an earlier `build_key_door_raw_gcs` result.
        """
        method = self.solver_kwargs.get("cell_method", "gurobi")
        max_solutions = self.solver_kwargs.get("max_solutions", 2000)
        use_reference_leaves_to_gcs = self.solver_kwargs.get("use_reference_leaves_to_gcs", False)
        merge_level = self.solver_kwargs.get("merge_level", 2)
        speed_limit = self.solver_kwargs.get("speed_limit", 5.0)

        start_xyt = np.array([start[0], start[1], 0.0])
        d_straight = float(np.linalg.norm(np.asarray(goal) - np.asarray(start)))
        t_min_feasible = d_straight / speed_limit
        # lower bound on the arrival time; the detour through the key can only take longer
        print(f"    [AugmentedGCSPlanner] (key-door) feasibility floor: straight-line distance "
              f"{d_straight:.2f} needs >= {t_min_feasible:.2f}s at speed_limit={speed_limit}")

        precomputed = self.solver_kwargs.get("precomputed_key_door_graph")
        if precomputed is not None:
            base_raw_gcs, locked_partitions, unlocked_partitions, key_idx_locked, key_idx_unlocked = precomputed
            raw_gcs = _copy_raw_gcs(base_raw_gcs)
            print(f"    [AugmentedGCSPlanner] (key-door) reusing precomputed graph: "
                  f"{len(raw_gcs.vertices)} cells, {len(raw_gcs.edges)} edges")
        else:
            raw_gcs, locked_partitions, unlocked_partitions, key_idx_locked, key_idx_unlocked = build_key_door_raw_gcs(
                field_bounds, t_horizon, obstacle_slabs, door_slab, key_lower, key_upper,
                method, max_solutions, use_reference_leaves_to_gcs, key_regions=key_regions,
                merge_level=merge_level,
            )

        source_cell_idx = _inject_point_vertex_scoped(start_xyt, raw_gcs, locked_partitions)
        source_idx = _add_fixed_point_vertex(raw_gcs, start_xyt, source_cell_idx)
        print(f"    [AugmentedGCSPlanner] (key-door) start pinned as point-vertex {source_idx} (locked layer)")

        terminal = self._terminal_mode()
        candidate_targets = None  # candidate_times: [(arrival time, vertex, label)]; otherwise None
        target_idx = chain_idx = None
        if terminal == "free_arrival":
            # free arrival: one target vertex, entered from both layers
            goal_xy = np.asarray(goal[:2], dtype=float)
            times = _goal_injection_times(t_horizon, _time_boundaries(list(obstacle_slabs) + [door_slab], t_horizon))
            _inject_goal_points(goal_xy, times, list(obstacle_slabs) + [door_slab],
                                [lambda p: _inject_point_vertex_scoped(p, raw_gcs, locked_partitions)])
            _inject_goal_points(goal_xy, times, obstacle_slabs,
                                [lambda p: _inject_point_vertex_scoped(p, raw_gcs, unlocked_partitions)])
            target_idx = _add_goal_segment_target(raw_gcs, goal_xy, t_horizon, exclude=[source_idx])
        elif terminal == "fixed_time":
            # fixed final time: one target chain shared by both layers
            goal_xy = np.asarray(goal[:2], dtype=float)
            _assert_target_clear_of_doors(goal_xy, [door_slab], t_horizon)
            goal_end_xyt = np.array([goal_xy[0], goal_xy[1], float(t_horizon)])
            if find_blocking_slabs(goal_end_xyt, obstacle_slabs):
                raise RuntimeError(f"The goal {tuple(goal_xy)} is inside an obstacle slab at the end of the horizon "
                                   f"(t = {t_horizon:g}): with a fixed final time the robot must be able to stand on it at T.")
            _inject_point_vertex_scoped(goal_end_xyt, raw_gcs, locked_partitions)
            _inject_point_vertex_scoped(goal_end_xyt, raw_gcs, unlocked_partitions)
            target_idx, chain_idx = _add_target_chain(
                raw_gcs, goal_xy, t_horizon, _time_boundaries(list(obstacle_slabs) + [door_slab], t_horizon))
            print(f"    [AugmentedGCSPlanner] (key-door) terminal vertex {target_idx} "
                  f"({len(raw_gcs.vertices)} total vertices after injection)")
        else:
            # candidate arrival times: goal cells of both layers merged into one target per time
            candidate_targets = []
            for t_candidate in _candidate_goal_times(self.solver_kwargs, t_horizon, t_min_feasible):
                goal_xyt = np.array([goal[0], goal[1], t_candidate])
                cell_locked = _inject_point_vertex_scoped(goal_xyt, raw_gcs, locked_partitions)
                cell_unlocked = _inject_point_vertex_scoped(goal_xyt, raw_gcs, unlocked_partitions)
                candidate_targets.append((t_candidate, _add_merged_point_vertex(raw_gcs, goal_xyt, [cell_locked, cell_unlocked]),
                                          "merged goal (locked + unlocked layer)"))
            print(f"    [AugmentedGCSPlanner] (key-door) {len(candidate_targets)} merged goal-cell candidates ready "
                  f"({len(raw_gcs.vertices)} total vertices after injection)")

        # optional diagnostic plots of the free-space graph (both layers in one view)
        if self.solver_kwargs.get("debug_free_space_snapshots", False):
            from ..visualization.free_space_debug import debug_snapshot_times, render_free_space_snapshots
            debug_dir = self.solver_kwargs.get("debug_output_dir", "outputs/free_space_debug")
            debug_slabs = list(obstacle_slabs) + [door_slab] + list(key_regions or []) + list(key_uncertainty_slabs or [])
            debug_times = debug_snapshot_times(
                {0.0, t_horizon} | {s.t_start for s in debug_slabs} | {s.t_end for s in debug_slabs}
            )
            target_idx_set = {target_idx} if candidate_targets is None else {idx for _, idx, _ in candidate_targets}
            paths = render_free_space_snapshots(
                debug_dir, raw_gcs, debug_slabs, field_bounds, start, goal, debug_times,
                source_idx=source_idx, target_indices=target_idx_set,
            )
            print(f"    [AugmentedGCSPlanner] (key-door) wrote {len(paths)} free-space debug snapshots to {debug_dir}/")

        try:
            from gcs.solvers.spacetime_gcs import STBezierGCS
            from pydrake.geometry.optimization import GraphOfConvexSetsOptions
        except ImportError as exc:
            raise ImportError(
                "augmented-gcs (and/or its drake dependency) is not installed in this environment."
            ) from exc

        print("    [AugmentedGCSPlanner] (key-door) building STBezierGCS (Drake GraphOfConvexSets)...")
        start_time = time.time()
        planner = _build_stbezier(
            STBezierGCS, raw_gcs, chain_idx,
            pass_weights=(terminal == "free_arrival"),
            time_cost_weight=self.solver_kwargs.get("time_cost_weight", 1.0),
            path_length_weight=self.solver_kwargs.get("path_length_weight", 1.0),
            order=self.solver_kwargs.get("order", 3),
            speed_limit=speed_limit,
            continuity=self.solver_kwargs.get("continuity", 1),
            rounding_strategy=self.solver_kwargs.get("rounding_strategy"),
            rounding_kwargs=self.solver_kwargs.get("rounding_kwargs"),
        )
        print(f"    [AugmentedGCSPlanner] (key-door) STBezierGCS built in {time.time() - start_time:.1f}s")
        options = GraphOfConvexSetsOptions()
        _configure_solver(options, self.solver_kwargs)
        options.convex_relaxation = self.solver_kwargs.get("convex_relaxation", True)
        options.max_rounded_paths = self.solver_kwargs.get("max_rounded_paths", 10)
        options.max_rounding_trials = self.solver_kwargs.get("max_rounding_trials", options.max_rounded_paths)
        options.preprocessing = self.solver_kwargs.get("preprocessing", True)

        samples_per_segment = self.solver_kwargs.get("samples_per_segment", 50)
        if candidate_targets is not None:  # open loop: the path ends at the earliest feasible candidate arrival time
            trajectory, attempts = _solve_candidate_targets(
                planner, source_idx, candidate_targets, options, samples_per_segment, tag="(key-door) ")
            if trajectory is not None:
                return trajectory
            raise RuntimeError(
                f"No feasible key-door spacetime path found from {tuple(start)} to {tuple(goal)} "
                f"over [0, {t_horizon}]. Tried merged goal-cell candidates at t = {attempts}."
            )
        print(f"    [AugmentedGCSPlanner] (key-door) solving once: source {source_idx} -> terminal {target_idx} "
              f"({_end_description(terminal, t_horizon)}, arrival time free)...")
        start_time = time.time()
        solution = planner.solve(source_idx, target_idx, options=options)
        # is_feasible(), see plan()
        found_path = solution.is_feasible()
        print(f"    [AugmentedGCSPlanner] (key-door) solve finished in {time.time() - start_time:.1f}s: "
              f"success={found_path}")
        if found_path:
            samples = solution.sample_path(samples_per_segment=samples_per_segment)
            return PlannedTrajectory(times=samples[:, 2], positions=samples[:, :2], is_placeholder=False)

        raise RuntimeError(
            f"No feasible key-door spacetime path found from {tuple(start)} to {tuple(goal)} "
            f"over [0, {t_horizon}] {_end_description(terminal, t_horizon)}."
        )

    def plan_two_key_door(
        self,
        start: np.ndarray,
        goal: np.ndarray,
        field_bounds: Sequence[float],
        obstacle_slabs: List[SpacetimeSlab],
        door_a_slab: SpacetimeSlab,
        door_b_slab: SpacetimeSlab,
        key_a_regions: List[SpacetimeSlab],
        key_b_regions: List[SpacetimeSlab],
        t_horizon: float,
    ) -> PlannedTrajectory:
        """`plan_key_door` with two keys and two doors over the four key states of `build_two_key_door_raw_gcs`. The
        goal must overlap neither door. `solver_kwargs["precomputed_two_key_door_graph"]` reuses an earlier graph.
        """
        method = self.solver_kwargs.get("cell_method", "gurobi")
        max_solutions = self.solver_kwargs.get("max_solutions", 2000)
        use_reference_leaves_to_gcs = self.solver_kwargs.get("use_reference_leaves_to_gcs", False)
        merge_level = self.solver_kwargs.get("merge_level", 2)
        speed_limit = self.solver_kwargs.get("speed_limit", 5.0)

        start_xyt = np.array([start[0], start[1], 0.0])
        d_straight = float(np.linalg.norm(np.asarray(goal) - np.asarray(start)))
        t_min_feasible = d_straight / speed_limit
        print(f"    [AugmentedGCSPlanner] (two-key-door) feasibility floor: straight-line distance "
              f"{d_straight:.2f} needs >= {t_min_feasible:.2f}s at speed_limit={speed_limit}")

        precomputed = self.solver_kwargs.get("precomputed_two_key_door_graph")
        if precomputed is not None:
            base_raw_gcs, state_partitions = precomputed
            raw_gcs = _copy_raw_gcs(base_raw_gcs)
            print(f"    [AugmentedGCSPlanner] (two-key-door) reusing precomputed graph: "
                  f"{len(raw_gcs.vertices)} cells, {len(raw_gcs.edges)} edges")
        else:
            raw_gcs, state_partitions = build_two_key_door_raw_gcs(
                field_bounds, t_horizon, obstacle_slabs, door_a_slab, door_b_slab, key_a_regions, key_b_regions,
                method, max_solutions, use_reference_leaves_to_gcs, merge_level,
            )

        source_cell_idx = _inject_point_vertex_scoped(start_xyt, raw_gcs, state_partitions[0])
        source_idx = _add_fixed_point_vertex(raw_gcs, start_xyt, source_cell_idx)
        print(f"    [AugmentedGCSPlanner] (two-key-door) start pinned as point-vertex {source_idx} "
              f"(state 00: neither key)")

        terminal = self._terminal_mode()
        candidate_targets = None  # candidate_times: [(arrival time, vertex, label)]; otherwise None
        target_idx = chain_idx = None
        if terminal == "free_arrival":
            # free arrival: one target vertex, entered from every key state
            goal_xy = np.asarray(goal[:2], dtype=float)
            doors = [door_a_slab, door_b_slab]
            times = _goal_injection_times(t_horizon, _time_boundaries(list(obstacle_slabs) + doors, t_horizon))
            for state in (0, 1, 2, 3):
                blocking = list(obstacle_slabs) + (doors if state != 3 else [])
                _inject_goal_points(goal_xy, times, blocking,
                                    [lambda p, s=state: _inject_point_vertex_scoped(p, raw_gcs, state_partitions[s])])
            target_idx = _add_goal_segment_target(raw_gcs, goal_xy, t_horizon, exclude=[source_idx])
        elif terminal == "fixed_time":
            # fixed final time: one target chain shared by all key states
            goal_xy = np.asarray(goal[:2], dtype=float)
            _assert_target_clear_of_doors(goal_xy, [door_a_slab, door_b_slab], t_horizon)
            goal_end_xyt = np.array([goal_xy[0], goal_xy[1], float(t_horizon)])
            if find_blocking_slabs(goal_end_xyt, obstacle_slabs):
                raise RuntimeError(f"The goal {tuple(goal_xy)} is inside an obstacle slab at the end of the horizon "
                                   f"(t = {t_horizon:g}): with a fixed final time the robot must be able to stand on it at T.")
            for state in (0, 1, 2, 3):
                _inject_point_vertex_scoped(goal_end_xyt, raw_gcs, state_partitions[state])
            target_idx, chain_idx = _add_target_chain(
                raw_gcs, goal_xy, t_horizon, _time_boundaries(list(obstacle_slabs) + [door_a_slab, door_b_slab], t_horizon))
            print(f"    [AugmentedGCSPlanner] (two-key-door) terminal vertex {target_idx} "
                  f"({len(raw_gcs.vertices)} total vertices after injection)")
        else:
            # candidate arrival times: the goal is only reachable in state 3 (both keys)
            candidate_targets = []
            for t_candidate in _candidate_goal_times(self.solver_kwargs, t_horizon, t_min_feasible):
                goal_xyt = np.array([goal[0], goal[1], t_candidate])
                target_cell_idx = _inject_point_vertex_scoped(goal_xyt, raw_gcs, state_partitions[3])
                candidate_targets.append((t_candidate, _add_fixed_point_vertex(raw_gcs, goal_xyt, target_cell_idx),
                                          "goal cell, state 11 (both keys)"))
            print(f"    [AugmentedGCSPlanner] (two-key-door) {len(candidate_targets)} goal-cell candidates ready "
                  f"({len(raw_gcs.vertices)} total vertices after injection)")

        if self.solver_kwargs.get("debug_free_space_snapshots", False):
            from ..visualization.free_space_debug import debug_snapshot_times, render_free_space_snapshots
            debug_dir = self.solver_kwargs.get("debug_output_dir", "outputs/free_space_debug")
            debug_slabs = (
                list(obstacle_slabs) + [door_a_slab, door_b_slab] + list(key_a_regions) + list(key_b_regions)
            )
            debug_times = debug_snapshot_times(
                {0.0, t_horizon} | {s.t_start for s in debug_slabs} | {s.t_end for s in debug_slabs}
            )
            target_idx_set = {target_idx} if candidate_targets is None else {idx for _, idx, _ in candidate_targets}
            paths = render_free_space_snapshots(
                debug_dir, raw_gcs, debug_slabs, field_bounds, start, goal, debug_times,
                source_idx=source_idx, target_indices=target_idx_set,
            )
            print(f"    [AugmentedGCSPlanner] (two-key-door) wrote {len(paths)} free-space debug snapshots to {debug_dir}/")

        try:
            from gcs.solvers.spacetime_gcs import STBezierGCS
            from pydrake.geometry.optimization import GraphOfConvexSetsOptions
        except ImportError as exc:
            raise ImportError(
                "augmented-gcs (and/or its drake dependency) is not installed in this environment."
            ) from exc

        print("    [AugmentedGCSPlanner] (two-key-door) building STBezierGCS (Drake GraphOfConvexSets)...")
        start_time = time.time()
        planner = _build_stbezier(
            STBezierGCS, raw_gcs, chain_idx,
            pass_weights=(terminal == "free_arrival"),
            time_cost_weight=self.solver_kwargs.get("time_cost_weight", 1.0),
            path_length_weight=self.solver_kwargs.get("path_length_weight", 1.0),
            order=self.solver_kwargs.get("order", 3),
            speed_limit=speed_limit,
            continuity=self.solver_kwargs.get("continuity", 1),
            rounding_strategy=self.solver_kwargs.get("rounding_strategy"),
            rounding_kwargs=self.solver_kwargs.get("rounding_kwargs"),
        )
        print(f"    [AugmentedGCSPlanner] (two-key-door) STBezierGCS built in {time.time() - start_time:.1f}s")
        options = GraphOfConvexSetsOptions()
        _configure_solver(options, self.solver_kwargs)
        options.convex_relaxation = self.solver_kwargs.get("convex_relaxation", True)
        options.max_rounded_paths = self.solver_kwargs.get("max_rounded_paths", 10)
        options.max_rounding_trials = self.solver_kwargs.get("max_rounding_trials", options.max_rounded_paths)
        options.preprocessing = self.solver_kwargs.get("preprocessing", True)

        samples_per_segment = self.solver_kwargs.get("samples_per_segment", 50)
        if candidate_targets is not None:  # open loop: the path ends at the earliest feasible candidate arrival time
            trajectory, attempts = _solve_candidate_targets(
                planner, source_idx, candidate_targets, options, samples_per_segment, tag="(two-key-door) ")
            if trajectory is not None:
                return trajectory
            raise RuntimeError(
                f"No feasible two-key-door spacetime path found from {tuple(start)} to {tuple(goal)} "
                f"over [0, {t_horizon}]. Tried goal-cell candidates at t = {attempts}."
            )
        print(f"    [AugmentedGCSPlanner] (two-key-door) solving once: source {source_idx} -> terminal {target_idx} "
              f"({_end_description(terminal, t_horizon)}, arrival time free)...")
        start_time = time.time()
        solution = planner.solve(source_idx, target_idx, options=options)
        # is_feasible(), see plan()
        found_path = solution.is_feasible()
        print(f"    [AugmentedGCSPlanner] (two-key-door) solve finished in {time.time() - start_time:.1f}s: "
              f"success={found_path}")
        if found_path:
            samples = solution.sample_path(samples_per_segment=samples_per_segment)
            return PlannedTrajectory(times=samples[:, 2], positions=samples[:, :2], is_placeholder=False)

        raise RuntimeError(
            f"No feasible two-key-door spacetime path found from {tuple(start)} to {tuple(goal)} "
            f"over [0, {t_horizon}] {_end_description(terminal, t_horizon)}."
        )


def placeholder_straight_line(
    start: np.ndarray, goal: np.ndarray, t_horizon: float, n_samples: int = 50
) -> PlannedTrajectory:
    """Not a planned trajectory: straight-line interpolation from start to goal, marked `is_placeholder=True`."""
    times = np.linspace(0.0, t_horizon, n_samples)
    frac = (times / t_horizon)[:, None]
    positions = start[None, :] + frac * (goal - start)[None, :]
    return PlannedTrajectory(times=times, positions=positions, is_placeholder=True)


def placeholder_toward_point(
    start: np.ndarray, target: np.ndarray, speed: float, extra_duration: float = 2.0, n_samples: int = 50,
) -> PlannedTrajectory:
    """Not a planned trajectory (`is_placeholder=True`): straight line from `start` through `target` at constant
    `speed`, continued for `extra_duration` seconds (used for the slow robot in `run_uncertain_key_room.py`).
    `speed <= 0` never moves."""
    start = np.asarray(start, dtype=float)
    target = np.asarray(target, dtype=float)
    dist = float(np.linalg.norm(target - start))
    travel_time = dist / speed if speed > 0 else float("inf")
    total_time = travel_time + max(extra_duration, 0.0)

    if not np.isfinite(total_time):
        return PlannedTrajectory(times=np.zeros(1), positions=start[None, :], is_placeholder=True)

    direction = (target - start) / dist if dist > 0 else np.zeros_like(start)
    times = np.linspace(0.0, total_time, n_samples)
    positions = start[None, :] + (speed * times)[:, None] * direction[None, :]
    return PlannedTrajectory(times=times, positions=positions, is_placeholder=True)
