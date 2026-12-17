"""Free-space partition per interval vs. over the whole horizon (Sec. 7.2.1), on the fork dataset's forward-only
tube, at equal `max_solutions` budgets.

  - flat: one `enumerate_cells` over `field_bounds x [0, T]` with all hyperplanes (`partition_by_interval=False`);
  - per interval: `build_partitioned_raw_gcs`, stitched at the interval boundaries.

Reported per budget: raw/free cells and edges, whether the enumeration was truncated, free cells per interval,
whether the start and goal cells were found without injection, and whether the goal is reachable in the graph. The
partitions at the largest budget are written as 3D HTML to `outputs/compare_interval_partitioning/`.

    python -m examples.toy_example.compare_interval_partitioning
    python -m examples.toy_example.compare_interval_partitioning --max-solutions 250 500
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np
from scipy.optimize import linprog

from conformal_gcs.conformal.spacetime_obstacle import SpacetimeSlab
from conformal_gcs.planning.gcs_backend import (
    _add_fixed_point_vertex,
    _inject_point_vertex,
    _inject_point_vertex_multi,
    _leaves_to_gcs_no_minimize,
    build_partitioned_raw_gcs,
)
from conformal_gcs.visualization.spacetime_plot_3d import render_free_space_partition_3d

from .fork_scenario import SCENARIO, run_fork_pipeline_option3

OUTPUT_DIR = Path(__file__).resolve().parents[2] / "outputs" / "compare_interval_partitioning"

# AugmentedGCSPlanner's defaults
METHOD = "gurobi"
MERGE_LEVEL = 2

DEFAULT_MAX_SOLUTIONS_SWEEP = (250, 500, 1000, 2000)


def _hpolytope_of(vertex):
    """The HPolytope of a `raw_gcs` vertex (`RawGCSVertex.set` or a bare HPolytope)."""
    return vertex.set if hasattr(vertex, "set") else vertex


def _cell_time_ranges(raw_gcs) -> List[Tuple[float, float]]:
    """`(t_min, t_max)` per free cell (two LPs per cell)."""
    ranges: List[Tuple[float, float]] = []
    t_objective = np.array([0.0, 0.0, 1.0])
    for vertex in raw_gcs.vertices:
        poly = _hpolytope_of(vertex)
        A, b = np.asarray(poly.A, dtype=float), np.asarray(poly.b, dtype=float)
        lo = linprog(t_objective, A_ub=A, b_ub=b, bounds=[(None, None)] * 3)
        hi = linprog(-t_objective, A_ub=A, b_ub=b, bounds=[(None, None)] * 3)
        if lo.success and hi.success:
            ranges.append((float(lo.fun), float(-hi.fun)))
    return ranges


def _cells_per_interval(raw_gcs, tau_grid: np.ndarray) -> List[int]:
    """Number of free cells overlapping each interval (a flat cell can span several)."""
    ranges = _cell_time_ranges(raw_gcs)
    edges = [0.0] + [float(t) for t in tau_grid]
    counts = []
    for t_lo, t_hi in zip(edges[:-1], edges[1:]):
        counts.append(sum(1 for lo, hi in ranges if hi > t_lo + 1e-9 and lo < t_hi - 1e-9))
    return counts


def _build_flat(slabs: List[SpacetimeSlab], t_horizon: float, max_solutions: int) -> dict:
    """Flat partition: one `enumerate_cells`/`merge_leaves`/graph build over the whole horizon."""
    from gcs.core.graph import HPolytope
    from gcs.geometry.partition import enumerate_cells, merge_leaves

    xmin, xmax, ymin, ymax = SCENARIO.field_bounds
    domain = HPolytope.make_box([xmin, ymin, 0.0], [xmax, ymax, t_horizon])
    obstacles = [HPolytope(s.constraints[:, :3].copy(), s.constraints[:, 3].copy()) for s in slabs]
    n_hyperplanes = sum(o.A.shape[0] for o in obstacles)

    t0 = time.time()
    leaves, H_all, f_all, obstacle_row_indices = enumerate_cells(
        domain, obstacles, method=METHOD, max_solutions=max_solutions, verbose=False,
    )
    enumerate_time = time.time() - t0

    t0 = time.time()
    merge_kwargs = {"merge_level": MERGE_LEVEL, "H_all": H_all, "f_all": f_all}
    merged = merge_leaves(leaves, obstacle_row_indices, **merge_kwargs)
    merge_time = time.time() - t0

    t0 = time.time()
    raw_gcs = _leaves_to_gcs_no_minimize(merged, H_all, f_all)
    graph_time = time.time() - t0

    return {
        "label": "flat",
        "n_hyperplanes": n_hyperplanes,
        "raw_cells": int(leaves.shape[1]),
        "free_cells": int(merged.shape[1]),
        "edges": len(raw_gcs.edges),
        "enumerate_time": enumerate_time,
        "merge_time": merge_time,
        "graph_time": graph_time,
        "total_time": enumerate_time + merge_time + graph_time,
        "raw_gcs": raw_gcs,
        "flat_parts": (H_all, f_all, merged),
        "partitions": None,
    }


def _build_per_interval(slabs: List[SpacetimeSlab], t_horizon: float, max_solutions: int) -> dict:
    """`build_partitioned_raw_gcs`; only the total time is captured here."""
    t0 = time.time()
    raw_gcs, partitions = build_partitioned_raw_gcs(
        SCENARIO.field_bounds, t_horizon, slabs,
        method=METHOD, max_solutions=max_solutions, use_reference_leaves_to_gcs=False,
        merge_level=MERGE_LEVEL,
    )
    total_time = time.time() - t0

    raw_cells = sum(int(p.merged.shape[1]) for p in partitions)
    return {
        "label": "per-interval",
        "n_hyperplanes": max(int(p.H_all.shape[0]) for p in partitions),
        "raw_cells": raw_cells,
        "free_cells": len(raw_gcs.vertices),
        "edges": len(raw_gcs.edges),
        "enumerate_time": float("nan"),
        "merge_time": float("nan"),
        "graph_time": float("nan"),
        "total_time": total_time,
        "raw_gcs": raw_gcs,
        "flat_parts": None,
        "partitions": partitions,
    }


def _connectivity(result: dict, t_horizon: float) -> dict:
    """Were the start and goal cells found by `find_containing_sets` (without injection), and is the goal reachable
    from the start at any candidate arrival time?"""
    from gcs.geometry.partition import find_containing_sets

    raw_gcs = result["raw_gcs"]
    start_xyt = np.array([SCENARIO.start[0], SCENARIO.start[1], 0.0])

    def _found_naturally(point_xyt: np.ndarray) -> bool:
        return find_containing_sets(point_xyt, raw_gcs, first_only=True) is not None

    def _inject(point_xyt: np.ndarray) -> int:
        if result["partitions"] is not None:
            return _inject_point_vertex_multi(point_xyt, raw_gcs, result["partitions"])
        H_all, f_all, merged = result["flat_parts"]
        return _inject_point_vertex(point_xyt, raw_gcs, H_all, f_all, merged)

    n_candidates = 15
    fracs = np.linspace(0.0, 1.0, n_candidates + 1)[1:]
    goal_times = [float(f * t_horizon) for f in fracs]

    start_natural = _found_naturally(start_xyt)
    goal_natural = sum(
        _found_naturally(np.array([SCENARIO.goal[0], SCENARIO.goal[1], t])) for t in goal_times
    )

    source_cell = _inject(start_xyt)
    source_idx = _add_fixed_point_vertex(raw_gcs, start_xyt, source_cell)
    target_indices = []
    for t in goal_times:
        goal_xyt = np.array([SCENARIO.goal[0], SCENARIO.goal[1], t])
        cell = _inject(goal_xyt)
        target_indices.append((t, _add_fixed_point_vertex(raw_gcs, goal_xyt, cell)))

    raw_gcs.rebuild_adjacency()
    reachable = [t for t, idx in target_indices if raw_gcs.has_path(source_idx, idx)]
    return {
        "start_natural": start_natural,
        "goal_natural": goal_natural,
        "n_goal_candidates": len(goal_times),
        "n_reachable": len(reachable),
        "first_reachable": reachable[0] if reachable else None,
    }


def compare(max_solutions_sweep: Sequence[int] = DEFAULT_MAX_SOLUTIONS_SWEEP) -> None:
    print("Building the fork dataset's Option 3 tube (forward-only propagation)...")
    slabs = run_fork_pipeline_option3(verbose=False).slabs
    t_horizon = float(SCENARIO.tau_grid[-1])
    print(f"    tube: {len(slabs)} slabs, {sum(s.constraints.shape[0] for s in slabs)} hyperplane rows, "
          f"horizon [0, {t_horizon:.2f}]")
    print(f"    coarse grid: {list(np.round(SCENARIO.tau_grid, 2))}\n")

    rows: List[Tuple[int, dict, dict]] = []
    for max_solutions in max_solutions_sweep:
        print(f"{'=' * 78}\n=== max_solutions = {max_solutions}\n{'=' * 78}")
        for builder in (_build_flat, _build_per_interval):
            print(f"\n--- {builder.__name__}")
            result = builder(slabs, t_horizon, max_solutions)
            result["cells_per_interval"] = _cells_per_interval(result["raw_gcs"], SCENARIO.tau_grid)
            # render at the largest budget only, before `_connectivity` injects point vertices
            if max_solutions == max(max_solutions_sweep):
                OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
                path = OUTPUT_DIR / f"free_space_{result['label'].replace('-', '_')}_maxsol{max_solutions}.html"
                n_drawn = render_free_space_partition_3d(
                    str(path), SCENARIO, slabs, result["raw_gcs"], t_horizon, grey_tube=True,  # exemption, rule 6
                    cell_outline=False,
                )
                print(f"    wrote {path} ({n_drawn} free cell mesh(es) drawn)")
            # connectivity last: it injects point vertices into raw_gcs
            result["connectivity"] = _connectivity(result, t_horizon)
            result["truncated"] = result["raw_cells"] >= max_solutions
            print(f"    raw cells={result['raw_cells']}, free cells={result['free_cells']}, "
                  f"edges={result['edges']}, total={result['total_time']:.1f}s")
            if builder is _build_flat:
                flat = result
            else:
                rows.append((max_solutions, flat, result))

    print(f"\n\n{'=' * 78}\nSUMMARY\n{'=' * 78}")
    header = (f"{'budget':>7} {'variant':>13} {'hplanes':>8} {'raw':>6} {'free':>6} {'edges':>7} "
              f"{'trunc':>6} {'build':>8} {'start?':>7} {'goal nat':>9} {'reach':>7}")
    print(header)
    print("-" * len(header))
    for max_solutions, flat, per in rows:
        for r in (flat, per):
            c = r["connectivity"]
            print(f"{max_solutions:>7} {r['label']:>13} {r['n_hyperplanes']:>8} {r['raw_cells']:>6} "
                  f"{r['free_cells']:>6} {r['edges']:>7} {str(r['truncated']):>6} "
                  f"{r['total_time']:>7.1f}s {str(c['start_natural']):>7} "
                  f"{c['goal_natural']:>4}/{c['n_goal_candidates']:<4} "
                  f"{c['n_reachable']:>3}/{c['n_goal_candidates']:<3}")

    print("\nfree cells overlapping each coarse interval "
          f"(intervals: {[f'{t:.2f}' for t in np.round(SCENARIO.tau_grid, 2)]}):")
    for max_solutions, flat, per in rows:
        for r in (flat, per):
            print(f"    budget={max_solutions:>5} {r['label']:>13}: {r['cells_per_interval']}")

    print("\nColumn notes: 'hplanes' is hyperplanes active in ONE enumerate_cells call "
          "(whole horizon for flat, worst single interval for per-interval); 'trunc' is whether "
          "the raw cell count hit the budget (a truncated search is a BIASED sample); 'start?' is "
          "whether START's own cell was found naturally rather than spliced in; 'goal nat'/'reach' "
          "count goal-time candidates found naturally / discretely reachable from START.")


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--max-solutions", type=int, nargs="+", default=list(DEFAULT_MAX_SOLUTIONS_SWEEP),
        metavar="N", help="enumerate_cells budget(s) to give BOTH variants (default: %(default)s)",
    )
    args = parser.parse_args()
    compare(args.max_solutions)


if __name__ == "__main__":
    main()
