"""Compares the free-space merging options of `merge_leaves` (none, Level 1, Level 2; Sec. 7.2.1) on the fork
dataset's forward-only tube: build time and free-cell count, plus HTML views of the tube and each partition. Uses the
per-interval decomposition of `gcs_backend.build_partitioned_raw_gcs`, as every planning run does.

    python -m examples.toy_example.compare_partition_merging
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Dict

from conformal_gcs.planning.gcs_backend import build_partitioned_raw_gcs
from conformal_gcs.visualization.spacetime_plot_3d import (
    render_free_space_partition_3d,
    render_obstacle_prediction_3d,
)

from .fork_scenario import SCENARIO, run_fork_pipeline_option3

OUTPUT_DIR = Path(__file__).resolve().parents[2] / "outputs" / "compare_partition_merging"

# cell cap per interval, same as AugmentedGCSPlanner's default
MAX_SOLUTIONS = 2000

# 0 = no merging
MERGE_LEVELS = {"none": 0, "level1": 1, "level2": 2}


def main() -> None:
    slabs = run_fork_pipeline_option3(verbose=False).slabs
    t_horizon = float(SCENARIO.tau_grid[-1])
    n_hyperplanes = sum(s.constraints.shape[0] for s in slabs)
    print(f"    tube: {len(slabs)} slabs, {n_hyperplanes} hyperplane rows")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    results: Dict[str, dict] = {}
    for option, merge_level in MERGE_LEVELS.items():
        print(f"    [{option}] build_partitioned_raw_gcs (merge_level={merge_level})...", flush=True)
        t0 = time.time()
        raw_gcs, partitions = build_partitioned_raw_gcs(
            SCENARIO.field_bounds, t_horizon, slabs,
            method="gurobi", max_solutions=MAX_SOLUTIONS, use_reference_leaves_to_gcs=False,
            merge_level=merge_level,
        )
        total_time = time.time() - t0
        results[option] = {"total_time": total_time, "raw_gcs": raw_gcs, "partitions": partitions}
        print(f"    [{option}] done: {total_time:.1f}s total, {len(raw_gcs.vertices)} free cells, "
              f"{len(raw_gcs.edges)} edges", flush=True)

    # the tube, without the calibration data
    tube_path = OUTPUT_DIR / "obstacle_prediction_3d.html"
    render_obstacle_prediction_3d(
        str(tube_path), SCENARIO, slabs, t_horizon,
        title="", grey_tube=True,  # palette exemption, rule 6
    )
    print(f"    wrote {tube_path}")

    # Free-space partition, once per merge option.
    for option in MERGE_LEVELS:
        path = OUTPUT_DIR / f"free_space_partition_{option}.html"
        n_drawn = render_free_space_partition_3d(
            str(path), SCENARIO, slabs, results[option]["raw_gcs"], t_horizon, grey_tube=True,  # exemption, rule 6
            cell_outline=False)
        print(f"    wrote {path} ({n_drawn} free cell mesh(es) drawn)")

    header = f"{'option':<8}{'total (s)':>11}{'free cells':>12}{'edges':>8}"
    print()
    print(header)
    print("-" * len(header))
    for option in MERGE_LEVELS:
        r = results[option]
        print(f"{option:<8}{r['total_time']:>11.1f}{len(r['raw_gcs'].vertices):>12d}{len(r['raw_gcs'].edges):>8d}")


if __name__ == "__main__":
    main()
