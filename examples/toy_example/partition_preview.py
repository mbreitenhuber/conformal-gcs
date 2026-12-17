"""Preview of the per-interval free-space partition (`gcs_backend.build_partitioned_raw_gcs`): a 3D HTML with one
mesh per free cell and 2D snapshots per coarse interval. Returns the graph for reuse via `precomputed_graph`.
Currently has no callers."""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

from conformal_gcs.config import ScenarioConfig
from conformal_gcs.conformal.spacetime_obstacle import SpacetimeSlab
from conformal_gcs.planning.gcs_backend import build_partitioned_raw_gcs
from conformal_gcs.visualization.free_space_debug import render_free_space_snapshots
from conformal_gcs.visualization.spacetime_plot_3d import render_free_space_partition_3d

from .run_common import DEFAULT_PLANNER_KWARGS


def render_partition_preview(
    output_dir: Path,
    scenario: ScenarioConfig,
    slabs: List[SpacetimeSlab],
    t_horizon: float,
    planner_kwargs: Optional[dict] = None,
) -> Optional[Tuple[object, list]]:
    """Builds the free-space graph and writes both previews under `output_dir`. Returns `(raw_gcs, partitions)`, or None
    if augmented-gcs is not installed. `planner_kwargs` override `run_common.DEFAULT_PLANNER_KWARGS`. Snapshots are
    taken just after each interior interval boundary (at a boundary both intervals' cells would show)."""
    kwargs = dict(DEFAULT_PLANNER_KWARGS)
    if planner_kwargs:
        kwargs.update(planner_kwargs)

    try:
        raw_gcs, partitions = build_partitioned_raw_gcs(
            scenario.field_bounds, t_horizon, slabs,
            method=kwargs.get("cell_method", "gurobi"),
            max_solutions=kwargs.get("max_solutions", 2000),
            use_reference_leaves_to_gcs=kwargs.get("use_reference_leaves_to_gcs", False),
            merge_level=kwargs.get("merge_level", 2),
        )
    except ImportError as exc:
        print(f"skipping free-space partition preview: augmented-gcs not available ({exc})")
        return None

    output_dir.mkdir(parents=True, exist_ok=True)

    partition_plot_path = output_dir / "free_space_partition_3d.html"
    n_cells = render_free_space_partition_3d(str(partition_plot_path), scenario, slabs, raw_gcs, t_horizon)
    print(f"wrote free-space partition preview ({n_cells} free cell(s)) to {partition_plot_path}")

    debug_dir = output_dir / "free_space_debug"
    debug_times = [0.0] + [tau + 0.001 for tau in scenario.tau_grid[:-1]]
    paths = render_free_space_snapshots(
        str(debug_dir), raw_gcs, slabs, scenario.field_bounds, scenario.start, scenario.goal,
        debug_times,
    )
    print(f"wrote {len(paths)} free-space debug snapshots to {debug_dir}/")

    return raw_gcs, partitions
