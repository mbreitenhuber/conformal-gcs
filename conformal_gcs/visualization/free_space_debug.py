"""Diagnostic 2D snapshots of the spacetime free-space graph (`RawGCS`): at each queried time every cell is cut
into a polygon and drawn next to the adjacency graph, so isolated vertices are visible."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.path import Path as MplPath

from .. import geometry
from . import palette as pal
from .palette import FREE_CELL_PALETTE


def _slab_colors(slab, t: float, t_max: float):
    """(facecolor, outline colour) of one slab's cross-section at time `t`, by object class (palette.py): door / key /
    wall are flat class colours with their frame colour; a prediction tube (obstacle or key uncertainty) takes the
    tube gradient at `t / t_max` and has no frame ("none")."""
    cls = pal.slab_class(slab.mode)
    if cls == "door":
        return pal.DOOR, pal.DOOR_EDGE
    if cls == "key":
        return pal.KEY, pal.KEY_EDGE
    if cls == "wall":
        return pal.WALL, "black"
    kind = pal.tube_kind_of(slab.mode)
    return pal.tube_hex(kind, min(max(t / max(t_max, 1e-9), 0.0), 1.0)), pal.tube_hex(kind, 1.0)


def debug_snapshot_times(boundaries: Iterable[float], epsilon: float = 1e-3) -> List[float]:
    """Snapshot times from boundary times: each shifted `epsilon` earlier (t = 0 kept), so that a snapshot does not
    show the overlapping cells of two adjacent intervals at their seam."""
    return [0.0 if b <= epsilon else b - epsilon for b in sorted(set(boundaries))]


def _vertex_cross_section(A: np.ndarray, b: np.ndarray, t: float, guess_xy: np.ndarray) -> Optional[np.ndarray]:
    constraints_xyt = np.hstack([A, np.asarray(b).reshape(-1, 1)])
    return geometry.cross_section_2d(constraints_xyt, t, guess_xy)


def _draw_slab_cross_sections(
    ax, slabs: Sequence, t: float, filled: bool = True, label_prefix: str = "mode", zorder: int = 3,
    color_override: Optional[str] = None,
) -> None:
    """Draws every slab's cross-section at `t` (class colours, tube gradient), or in `color_override`. `filled=False`
    draws outlines only."""
    t_max = max((s.t_end for s in slabs), default=1.0)
    for slab in slabs:
        if not (slab.t_start - 1e-9 <= t <= slab.t_end + 1e-9):
            continue
        frac = 0.0 if slab.t_end == slab.t_start else (t - slab.t_start) / (slab.t_end - slab.t_start)
        slab_guess = slab.center_start + frac * (slab.center_end - slab.center_start)
        verts = geometry.cross_section_2d(slab.constraints, t, slab_guess)
        if verts is None:
            continue
        face, outline = _slab_colors(slab, t, t_max)
        if color_override is not None:
            face = outline = color_override
        if filled:
            is_solid = pal.slab_class(slab.mode) in ("door", "key", "wall")
            ax.fill(
                verts[:, 0], verts[:, 1],
                facecolor=face, edgecolor=outline if is_solid else "none", alpha=0.35, zorder=zorder,
                label=f"{label_prefix}: {slab.mode}",
            )
        else:
            ax.fill(
                verts[:, 0], verts[:, 1],
                fill=False, edgecolor=outline, linestyle="-", linewidth=1.6, zorder=zorder,
                label=f"{label_prefix}: {slab.mode}",
            )


def render_obstacle_prediction_snapshots(
    output_dir: str,
    slabs: Sequence,
    field_bounds: Sequence[float],
    start: np.ndarray,
    goal: np.ndarray,
    times: Iterable[float],
    obstacle_vertices_local: Optional[np.ndarray] = None,
    obstacle_initial_position: Optional[np.ndarray] = None,
    obstacle_initial_heading: Optional[float] = None,
    bounding_slabs: Optional[Sequence] = None,
    tube_color: Optional[str] = None,  # forwarded to `_draw_slab_cross_sections`
    calibration_coarse: Optional[np.ndarray] = None,  # (n_trajectories, n_future_coarse, 2),
    # world-frame calibration points (needs `calibration_tau_grid`)
    calibration_tau_grid: Optional[np.ndarray] = None,  # (n_future_coarse,): time of each column
) -> List[str]:
    """One PNG per time in `times` with the obstacle prediction (every slab's cross-section), start and goal, before
    planning. Optional: `bounding_slabs` as outlines, the exact obstacle footprint at t = 0, and the calibration points
    at matching times. Returns the written paths."""
    xmin, xmax, ymin, ymax = field_bounds
    start = np.asarray(start, dtype=float)
    goal = np.asarray(goal, dtype=float)
    have_known_footprint = obstacle_vertices_local is not None and obstacle_initial_position is not None
    have_calibration_points = calibration_coarse is not None and calibration_tau_grid is not None

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    written: List[str] = []

    for t in times:
        fig, ax = plt.subplots(figsize=(7, 7))
        ax.set_xlim(xmin - 1, xmax + 1)
        ax.set_ylim(ymin - 1, ymax + 1)
        ax.set_aspect("equal")

        _draw_slab_cross_sections(ax, slabs, t, color_override=tube_color)
        if bounding_slabs is not None:
            _draw_slab_cross_sections(
                ax, bounding_slabs, t, filled=False, label_prefix="bounding cone", zorder=4, color_override=tube_color,
            )
        if have_calibration_points:
            k = int(np.argmin(np.abs(calibration_tau_grid - t)))
            if abs(calibration_tau_grid[k] - t) < 1e-6:
                pts = calibration_coarse[:, k, :]
                ax.scatter(pts[:, 0], pts[:, 1], s=10, color=pal.DATA, alpha=0.5, zorder=3.5,
                           label="calibration datapoints")
        if have_known_footprint and abs(t) < 1e-9:
            verts = geometry.rotate_translate(
                np.asarray(obstacle_vertices_local, dtype=float),
                obstacle_initial_heading or 0.0,
                np.asarray(obstacle_initial_position, dtype=float),
            )
            ax.fill(verts[:, 0], verts[:, 1], facecolor=pal.OBSTACLE, edgecolor="black",
                     alpha=0.9, zorder=4, label="known obstacle position (t=0, exact)")
        ax.plot(*start, marker="*", color=pal.START, markersize=14, linestyle="", zorder=5, label="start")
        ax.plot(*goal, marker="*", color=pal.GOAL, markeredgecolor="black", markersize=14, linestyle="", zorder=5, label="goal")

        handles, labels = ax.get_legend_handles_labels()
        by_label = dict(zip(labels, handles))  # dedupe repeated "mode: X" legend entries
        ax.legend(by_label.values(), by_label.keys(), loc="upper left", fontsize=8)
        ax.set_title(f"Obstacle prediction (pre-planning) -- t = {t:.2f}")

        fig.tight_layout()
        path = str(Path(output_dir) / f"obstacle_prediction_t{t:.2f}.png")
        fig.savefig(path, dpi=150)
        plt.close(fig)
        written.append(path)

    return written


def render_free_space_snapshots(
    output_dir: str,
    raw_gcs,
    slabs: Sequence,
    field_bounds: Sequence[float],
    start: np.ndarray,
    goal: np.ndarray,
    times: Iterable[float],
    source_idx: Optional[int] = None,
    target_indices: Optional[Sequence[int]] = None,
    fallback_guess_xy: Optional[np.ndarray] = None,
    tube_color: Optional[str] = None,  # forwarded to `_draw_slab_cross_sections`
) -> List[str]:
    """One PNG per time in `times`: left the free cells and obstacles at that time, right the adjacency graph of the
    active cells, with start/goal nodes (marked "[ISOLATED]" without edges). Returns the written paths."""
    xmin, xmax, ymin, ymax = field_bounds
    if fallback_guess_xy is None:
        fallback_guess_xy = np.array([(xmin + xmax) / 2.0, (ymin + ymax) / 2.0])
    target_indices = set(target_indices or [])
    start = np.asarray(start, dtype=float)
    goal = np.asarray(goal, dtype=float)

    # edges are stored in both directions: dedupe
    undirected_edges = {frozenset((e.u, e.v)) for e in raw_gcs.edges}

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    written: List[str] = []

    for t in times:
        polygons = {}
        centroids = {}
        for i, vertex in enumerate(raw_gcs.vertices):
            guess = fallback_guess_xy
            if i == source_idx:
                guess = start
            elif i in target_indices:
                guess = goal
            # RawGCSVertex wraps the HPolytope in `.set`
            hpolytope = vertex.set if hasattr(vertex, "set") else vertex
            verts = _vertex_cross_section(hpolytope.A, hpolytope.b, t, guess)
            if verts is not None and verts.shape[0] >= 3:
                polygons[i] = verts
                centroids[i] = verts.mean(axis=0)

        active_edges = [
            tuple(pair) for pair in undirected_edges if all(idx in polygons for idx in pair)
        ]

        # start/goal nodes connect to the active cells containing them (start only at t = 0, goal at every time)
        start_containing = [
            i for i, verts in polygons.items() if abs(t) < 1e-9 and MplPath(verts).contains_point(start)
        ]
        goal_containing = [i for i, verts in polygons.items() if MplPath(verts).contains_point(goal)]

        fig, (ax_field, ax_graph) = plt.subplots(1, 2, figsize=(13, 6))
        for ax in (ax_field, ax_graph):
            ax.set_xlim(xmin - 1, xmax + 1)
            ax.set_ylim(ymin - 1, ymax + 1)
            ax.set_aspect("equal")

        # --- left: field view (cell colours as in render_free_space_partition_3d, index at the centroid)
        for i, verts in polygons.items():
            ax_field.fill(
                verts[:, 0], verts[:, 1],
                facecolor=FREE_CELL_PALETTE[i % len(FREE_CELL_PALETTE)], edgecolor="black",
                alpha=0.5, linewidth=0.6, zorder=2,
            )
            ax_field.annotate(str(i), centroids[i], ha="center", va="center", fontsize=8,
                               weight="bold", zorder=4)
        _draw_slab_cross_sections(ax_field, slabs, t, color_override=tube_color)
        if abs(t) < 1e-9:
            ax_field.plot(*start, marker="*", color=pal.START, markersize=14, linestyle="", zorder=5, label="start")
        ax_field.plot(*goal, marker="*", color=pal.GOAL, markeredgecolor="black", markersize=14, linestyle="", zorder=5, label="goal")
        ax_field.set_title(f"Field at t={t:.2f}  ({len(polygons)} active cells)")
        ax_field.legend(loc="upper left", fontsize=8)

        # --- right: graph view (same colours and labels)
        for u, v in active_edges:
            cu, cv = centroids[u], centroids[v]
            ax_graph.plot([cu[0], cv[0]], [cu[1], cv[1]], color="k", lw=1, zorder=1)
        for i, (cx, cy) in centroids.items():
            facecolor = FREE_CELL_PALETTE[i % len(FREE_CELL_PALETTE)]
            ax_graph.scatter([cx], [cy], s=130, marker="o", facecolor=facecolor, edgecolor="black",
                              linewidth=0.8, zorder=3)
            ax_graph.annotate(str(i), (cx, cy), ha="center", va="center", fontsize=7,
                               weight="bold", zorder=4)

        # start/goal nodes with edges to the cells containing them
        if abs(t) < 1e-9:
            for i in start_containing:
                cx, cy = centroids[i]
                ax_graph.plot([start[0], cx], [start[1], cy], color="k", lw=1, zorder=1)
            ax_graph.scatter([start[0]], [start[1]], s=340, marker="*", facecolor=pal.START,
                              edgecolor="black", linewidth=1.5, zorder=5)
            ax_graph.annotate("START", (start[0], start[1]), textcoords="offset points",
                               xytext=(8, 10), fontsize=8, weight="bold")
        for i in goal_containing:
            cx, cy = centroids[i]
            ax_graph.plot([goal[0], cx], [goal[1], cy], color="k", lw=1, zorder=1)
        ax_graph.scatter([goal[0]], [goal[1]], s=340, marker="*", facecolor=pal.GOAL,
                          edgecolor="black", linewidth=1.5, zorder=5)
        ax_graph.annotate("GOAL", (goal[0], goal[1]), textcoords="offset points",
                           xytext=(8, 10), fontsize=8, weight="bold")
        ax_graph.set_title(f"Adjacency graph at t={t:.2f}  ({len(active_edges)} edges)")

        fig.suptitle(f"Free-space decomposition snapshot -- t = {t:.2f}")
        fig.tight_layout()
        path = str(Path(output_dir) / f"free_space_t{t:.2f}.png")
        fig.savefig(path, dpi=150)
        plt.close(fig)
        written.append(path)

    return written
