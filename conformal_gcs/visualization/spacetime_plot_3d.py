"""Interactive 3D spacetime plot (x, y, t) as standalone HTML: slabs as meshes, true obstacle and robot paths as
lines."""
from __future__ import annotations

import dataclasses
from typing import List, Optional, Tuple

import numpy as np
import plotly.graph_objects as go

from .. import geometry
from ..config import ScenarioConfig
from ..conformal.spacetime_obstacle import SpacetimeSlab
from ..planning.gcs_backend import PlannedTrajectory
from . import palette as pal
from .labels import T_LABEL, X_LABEL, Y_LABEL, robot_legend_label
from .palette import FREE_CELL_PALETTE  # noqa: F401  (re-exported)

# legend text per tube mode; "static", "door" and "key" are fixed regions, not prediction modes
_TUBE_LEGEND_NAMES = {
    "static": "obstacle prediction tube",
    "door": "door (locked until key collected)",
    "key": "key: guaranteed-reachable region (eroded)",
    "key_uncertainty": "key location: raw uncertainty region",
    "wall": "obstacle wall (certain)",
    "key_a": "K1: guaranteed-reachable region (eroded)",
    "key_a_uncertainty": "K1 location: raw uncertainty region",
    "key_b": "K2: guaranteed-reachable region (eroded)",
    "key_b_uncertainty": "K2 location: raw uncertainty region",
    # two independent doors of the two-key example
    "door_1": "D1",
    "door_2": "D2",
}

# Colours from palette.py: prediction tubes as a time gradient without frame, key uncertainty in the key gradient,
# fixed regions (door, key, wall) in one flat colour with frame.
_SOLID_FILL = {"door": pal.DOOR, "key": pal.KEY, "wall": pal.WALL}
_SOLID_EDGE = {"door": pal.DOOR_EDGE, "key": pal.KEY_EDGE, "wall": "black"}


def _tube_legend_name(mode_name: str) -> str:
    if mode_name.startswith("obstacle_"):
        return f"obstacle {mode_name.removeprefix('obstacle_').upper()} prediction"
    if mode_name in _TUBE_LEGEND_NAMES:
        return _TUBE_LEGEND_NAMES[mode_name]
    if pal.slab_class(mode_name) == "obstacle_tube":
        return "obstacle"
    return f"mode: {mode_name}"


def _write_cube_png(output_path: str, build_scene) -> None:
    """Static PNG (+ PDF) of a 3D plot next to its HTML (`<stem>.png`): the HTML needs a browser, the thesis needs a
    picture. `build_scene()` returns the `scene_viz.VizScene`. Only warns on failure -- the HTML is already written."""
    from pathlib import Path

    from .scene_viz import render_cube

    try:
        for p in render_cube(build_scene(), Path(output_path).with_suffix(""), html=False):
            print(f"    wrote {p}")
    except Exception as exc:  # noqa: BLE001
        print(f"    warning: static cube image for {output_path} failed: {exc!r}")


def _tube_t_max(slabs: List[SpacetimeSlab]) -> float:
    """Time at which the tube gradient reaches its last colour: the end of the latest tube-like slab."""
    ends = [s.t_end for s in slabs if pal.slab_class(s.mode) in ("obstacle_tube", "key_tube")]
    return max(ends) if ends else 1.0


def _overlay_color(mode_name: str) -> str:
    """Line colour of a wireframe overlay (bounding cone / eroded region) on top of one slab: the frame colour of its
    class, or the darkest end of the tube gradient for a prediction tube."""
    cls = pal.slab_class(mode_name)
    if cls in _SOLID_EDGE:
        return _SOLID_EDGE[cls]
    return pal.tube_hex(pal.tube_kind_of(mode_name), 1.0)


def _slab_mesh3d(mesh, mode_name: str, default_opacity: float, t_max: float, flat_color: Optional[str] = None,
                 **kwargs) -> go.Mesh3d:
    """Mesh3d of one slab: flat class colour for door / key / wall, per-vertex gradient colour (by time) for tubes.
    `flat_color` (palette exemption, rule 6): draw a prediction tube in this one colour instead of its gradient."""
    x, y, z, tri = mesh
    cls = pal.slab_class(mode_name)
    common = dict(x=x, y=y, z=z, i=tri[:, 0], j=tri[:, 1], k=tri[:, 2], flatshading=True, **kwargs)
    if cls in _SOLID_FILL:
        return go.Mesh3d(color=_SOLID_FILL[cls], opacity=0.9, **common)
    if flat_color is not None:
        return go.Mesh3d(color=flat_color, opacity=default_opacity, **common)
    kind = pal.tube_kind_of(mode_name)
    rgb = pal.tube_rgb255(kind, np.asarray(z, dtype=float) / max(t_max, 1e-9))
    return go.Mesh3d(color=pal.tube_hex(kind, 0.5), opacity=default_opacity,
                     vertexcolor=[f"rgb({int(r)},{int(g)},{int(b)})" for r, g, b in rgb], **common)


_CERTAIN_MODES = ("door", "door_1", "door_2", "key", "wall", "key_a", "key_b")  # fixed/guaranteed
# regions, drawn solid; the raw key uncertainty regions are excluded


def _slab_edge_color(mode_name: str) -> Optional[str]:
    """Frame (wireframe) colour of one slab's mesh: the class frame colour for the fixed/guaranteed regions (door,
    key, wall -- they are solid, so they keep a frame); None for a prediction tube, which has NO frame."""
    cls = pal.slab_class(mode_name)
    return _SOLID_EDGE.get(cls)


def _slab_fill_opacity(mode_name: str, default_opacity: float) -> float:
    """Opacity 0.9 for fixed/guaranteed regions, `default_opacity` for prediction tubes."""
    return 0.9 if mode_name in _CERTAIN_MODES else default_opacity


# extra robots share the robot colour and differ by line style / marker
def _extra_trajectory_dash(i: int) -> str:
    return pal.EXTRA_ROBOT_DASHES[i % len(pal.EXTRA_ROBOT_DASHES)]


def trajectory_arrival_time(trajectory: PlannedTrajectory, goal, tol: float = 0.01) -> float:
    """Time from which the robot stays within `tol` of `goal` (interpolated). Without arrival: the final sample
    time."""
    pos = np.asarray(trajectory.positions, dtype=float)
    times = np.asarray(trajectory.times, dtype=float)
    dist = np.linalg.norm(pos - np.asarray(goal, dtype=float)[None, :], axis=1)
    if dist[-1] > tol:
        return float(times[-1])
    outside = np.nonzero(dist > tol)[0]
    if outside.size == 0:
        return float(times[0])
    i = int(outside[-1]) + 1
    d_out, d_in = dist[i - 1], dist[i]
    frac = (d_out - tol) / (d_out - d_in) if d_out > d_in else 1.0
    return float(times[i - 1] + frac * (times[i] - times[i - 1]))


def _trajectory_stats(trajectory: PlannedTrajectory, goal=None) -> Tuple[float, float]:
    """(time, arc length); with `goal` the time is the arrival time."""
    duration = float(trajectory.times[-1]) if goal is None else trajectory_arrival_time(trajectory, goal)
    length = float(np.sum(np.linalg.norm(np.diff(trajectory.positions, axis=0), axis=1)))
    return duration, length


def clip_slab(slab: SpacetimeSlab, t_end: float) -> Optional[SpacetimeSlab]:
    """`slab` restricted to `t <= t_end` (one extra row), or None if it starts at or after `t_end`."""
    if slab.t_start >= t_end - 1e-9:
        return None
    if slab.t_end <= t_end:
        return slab
    frac = (t_end - slab.t_start) / (slab.t_end - slab.t_start)
    center_end = np.asarray(slab.center_start) + frac * (np.asarray(slab.center_end) - np.asarray(slab.center_start))
    return dataclasses.replace(slab, t_end=float(t_end), center_end=center_end,
                               constraints=np.vstack([slab.constraints, [0.0, 0.0, 1.0, float(t_end)]]))


def _clip_path(times: np.ndarray, xy: np.ndarray, t_end: float) -> Tuple[np.ndarray, np.ndarray]:
    """Samples of a path with `t <= t_end`, ending exactly at `t_end` (interpolated) if the path runs longer."""
    times, xy = np.asarray(times, float), np.asarray(xy, float)
    if times[-1] <= t_end:
        return times, xy
    keep = times < t_end - 1e-9
    last = np.array([np.interp(t_end, times, xy[:, i]) for i in range(xy.shape[1])])
    return np.r_[times[keep], t_end], np.vstack([xy[keep], last])


def reaches_goal(trajectory: PlannedTrajectory, goal, tol: float = 0.01) -> bool:
    """True if the trajectory ends on the goal (the same `tol` as `trajectory_arrival_time`)."""
    return bool(np.linalg.norm(np.asarray(trajectory.positions[-1], float) - np.asarray(goal, float)) <= tol)


DOOR_OF_KEY = {"key": "door", "key_a": "door_1", "key_b": "door_2"}  # key mode -> the door mode it unlocks


def key_pickup_time(trajectory: PlannedTrajectory, key_slabs: List[SpacetimeSlab], dt: float = 0.01,
                    tol: float = 1e-6) -> float:
    """First time at which the robot's (x, y, t) lies inside one of `key_slabs` (the planner's key regions), i.e. when
    it picks the key up; inf if it never does. The path is resampled every `dt` seconds."""
    times = np.asarray(trajectory.times, float)
    grid = np.unique(np.r_[np.arange(times[0], times[-1], dt), times])
    pts = np.c_[np.interp(grid, times, trajectory.positions[:, 0]), np.interp(grid, times, trajectory.positions[:, 1]),
                grid]
    best = np.inf
    for s in key_slabs:
        inside = np.all(pts @ s.constraints[:, :3].T <= s.constraints[:, 3] + tol, axis=1)
        if inside.any():
            best = min(best, float(grid[np.argmax(inside)]))
    return best


def door_open_times(slabs: List[SpacetimeSlab], trajectory: PlannedTrajectory) -> dict:
    """{door mode: time its key is picked up} for every door in `slabs` whose key region the robot enters."""
    out = {}
    for key_mode, door_mode in DOOR_OF_KEY.items():
        keys = [s for s in slabs if s.mode == key_mode]
        if keys and any(s.mode == door_mode for s in slabs):
            t = key_pickup_time(trajectory, keys)
            if np.isfinite(t):
                out[door_mode] = t
    return out


def _slab_mesh(slab: SpacetimeSlab):
    """3D vertices for one slab's polytope, via HalfspaceIntersection + ConvexHull."""
    A_xyt = slab.constraints[:, :3]
    c = slab.constraints[:, 3]
    t_mid = 0.5 * (slab.t_start + slab.t_end)
    center_mid = 0.5 * (slab.center_start + slab.center_end)
    guess = np.array([center_mid[0], center_mid[1], t_mid])
    interior = geometry.find_interior_point(A_xyt, c, guess, 3)
    if interior is None:
        for scale in (0.5, 0.2, 0.05):
            for _ in range(10):
                cand = guess + scale * (np.random.rand(3) - 0.5)
                interior = geometry.find_interior_point(A_xyt, c, cand, 3)
                if interior is not None:
                    break
            if interior is not None:
                break
    if interior is None:
        # fallback: Chebyshev-centre LP for the interior point
        interior = geometry.chebyshev_center(A_xyt, c)
    if interior is None:
        return None
    try:
        verts = geometry.polytope_vertices(A_xyt, c, interior)
    except Exception:
        return None
    if verts.shape[0] < 4:
        return None
    return geometry.convex_hull_mesh3d(verts)


def _wireframe_trace(mesh, name: str, color: str, width: int = 3, dash: str = "solid"):
    """Line trace of the real polytope edges of `mesh` (triangulation diagonals of flat faces are dropped: edges
    between triangles with |n1 . n2| ~ 1, tolerance 1e-3)."""
    x, y, z, tri = mesh
    verts = np.stack([x, y, z], axis=1)
    normals = []
    for a, b, c in tri:
        n = np.cross(verts[b] - verts[a], verts[c] - verts[a])
        norm = np.linalg.norm(n)
        normals.append(n / norm if norm > 1e-12 else n)

    edge_triangles: dict = {}
    for ti, (a, b, c) in enumerate(tri):
        for u, v in ((a, b), (b, c), (c, a)):
            key = (min(int(u), int(v)), max(int(u), int(v)))
            edge_triangles.setdefault(key, []).append(ti)

    xs, ys, zs = [], [], []
    for (u, v), tri_idxs in edge_triangles.items():
        if len(tri_idxs) == 2 and abs(np.dot(normals[tri_idxs[0]], normals[tri_idxs[1]])) > 1 - 1e-3:
            continue  # coplanar: triangulation diagonal
        xs += [x[u], x[v], None]
        ys += [y[u], y[v], None]
        zs += [z[u], z[v], None]
    return go.Scatter3d(
        x=xs, y=ys, z=zs, mode="lines", line=dict(color=color, width=width, dash=dash), name=name,
    )


def _add_bounding_slab_traces(
    fig: go.Figure, bounding_slabs: List[SpacetimeSlab], label_prefix: str = "bounding cone",
) -> None:
    """Wireframe overlays (`bounding_slabs`) on the tubes, labelled `label_prefix` (e.g. a bounding cone or an eroded
    key region)."""
    seen_modes = set()
    for slab in bounding_slabs:
        mesh = _slab_mesh(slab)
        if mesh is None:
            continue
        show_legend = _tube_legend_name(slab.mode) not in seen_modes  # modes sharing a legend name share one row
        seen_modes.add(_tube_legend_name(slab.mode))
        fig.add_trace(
            _wireframe_trace(mesh, f"{label_prefix}: {_tube_legend_name(slab.mode)}", _overlay_color(slab.mode))
            .update(legendgroup=f"bound-{slab.mode}", showlegend=show_legend)
        )


def render_obstacle_prediction_3d(
    output_path: str,
    scenario: ScenarioConfig,
    slabs: List[SpacetimeSlab],
    t_horizon: float,
    bounding_slabs: Optional[List[SpacetimeSlab]] = None,
    calibration_coarse: Optional[np.ndarray] = None,  # (n_trajectories, n_future_coarse, 2),
    # world-frame calibration points, column k at tau_grid[k]
    bounding_slabs_label_prefix: str = "bounding cone",
    title: str = "Obstacle prediction tube",
    grey_tube: bool = False,  # palette exemption (rule 6): draw the obstacle tube in `pal.TUBE_GREY`, not its gradient
) -> None:
    """Obstacle prediction tubes with start and goal, before planning, plus the obstacle's footprint at t = 0. Optional
    `bounding_slabs` (the simplified regions passed to the planner) are drawn as wireframes."""
    fig = go.Figure()

    verts2d = geometry.rotate_translate(
        scenario.obstacle_vertices_local, scenario.obstacle_initial_heading, scenario.obstacle_initial_position,
    )
    n = verts2d.shape[0]
    fig.add_trace(
        go.Mesh3d(
            x=verts2d[:, 0], y=verts2d[:, 1], z=np.zeros(n),
            i=np.zeros(n - 2, dtype=int), j=np.arange(1, n - 1), k=np.arange(2, n),  # fan triangulation
            color=pal.OBSTACLE, opacity=0.9, name="known obstacle position (t=0, exact)", flatshading=True,
        )
    )

    seen_modes = set()
    t_max = _tube_t_max(slabs)
    for slab in slabs:
        mesh = _slab_mesh(slab)
        if mesh is None:
            continue
        show_legend = _tube_legend_name(slab.mode) not in seen_modes  # modes sharing a legend name share one row
        seen_modes.add(_tube_legend_name(slab.mode))
        fig.add_trace(
            _slab_mesh3d(mesh, slab.mode, 0.35, t_max, flat_color=pal.TUBE_GREY if grey_tube else None,
                         name=_tube_legend_name(slab.mode), legendgroup=slab.mode, showlegend=show_legend)
        )
        edge = _slab_edge_color(slab.mode)
        if edge is None and grey_tube and pal.slab_class(slab.mode) == "obstacle_tube":
            edge = pal.TUBE_GREY_EDGE  # palette exemption (rule 6): the grey tube gets a solid darker-grey outline
        if edge is not None:  # a prediction tube has no frame; the fixed regions (door, key, wall) do
            fig.add_trace(
                _wireframe_trace(mesh, name=f"{_tube_legend_name(slab.mode)} edges", color=edge)
                .update(legendgroup=slab.mode, showlegend=False, hoverinfo="skip")
            )

    if bounding_slabs is not None:
        _add_bounding_slab_traces(fig, bounding_slabs, label_prefix=bounding_slabs_label_prefix)

    if calibration_coarse is not None:
        n_traj, n_coarse, _ = calibration_coarse.shape
        fig.add_trace(
            go.Scatter3d(
                x=calibration_coarse[:, :, 0].reshape(-1), y=calibration_coarse[:, :, 1].reshape(-1),
                z=np.tile(scenario.tau_grid[:n_coarse], n_traj),
                mode="markers", marker=dict(size=2, color=pal.DATA, opacity=0.5),
                name="calibration datapoints",
            )
        )

    fig.add_trace(
        go.Scatter3d(
            x=[scenario.start[0], scenario.goal[0]], y=[scenario.start[1], scenario.goal[1]], z=[0, t_horizon],
            mode="markers+text", marker=dict(size=6, color=[pal.START, pal.GOAL]),
            text=["start", "goal"], textposition="top center", name="start / goal", showlegend=False,
        )
    )

    fig.update_layout(
        title=title,
        scene=dict(xaxis_title=X_LABEL, yaxis_title=Y_LABEL, zaxis_title=T_LABEL, aspectmode="cube"),
        legend=dict(itemsizing="constant"),
        margin=dict(l=0, r=0, t=40, b=0),
    )
    fig.write_html(output_path, include_plotlyjs=True, full_html=True)

    def _scene():
        from .scene_viz import scene_from_toy

        return scene_from_toy(scenario, None, slabs, None, t_horizon=t_horizon, title=title, grey_tube=grey_tube)

    _write_cube_png(output_path, _scene)


def _cell_mesh_3d(A: np.ndarray, b: np.ndarray):
    """3D vertices of one free cell (Chebyshev-centre interior point, HalfspaceIntersection, ConvexHull)."""
    interior = geometry.chebyshev_center(A, b)
    if interior is None:
        return None
    try:
        verts = geometry.polytope_vertices(A, b, interior)
    except Exception:
        return None
    if verts.shape[0] < 4:
        return None
    return geometry.convex_hull_mesh3d(verts)


# categorical colours for the free cells, cycled


def render_free_space_partition_3d(
    output_path: str,
    scenario: ScenarioConfig,
    slabs: List[SpacetimeSlab],
    raw_gcs,
    t_horizon: float,
    grey_tube: bool = False,  # palette exemption (rule 6): the obstacle tube in grey
    cell_outline: bool = True,  # outline the free cells (HTML only)
) -> int:
    """Free-space decomposition `raw_gcs` as one 3D HTML: every cell as a translucent mesh, with the obstacle tube.
    Returns the number of cells drawn (degenerate cells are skipped)."""
    fig = go.Figure()

    seen_modes = set()
    tube_edges = []
    t_max = _tube_t_max(slabs)
    for slab in slabs:
        mesh = _slab_mesh(slab)
        if mesh is None:
            continue
        show_legend = _tube_legend_name(slab.mode) not in seen_modes  # modes sharing a legend name share one row
        seen_modes.add(_tube_legend_name(slab.mode))
        fig.add_trace(
            _slab_mesh3d(mesh, slab.mode, 0.55, t_max, flat_color=pal.TUBE_GREY if grey_tube else None,
                         name=_tube_legend_name(slab.mode), legendgroup=slab.mode, showlegend=show_legend)
        )
        edge = _slab_edge_color(slab.mode)
        if edge is None and grey_tube and pal.slab_class(slab.mode) == "obstacle_tube":
            edge = pal.TUBE_GREY_EDGE  # palette exemption (rule 6): the grey tube gets a solid darker-grey outline
        if edge is not None:  # fixed regions keep a frame, a prediction tube has none
            tube_edges.append(  # added after the free cells, so the outline sits on top of every fill
                _wireframe_trace(mesh, name=f"{_tube_legend_name(slab.mode)} edges", color=edge, dash="solid")
                .update(legendgroup=slab.mode, showlegend=False, hoverinfo="skip")
            )
    for trace in tube_edges:  # tube fill < outline < free cells
        fig.add_trace(trace)

    n_drawn = 0
    for i, vertex in enumerate(raw_gcs.vertices):
        hpolytope = vertex.set if hasattr(vertex, "set") else vertex
        mesh = _cell_mesh_3d(hpolytope.A, hpolytope.b)
        if mesh is None:
            continue
        x, y, z, tri = mesh
        color = FREE_CELL_PALETTE[i % len(FREE_CELL_PALETTE)]
        fig.add_trace(
            go.Mesh3d(
                x=x, y=y, z=z, i=tri[:, 0], j=tri[:, 1], k=tri[:, 2],
                color=color, opacity=0.3,
                name=f"free cell {i}", showlegend=False, flatshading=True,
                hoverinfo="name",
            )
        )
        # cell outline in the fill colour
        if cell_outline:
            fig.add_trace(
                _wireframe_trace(mesh, name=f"free cell {i} edges", color=color, dash="solid")
                .update(showlegend=False, hoverinfo="skip")
            )
        n_drawn += 1

    fig.add_trace(
        go.Scatter3d(
            x=[scenario.start[0], scenario.goal[0]], y=[scenario.start[1], scenario.goal[1]], z=[0, t_horizon],
            mode="markers+text", marker=dict(size=6, color=[pal.START, pal.GOAL]),
            text=["start", "goal"], textposition="top center", name="start / goal", showlegend=False,
        )
    )

    fig.update_layout(
        title=None,
        scene=dict(xaxis_title=X_LABEL, yaxis_title=Y_LABEL, zaxis_title=T_LABEL, aspectmode="cube"),
        legend=dict(itemsizing="constant"),
        margin=dict(l=0, r=0, t=40, b=0),
    )
    fig.write_html(output_path, include_plotlyjs=True, full_html=True)

    def _scene():
        from .scene_viz import Region, scene_from_toy

        sc = scene_from_toy(scenario, None, slabs, None, t_horizon=t_horizon,
                            title="", grey_tube=grey_tube)
        for i, vertex in enumerate(raw_gcs.vertices):
            hp = vertex.set if hasattr(vertex, "set") else vertex
            if hp.A.shape[0] >= 4 and hp.A.shape[1] == 3:
                sc.layers[0].steps[0].regions.append(Region(
                    "cell", [np.hstack([hp.A, np.asarray(hp.b).reshape(-1, 1)])],
                    color=FREE_CELL_PALETTE[i % len(FREE_CELL_PALETTE)]))
        return sc

    _write_cube_png(output_path, _scene)
    return n_drawn


def render_spacetime_plot(
    output_path: str,
    scenario: ScenarioConfig,
    test_traj_fine: Optional[np.ndarray],  # (n_future_fine + 1, 2); None: no obstacle
    slabs: List[SpacetimeSlab],  # spacetime regions drawn as 3D tubes
    trajectory: PlannedTrajectory,
    bounding_slabs: Optional[List[SpacetimeSlab]] = None,  # simplified regions used by the planner,
    # drawn as wireframes
    extra_trajectories: Optional[List[Tuple[str, PlannedTrajectory]]] = None,  # extra (label, trajectory) pairs
    trajectory_label: str = "planned robot trajectory",  # legend label of the primary trajectory
    extra_obstacles: Optional[List[Tuple[np.ndarray, float]]] = None,  # further true obstacles:
    # (fine-grid (n_future_fine + 1, 2), initial heading) each; the heading is unused here
    title: str = "Open Loop",  # headline, `labels.example_title("open", "<Name>")` -> "Open Loop: <Name>-Example"
) -> None:
    fig = go.Figure()
    n_robots = 1 + len(extra_trajectories or [])
    trajectory_label = robot_legend_label(trajectory_label, n_robots)
    extra_trajectories = [(robot_legend_label(l, n_robots), tr) for l, tr in (extra_trajectories or [])]
    # A door is a barrier until its key is picked up (the EARLIEST pickup of any robot shown): its box ends there.
    door_open: dict = {}
    for tr in [trajectory] + [tr for _, tr in extra_trajectories]:
        for d, t_open in door_open_times(slabs, tr).items():
            door_open[d] = min(door_open.get(d, np.inf), t_open)
    all_slabs = list(slabs)  # unclipped, for the static cube (it computes the door openings itself)

    # Open loop: everything ends at the (latest) goal arrival, like the video (`animation_2d.render_animation`) --
    # the plan ends there and nothing certifies the robot standing on the goal afterwards. A robot that never
    # reaches the goal counts with its final sample time. Each robot's own path is cut at its own arrival.
    shown = [trajectory] + [tr for _, tr in (extra_trajectories or [])]
    t_end = max(trajectory_arrival_time(tr, scenario.goal) for tr in shown)
    slabs = [c for c in (clip_slab(s, min(t_end, door_open.get(s.mode, np.inf))) for s in slabs) if c is not None]
    if bounding_slabs is not None:
        bounding_slabs = [c for c in (clip_slab(s, t_end) for s in bounding_slabs) if c is not None]

    def _cut(tr: PlannedTrajectory) -> PlannedTrajectory:
        times, xy = _clip_path(tr.times, tr.positions, trajectory_arrival_time(tr, scenario.goal))
        return dataclasses.replace(tr, times=times, positions=xy)

    trajectory = _cut(trajectory)
    extra_trajectories = [(label, _cut(tr)) for label, tr in (extra_trajectories or [])]

    seen_modes = set()
    t_max = _tube_t_max(slabs)
    for slab in slabs:
        mesh = _slab_mesh(slab)
        if mesh is None:
            continue
        show_legend = _tube_legend_name(slab.mode) not in seen_modes  # modes sharing a legend name share one row
        seen_modes.add(_tube_legend_name(slab.mode))
        fig.add_trace(
            _slab_mesh3d(mesh, slab.mode, 0.3, t_max, name=_tube_legend_name(slab.mode),
                         legendgroup=slab.mode, showlegend=show_legend)
        )
        edge = _slab_edge_color(slab.mode)
        if edge is not None:  # a prediction tube has no frame; the fixed regions (door, key, wall) do
            fig.add_trace(
                _wireframe_trace(mesh, name=f"{_tube_legend_name(slab.mode)} edges", color=edge)
                .update(legendgroup=slab.mode, showlegend=False, hoverinfo="skip")
            )
        # "D1"/"D2" label at the centre of each named door box, at mid-horizon
        if slab.mode.startswith("door_"):
            cx, cy = slab.center_start[0], slab.center_start[1]
            fig.add_trace(
                go.Scatter3d(
                    x=[cx], y=[cy], z=[0.5 * (slab.t_start + slab.t_end)],
                    mode="text", text=[_tube_legend_name(slab.mode)],
                    # black: 3D text faces the camera and may land on the white background
                    textfont=dict(size=16, color="black"),
                    legendgroup=slab.mode, showlegend=False, hoverinfo="skip",
                )
            )

    if bounding_slabs is not None:
        _add_bounding_slab_traces(fig, bounding_slabs)

    if test_traj_fine is not None:
        fine_times, obs_xy = _clip_path(scenario.dt_fine * np.arange(scenario.n_future_fine + 1), test_traj_fine, t_end)
        fig.add_trace(
            go.Scatter3d(
                x=obs_xy[:, 0], y=obs_xy[:, 1], z=fine_times,
                mode="lines", line=dict(color=pal.OBSTACLE, width=6), name="true obstacle trajectory",
                legendgroup="true_obstacles",
            )
        )
    if extra_obstacles:
        for i, (traj_fine, _initial_heading) in enumerate(extra_obstacles):
            extra_fine_times, extra_xy = _clip_path(
                scenario.dt_fine * np.arange(scenario.n_future_fine + 1), traj_fine, t_end)
            fig.add_trace(
                go.Scatter3d(
                    x=extra_xy[:, 0], y=extra_xy[:, 1], z=extra_fine_times,
                    mode="lines", line=dict(color=pal.OBSTACLE, width=6), name="true obstacle trajectory",
                    legendgroup="true_obstacles", showlegend=(test_traj_fine is None and i == 0),
                )
            )

    primary_duration, primary_length = _trajectory_stats(trajectory, scenario.goal)
    robot_name = f"{trajectory_label} (t={primary_duration:.2f}s, d={primary_length:.2f} units)"
    goal_ts = [trajectory_arrival_time(tr, scenario.goal) for tr in [trajectory] + [tr for _, tr in extra_trajectories]
               if reaches_goal(tr, scenario.goal)]  # one goal star per robot that reaches it, at its arrival
    if trajectory.is_placeholder:
        robot_name += " (PLACEHOLDER — not planned)"
    fig.add_trace(
        go.Scatter3d(
            x=trajectory.positions[:, 0], y=trajectory.positions[:, 1], z=trajectory.times,
            mode="lines+markers",
            # robot colour; a placeholder (not planned) trajectory is dotted instead of solid
            line=dict(color=pal.ROBOT, width=6, dash="dot" if trajectory.is_placeholder else "solid"),
            marker=dict(size=2),
            name=robot_name,
        )
    )

    max_t = trajectory.times[-1]
    for i, (label, extra_traj) in enumerate(extra_trajectories or []):
        duration, length = _trajectory_stats(extra_traj, scenario.goal)
        name = f"{label} (t={duration:.2f}s, d={length:.2f} units)"
        name += " (PLACEHOLDER — not planned)" if extra_traj.is_placeholder else ""
        fig.add_trace(
            go.Scatter3d(
                x=extra_traj.positions[:, 0], y=extra_traj.positions[:, 1], z=extra_traj.times,
                mode="lines+markers",
                line=dict(
                    # same colour as the primary robot, told apart by the line style (placeholder: dotted)
                    color=pal.ROBOT, width=6,
                    dash="dot" if extra_traj.is_placeholder else _extra_trajectory_dash(i),
                ),
                marker=dict(size=2),
                name=name,
            )
        )
        max_t = max(max_t, extra_traj.times[-1])

    goal_ts = sorted(set(round(z, 6) for z in goal_ts)) or [t_end]  # nobody arrives: one star at the end
    fig.add_trace(
        go.Scatter3d(
            x=[scenario.start[0]] + [scenario.goal[0]] * len(goal_ts),
            y=[scenario.start[1]] + [scenario.goal[1]] * len(goal_ts), z=[0] + goal_ts,
            mode="markers+text", marker=dict(size=6, color=[pal.START] + [pal.GOAL] * len(goal_ts)),
            text=["start"] + ["goal"] * len(goal_ts), textposition="top center", name="start / goal",
            showlegend=False,
        )
    )

    fig.update_layout(
        title=title + (" — robot trajectory is a PLACEHOLDER" if trajectory.is_placeholder else ""),
        scene=dict(xaxis_title=X_LABEL, yaxis_title=Y_LABEL, zaxis_title=T_LABEL, aspectmode="cube"),
        legend=dict(itemsizing="constant"),
        margin=dict(l=0, r=0, t=40, b=0),
    )
    fig.write_html(output_path, include_plotlyjs=True, full_html=True)

    def _scene():
        from .scene_viz import scene_from_toy

        return scene_from_toy(scenario, test_traj_fine, all_slabs, trajectory, extra_trajectories, trajectory_label,
                              extra_obstacles, title=title)

    _write_cube_png(output_path, _scene)
