"""Interactive 3D view of the pipeline on the fork dataset (Fig. 7.1 as a Plotly figure with step buttons).

Writes `outputs/fork_presentation/pipeline_steps_3d.html`; steps 0-4: data, calibration, propagation, inflation,
planning. Geometry comes from `make_fork_presentation_images.py`.

    python -m examples.toy_example.make_fork_pipeline_3d [--no-plan]
"""
from __future__ import annotations

import argparse
import sys
import time
from typing import List, Tuple

import numpy as np
import plotly.graph_objects as go

from conformal_gcs import geometry
from conformal_gcs.visualization import palette as pal
from conformal_gcs.visualization.labels import T_LABEL, X_LABEL, Y_LABEL
from conformal_gcs.visualization.spacetime_plot_3d import _slab_mesh, _wireframe_trace, trajectory_arrival_time

from .fork_scenario import SCENARIO, run_fork_pipeline_option3
from .make_fork_presentation_images import (
    OUTPUT_DIR, UNSIMPLIFIED, place_and_assemble, plan_trajectory, polytope_xy, world_points,
)

OUTPUT_PATH = OUTPUT_DIR / "pipeline_steps_3d.html"
STEPS = ["0 Data", "1 Calibration", "2 Propagation", "3 Inflation", "4 Planning"]  # button labels; Data is step 0
GREY_TUBE_OPACITY = 0.25
INFLATED_OPACITY = 0.22


def _merge(meshes) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """[(x, y, z, tri), ...] -> one mesh."""
    X, Y, Z, T, off = [], [], [], [], 0
    for x, y, z, tri in meshes:
        X.append(np.asarray(x, float)), Y.append(np.asarray(y, float)), Z.append(np.asarray(z, float))
        T.append(np.asarray(tri) + off)
        off += len(x)
    return np.concatenate(X), np.concatenate(Y), np.concatenate(Z), np.concatenate(T)


def _mesh_trace(mesh, name: str, color: str, opacity: float, vertexcolor=None, legendgroup: str = None) -> go.Mesh3d:
    x, y, z, tri = mesh
    kw = dict(vertexcolor=vertexcolor) if vertexcolor is not None else {}
    return go.Mesh3d(x=x, y=y, z=z, i=tri[:, 0], j=tri[:, 1], k=tri[:, 2], color=color, opacity=opacity,
                     flatshading=True, name=name, showlegend=True, legendgroup=legendgroup or name,
                     hoverinfo="skip", **kw)


def _polygon_mesh(xy: np.ndarray, z: float):
    """Fan triangulation of a convex polygon at height z."""
    n = len(xy)
    tri = np.array([[0, i, i + 1] for i in range(1, n - 1)])
    return xy[:, 0], xy[:, 1], np.full(n, z), tri


def _polygon_outline(polys: List[Tuple[np.ndarray, float]], name: str, color: str, width: int, group: str):
    xs, ys, zs = [], [], []
    for xy, z in polys:
        loop = np.vstack([xy, xy[:1]])
        xs += list(loop[:, 0]) + [None]
        ys += list(loop[:, 1]) + [None]
        zs += [z] * len(loop) + [None]
    return go.Scatter3d(x=xs, y=ys, z=zs, mode="lines", line=dict(color=color, width=width), name=name,
                        showlegend=False, legendgroup=group, hoverinfo="skip")


def _slab_layers(slabs, name: str, color: str, opacity: float, tmax: float, gradient: bool, edge: str = None):
    """One merged fill trace (+ one outline trace if `edge`) for all slabs."""
    meshes = [m for m in (_slab_mesh(s) for s in slabs) if m is not None]
    mesh = _merge(meshes)
    vc = None
    if gradient:
        rgb = pal.tube_rgb255("obstacle", mesh[2] / tmax)
        vc = [f"rgb({int(r)},{int(g)},{int(b)})" for r, g, b in rgb]
    traces = [_mesh_trace(mesh, name, color, opacity, vertexcolor=vc, legendgroup=name)]
    if edge is not None:
        xs, ys, zs = [], [], []
        for m in meshes:
            w = _wireframe_trace(m, name, edge)
            xs += list(w.x)
            ys += list(w.y)
            zs += list(w.z)
        traces.append(go.Scatter3d(x=xs, y=ys, z=zs, mode="lines", line=dict(color=edge, width=2), name=name,
                                   showlegend=False, legendgroup=name, hoverinfo="skip"))
    return traces


def build_figure(ref, n_facets: int, plan: bool) -> go.Figure:
    tau = np.asarray(SCENARIO.tau_grid, dtype=float)
    tmax = float(tau[-1])
    world_pred, shapes, inner = place_and_assemble(ref, n_facets, inflate=False)
    _wp, _sh, outer = place_and_assemble(ref, n_facets, inflate=True)

    layers: List[Tuple[int, go.BaseTraceType]] = []  # (step 1..5, trace)

    # 1 Data: every calibration point (Dcal,1 and Dcal,2, all branches) at its anchor, one colour
    pts = world_points(ref, world_pred)
    P, Z = [], []
    for j in shapes:
        Pj = np.concatenate([Pb[:, j, :] for by in pts.values() for Pb in by.values()])
        P.append(Pj)
        Z.append(np.full(len(Pj), tau[j]))
    P, Z = np.concatenate(P), np.concatenate(Z)
    layers.append((1, go.Scatter3d(x=P[:, 0], y=P[:, 1], z=Z, mode="markers", name="calibration data",
                                   marker=dict(size=2.5, color=pal.DATA), hoverinfo="skip")))

    # 2 Calibration: the calibrated polytopes at their anchor times
    polys = [(polytope_xy(shape, world_pred.mean_future[j]), float(tau[j]))
             for j, per in shapes.items() for shape in per.values()]
    name = "calibrated polytopes"
    layers.append((2, _mesh_trace(_merge([_polygon_mesh(xy, z) for xy, z in polys]), name, pal.TUBE_GREY, 0.85)))
    layers.append((2, _polygon_outline(polys, name, pal.TUBE_GREY_EDGE, 4, name)))

    # 3 Propagation: the tube before inflation
    for tr in _slab_layers(inner, "tube: forward propagation", pal.TUBE_GREY, GREY_TUBE_OPACITY, tmax,
                           gradient=False, edge=pal.TUBE_GREY_EDGE):
        layers.append((3, tr))

    # 4 Inflation: the tube inflated by the footprint, and the footprint at t = 0
    rho = SCENARIO.obstacle_circumradius
    for tr in _slab_layers(outer, f"inflated tube (rho = {rho:.1f}, darker = later)", pal.tube_hex("obstacle", 0.5),
                           INFLATED_OPACITY, tmax, gradient=True):
        layers.append((4, tr))
    p0, h0 = np.asarray(SCENARIO.obstacle_initial_position, dtype=float), SCENARIO.obstacle_initial_heading
    pent = geometry.rotate_translate(np.asarray(SCENARIO.obstacle_vertices_local, dtype=float), h0, p0)
    name = "obstacle footprint at t = 0"
    layers.append((4, _mesh_trace(_polygon_mesh(pent, 0.0), name, pal.OBSTACLE, 0.95)))
    layers.append((4, _polygon_outline([(pent, 0.0)], name, "#000000", 3, name)))

    # 5 Planning: the planned trajectory with its start and goal
    if plan:
        traj = plan_trajectory(outer, tmax)
        t_goal = trajectory_arrival_time(traj, SCENARIO.goal)
        layers.append((5, go.Scatter3d(x=traj.positions[:, 0], y=traj.positions[:, 1], z=traj.times, mode="lines",
                                       line=dict(color=pal.ROBOT, width=7), name="planned trajectory",
                                       hoverinfo="skip")))
        layers.append((5, go.Scatter3d(
            x=[SCENARIO.start[0], SCENARIO.goal[0]], y=[SCENARIO.start[1], SCENARIO.goal[1]], z=[0.0, t_goal],
            mode="markers+text", marker=dict(size=6, color=[pal.START, pal.GOAL], line=dict(color="#000000", width=1)),
            text=["start", "goal"], textposition="top center", name="start / goal", showlegend=False,
            hoverinfo="skip")))

    n_steps = max(s for s, _ in layers)
    fig = go.Figure()
    for step, tr in layers:
        tr.visible = step <= 1
        fig.add_trace(tr)
    buttons = [dict(label=STEPS[k - 1], method="restyle", args=[{"visible": [s <= k for s, _ in layers]}])
               for k in range(1, n_steps + 1)]
    x0, x1, y0, y1 = SCENARIO.field_bounds
    fig.update_layout(
        updatemenus=[dict(type="buttons", direction="right", buttons=buttons, active=0, showactive=True,
                          x=0.0, xanchor="left", y=1.0, yanchor="bottom", pad=dict(t=4, b=4))],
        scene=dict(xaxis=dict(title=X_LABEL, range=[x0, x1]), yaxis=dict(title=Y_LABEL, range=[y0, y1]),
                   zaxis=dict(title=T_LABEL, range=[0.0, tmax]), aspectmode="cube"),
        legend=dict(itemsizing="constant"),
        margin=dict(l=0, r=0, t=50, b=0),
        uirevision="pipeline",  # keep the user's camera when a step button changes the visible layers
    )
    return fig


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--no-plan", action="store_true", help="leave out the Planning step (no planner run)")
    p.add_argument("--n-facets", type=int, default=4, help="facets per polytope (default 4, the pipeline's standard)")
    args = p.parse_args()
    sys.stdout.reconfigure(line_buffering=True)

    print("Building the fork pipeline (Option 3, forward-only tube), ~2 min...", flush=True)
    t0 = time.time()
    ref = run_fork_pipeline_option3(n_facets=UNSIMPLIFIED, verbose=False)
    print(f"    done in {time.time() - t0:.0f}s", flush=True)
    fig = build_figure(ref, args.n_facets, plan=not args.no_plan)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(OUTPUT_PATH, include_plotlyjs=True, full_html=True)
    print(f"wrote {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
