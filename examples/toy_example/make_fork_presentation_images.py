"""Four images of the pipeline on the fork dataset (Fig. 7.1), all with the same camera and frame:

  1. `01_calibration_polytopes.png`  calibration data and calibrated polytopes at each anchor;
  2. `02_tube_construction.png`     forward propagation into one slab per interval;
  3. `03_footprint_inflation.png`   the tube before and after dilation by the footprint circumradius (5.24);
  4. `04_planned_trajectory.png`    the planned trajectory in the dilated tube.

Built with the pipeline's own functions (forward-only, 4 facets, dijkstra-flow). Images 1-3 use the grey tube of the
palette exemption (rule 6).

    python -m examples.toy_example.make_fork_presentation_images
    python -m examples.toy_example.make_fork_presentation_images --only 1 2 3      # skip planning (image 4)
    python -m examples.toy_example.make_fork_presentation_images --n-facets 10000  # unsimplified polytopes
"""
from __future__ import annotations

import argparse
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgba
from matplotlib.legend_handler import HandlerBase
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy.spatial import ConvexHull

from conformal_gcs import geometry
from conformal_gcs.conformal.calibration import CalibratedShape, simplify_shape
from conformal_gcs.conformal.pipeline import place_interval_shapes_at_instance
from conformal_gcs.conformal.regularity import fixed_bridging_regularity, fixed_regularity
from conformal_gcs.conformal.spacetime_obstacle import SpacetimeSlab, assemble_union_forward_only
from conformal_gcs.planning.gcs_backend import AugmentedGCSPlanner
from conformal_gcs.visualization import palette as pal
from conformal_gcs.visualization.spacetime_plot_3d import _slab_mesh, trajectory_arrival_time

from .fork_scenario import SCENARIO, run_fork_pipeline_option3
from .run_common import DEFAULT_PLANNER_KWARGS
from .scenario import L_FWD

OUTPUT_DIR = Path(__file__).resolve().parents[2] / "outputs" / "fork_presentation"
UNSIMPLIFIED = 10_000  # `simplify_shape` leaves any shape with <= this many facets unchanged
# palette exemption (rule 6): data -> grey polytopes and tube -> dilated tube in the gradient
DATA_COLOR = pal.DATA
GREY = pal.TUBE_GREY
OUTLINE = pal.TUBE_GREY_EDGE  # the grey outline of the grey tube (same as in the partition figures)
INFLATED_ALPHA = 0.28  # fill opacity of the dilated tube in image 3
TUBE_LEGEND_COLOR = pal.tube_hex("obstacle", 0.5)  # legend swatch of the gradient


def tube_color(t: float, tmax: float) -> str:
    """Obstacle-tube gradient colour at time `t` (0 = start, `tmax` = end of the horizon)."""
    return pal.tube_hex("obstacle", t / tmax)
VIEW = dict(elev=24, azim=-40)  # one camera for all four images; a little more from the x axis than from y
FIG_SIZE = (11, 10.6)  # inches; with FIGURE DPI below the canvas is the same size for all four images
AXES_RECT = [0.0, 0.27, 0.90, 0.73]  # the 3D axes rectangle in figure fractions: room on the right for the time
# axis labels and the legend
ZOOM = 1.15  # box zoom, the same for all four
FOREGROUND = 5  # zorder of lines/points drawn on top of the translucent tubes


# ---------------------------------------------------------------------------
# Building the pieces with the pipeline's own functions
# ---------------------------------------------------------------------------

def place_and_assemble(ref, n_facets: int, inflate: bool):
    """`(world_predictor, world_shapes, slabs)` as in `pipeline._finish_pipeline_forward_only`; `inflate=False` uses a
    point footprint (no dilation). `world_shapes[t]` are rotated residual-space polytopes (add the mean for world
    coordinates)."""
    scenario = SCENARIO if inflate else replace(SCENARIO, obstacle_vertices_local=np.zeros((1, 2)))
    shapes = {t: {name: simplify_shape(s, n_facets) for name, s in per.items()} for t, per in ref.timestep_shapes.items()}
    regularity = fixed_regularity(scenario, shapes, L_FWD, 0.0)  # L_back unused
    bridging = fixed_bridging_regularity(scenario, shapes, L_FWD, 0.0)
    world_pred, placed = place_interval_shapes_at_instance(
        ref.predictor, {t: (sh, {}) for t, sh in shapes.items()},
        scenario.obstacle_initial_position, scenario.obstacle_initial_heading,
    )
    world_shapes = {t: left for t, (left, _right) in placed.items()}
    slabs = assemble_union_forward_only(scenario, world_pred, world_shapes, regularity, bridging)
    return world_pred, world_shapes, slabs


def polytope_xy(shape: CalibratedShape, center: np.ndarray) -> np.ndarray:
    """Counter-clockwise world-frame vertices of a calibrated polytope (residual space + `center`)."""
    verts = geometry.polytope_vertices(shape.A, shape.b, shape.interior_point)
    return verts[ConvexHull(verts).vertices] + center


def world_points(ref, world_pred) -> Dict[str, Dict[str, np.ndarray]]:
    """`{set: {branch: (N, T, 2)}}` calibration residuals in WORLD coordinates: the mean prediction plus the
    residual, rotated into the instance's frame (the same placement the polytopes get)."""
    heading = SCENARIO.obstacle_initial_heading
    out: Dict[str, Dict[str, np.ndarray]] = {}
    for label, by_mode in (("Dcal1", ref.Z_cal_1_by_mode), ("Dcal2", ref.Z_cal_2_by_mode)):
        out[label] = {}
        for branch, Z in by_mode.items():
            n, T, _ = Z.shape
            pts = np.zeros_like(Z)
            for j in range(T):
                pts[:, j, :] = geometry.rotate_translate(Z[:, j, :], heading, world_pred.mean_future[j])
            out[label][branch] = pts
    return out


def draw_data_points(ax, ref, world_pred, shapes, tau, zorder: float) -> None:
    """The calibration data (Dcal,1 and Dcal,2, every branch) at each calibrated timestep, in the data colour."""
    pts = world_points(ref, world_pred)
    for j in shapes:
        P = np.concatenate([Pb[:, j, :] for by in pts.values() for Pb in by.values()])
        ax.scatter(P[:, 0], P[:, 1], np.full(len(P), tau[j]), s=22, color=DATA_COLOR, depthshade=False, zorder=zorder)


# ---------------------------------------------------------------------------
# Drawing helpers
# ---------------------------------------------------------------------------

def slab_faces(slab: SpacetimeSlab) -> List[Tuple[np.ndarray, np.ndarray]]:
    """One ordered polygon per facet of a slab (vertices from `_slab_mesh`, de-duplicated, triangles grouped by facet
    plane)."""
    mesh = _slab_mesh(slab)
    if mesh is None:
        return []
    x, y, z, _tri = mesh
    verts = np.unique(np.round(np.column_stack([x, y, z]), 6), axis=0)
    if len(verts) < 4:
        return []
    try:
        hull = ConvexHull(verts)
    except Exception:
        return []
    groups: Dict[tuple, set] = {}
    for simplex, eq in zip(hull.simplices, hull.equations):
        groups.setdefault(tuple(np.round(eq, 4)), set()).update(int(i) for i in simplex)
    faces = []
    for key, idx in groups.items():
        pts = verts[sorted(idx)]
        if len(pts) < 3:
            continue
        n = np.asarray(key[:3], dtype=float)
        n = n / np.linalg.norm(n)
        c = pts.mean(axis=0)
        u = pts[0] - c
        u = u - n * (u @ n)
        if np.linalg.norm(u) < 1e-12:
            continue
        u = u / np.linalg.norm(u)
        v = np.cross(n, u)
        faces.append((pts[np.argsort(np.arctan2((pts - c) @ v, (pts - c) @ u))], n))  # (polygon, outward normal)
    return faces


def _eye_direction() -> np.ndarray:
    """Unit vector from the scene towards the camera (matplotlib's elev/azim convention)."""
    e, a = np.deg2rad(VIEW["elev"]), np.deg2rad(VIEW["azim"])
    return np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])


def add_slab(ax, slab: SpacetimeSlab, color: str, face_alpha: float, edge_color: str = None,
             edge_alpha: float = 0.9, linewidth: float = 0.8, linestyle: str = "-", zorder: int = 1,
             facing: str = None) -> None:
    """Draws a slab's facets; `facing` "back"/"front" draws only those turned away from/towards the camera, so that
    objects inside can be layered in between."""
    faces = slab_faces(slab)
    if facing is not None:
        eye = _eye_direction()
        scale = getattr(ax, "data_scale", np.ones(3))
        keep = []
        for pts, n in faces:
            n_plot = np.asarray(n, dtype=float) / scale  # normals transform with the inverse of the axis scaling
            keep.append(pts if (float(n_plot @ eye) > 0.0) == (facing == "front") else None)
        faces = [(f, None) for f in keep if f is not None]
    if not faces:
        return
    ax.add_collection3d(Poly3DCollection(
        [f for f, _n in faces], facecolors=to_rgba(color, face_alpha),
        edgecolors=to_rgba(edge_color or color, edge_alpha), linewidths=linewidth, linestyles=linestyle,
        zorder=zorder,
    ))


def add_polygon(ax, xy: np.ndarray, z: float, face: str, face_alpha: float, edge: str, linewidth: float = 1.4,
                linestyle: str = "-", zorder: int = 2) -> None:
    pts = np.column_stack([xy, np.full(len(xy), z)])
    ax.add_collection3d(Poly3DCollection(
        [pts], facecolors=to_rgba(face, face_alpha) if face else (0, 0, 0, 0),
        edgecolors=edge, linewidths=linewidth, linestyles=linestyle, zorder=zorder,
    ))


def setup_axes(xlim: Tuple[float, float], ylim: Tuple[float, float], tmax: float, title: str):
    """The common frame of all four images (figure size, axes, limits, aspect, zoom, camera, ticks)."""
    fig = plt.figure(figsize=FIG_SIZE)
    ax = fig.add_axes(AXES_RECT, projection="3d")
    ax.computed_zorder = False  # draw in the order given, so points/lines stay visible on top of translucent tubes
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_zlim(0.0, tmax)
    xr, yr = xlim[1] - xlim[0], ylim[1] - ylim[0]
    box = (xr, yr, 0.62 * max(xr, yr))
    ax.set_box_aspect(box, zoom=ZOOM)
    ax.data_scale = np.array([box[0] / xr, box[1] / yr, box[2] / tmax])  # data -> plotted units, per axis
    ax.view_init(**VIEW)
    ax.set_xlabel("x in m", fontsize=24, labelpad=18)
    ax.set_ylabel("y in m", fontsize=24, labelpad=18)
    ax.set_zlabel("t in s", fontsize=24, labelpad=22)
    ax.set_xticks([int(v) for v in np.arange(0, xlim[1] + 1e-9, 5)])  # integer ticks: identical labels on all images
    ax.set_yticks([int(v) for v in np.arange(0, ylim[1] + 1e-9, 5)])
    tau = np.asarray(SCENARIO.tau_grid, dtype=float)
    ax.set_zticks([0.0] + [float(t) for t in tau])
    ax.set_zticklabels(["0"] + [f"{t:.2f}" for t in tau])
    ax.tick_params(labelsize=20, pad=8)
    ax.tick_params(axis="z", labelsize=20, pad=16)
    for pane in (ax.xaxis, ax.yaxis, ax.zaxis):
        pane.pane.set_facecolor((1, 1, 1, 0))
    return fig, ax


class GradientSwatch(Patch):
    """Legend handle drawn as a box filled with the obstacle-tube gradient (see `HandlerGradient`)."""


class HandlerGradient(HandlerBase):
    """Draws a `GradientSwatch` as a row of thin boxes along the obstacle-tube gradient (first colour at the left)."""

    def __init__(self, alpha: float = 0.6, n: int = 32, **kw):
        super().__init__(**kw)
        self.alpha, self.n = alpha, n

    def create_artists(self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans):
        w = width / self.n

        def blended(k: int):  # the translucent tube colour pre-blended with white: opaque boxes, no overlap seams
            r, g, b, _ = to_rgba(pal.tube_hex("obstacle", k / (self.n - 1)))
            return tuple(self.alpha * c + (1.0 - self.alpha) for c in (r, g, b))

        return [Rectangle((xdescent + k * w, ydescent), w * 1.05, height, transform=trans, linewidth=0,
                          facecolor=blended(k))
                for k in range(self.n)]


def finish(fig, ax, handles, path: Path, ncol: int = 2) -> None:
    fig.legend(handles=handles, loc="lower center", ncol=1, fontsize=22, framealpha=0.95,  # one column: long entries
               bbox_to_anchor=(0.5, 0.0), handler_map={GradientSwatch: HandlerGradient()})
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, facecolor="white")  # NO bbox_inches="tight": that would crop each image differently
    plt.close(fig)
    print(f"    wrote {path}", flush=True)


def tube_limits(slabs: List[SpacetimeSlab], pad: float = 0.8) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    xs, ys = [], []
    for s in slabs:
        mesh = _slab_mesh(s)
        if mesh is not None:
            xs.append(np.asarray(mesh[0]))
            ys.append(np.asarray(mesh[1]))
    xs, ys = np.concatenate(xs), np.concatenate(ys)
    return (float(xs.min() - pad), float(xs.max() + pad)), (float(ys.min() - pad), float(ys.max() + pad))


# ---------------------------------------------------------------------------
# The four images
# ---------------------------------------------------------------------------

def image1(ref, n_facets, tau, _lims, tmax) -> None:
    world_pred, shapes, _slabs = place_and_assemble(ref, n_facets, inflate=False)

    polys = {(j, name): polytope_xy(shape, world_pred.mean_future[j]) for j, per in shapes.items() for name, shape in per.items()}
    fig, ax = setup_axes(*_lims, tmax, "Calibration data and calibrated conformal-prediction polytopes")

    for (j, name), xy in polys.items():
        add_polygon(ax, xy, tau[j], GREY, 0.85, OUTLINE, 1.4, zorder=1)  # grey with the grey outline
        c = xy.mean(axis=0)  # faint drop line to the floor: where in the x-y plane this polytope sits
        ax.plot([c[0], c[0]], [c[1], c[1]], [0.0, tau[j]], color="gray", linestyle=":", linewidth=0.8, alpha=0.6, zorder=0)
    draw_data_points(ax, ref, world_pred, shapes, tau, zorder=FOREGROUND)

    handles = [
        Line2D([], [], marker="o", linestyle="", color=DATA_COLOR, markersize=16, label="calibration data"),
        Patch(facecolor=GREY, edgecolor=OUTLINE, label="calibrated conformal-prediction polytope"),
    ]
    finish(fig, ax, handles, OUTPUT_DIR / "01_calibration_polytopes.png", ncol=2)
    print(f"    ({len(polys)} polytopes at {len(shapes)} timesteps)")


def image2(ref, n_facets, tau, lims, tmax) -> None:
    world_pred, shapes, slabs = place_and_assemble(ref, n_facets, inflate=False)
    fig, ax = setup_axes(*lims, tmax, "Polytopes are propagated forward in time into a tube")
    # the polytopes lie inside the tube: back facets, polytopes, front facets
    for s_ in slabs:
        add_slab(ax, s_, GREY, 0.30, edge_color=OUTLINE, edge_alpha=0.7, linewidth=0.7, zorder=1, facing="back")
    for j, per in shapes.items():
        for name, shape in per.items():
            add_polygon(ax, polytope_xy(shape, world_pred.mean_future[j]), tau[j], GREY, 1.0, OUTLINE, 1.4, zorder=2)
    draw_data_points(ax, ref, world_pred, shapes, tau, zorder=2.5)  # on the polytopes, under the front facets
    for s_ in slabs:
        add_slab(ax, s_, GREY, 0.16, edge_color=OUTLINE, edge_alpha=0.7, linewidth=0.7, zorder=3, facing="front")

    handles = [
        Line2D([], [], marker="o", linestyle="", color=DATA_COLOR, markersize=16, label="calibration data"),
        Patch(facecolor=GREY, edgecolor=OUTLINE, label="calibrated polytope"),
        Patch(facecolor=to_rgba(GREY, 0.45), edgecolor=OUTLINE, label="tube: forward propagation"),
    ]
    finish(fig, ax, handles, OUTPUT_DIR / "02_tube_construction.png", ncol=2)


def image3(ref, n_facets, tau, lims, tmax) -> None:
    world_pred, shapes, inner = place_and_assemble(ref, n_facets, inflate=False)
    _wp2, _sh2, outer = place_and_assemble(ref, n_facets, inflate=True)
    fig, ax = setup_axes(*lims, tmax, "Inflation by the obstacle footprint (Minkowski dilation by rho)")
    # back to front: calibration data, footprint, grey conformal tube, dilated tube
    draw_data_points(ax, ref, world_pred, shapes, tau, zorder=1)

    # the footprint that causes the inflation: the obstacle's true pentagon at t = 0 (black outline)
    rho = SCENARIO.obstacle_circumradius
    p0, h0 = np.asarray(SCENARIO.obstacle_initial_position, dtype=float), SCENARIO.obstacle_initial_heading
    pent = geometry.rotate_translate(np.asarray(SCENARIO.obstacle_vertices_local, dtype=float), h0, p0)
    add_polygon(ax, pent, 0.0, pal.OBSTACLE, 0.95, "black", 1.2, zorder=2)

    for s_ in inner:  # the conformal tube itself: grey with the grey outline
        add_slab(ax, s_, GREY, 0.45, edge_color=OUTLINE, edge_alpha=0.9, linewidth=0.8, zorder=3)
    for s_ in outer:  # dilated tube on top, in the gradient with gradient outline
        col = tube_color(0.5 * (s_.t_start + s_.t_end), tmax)
        add_slab(ax, s_, col, INFLATED_ALPHA, edge_color=col, edge_alpha=0.9, linewidth=0.8, zorder=4)

    handles = [
        Line2D([], [], marker="o", linestyle="", color=DATA_COLOR, markersize=16, label="calibration data"),
        Patch(facecolor=to_rgba(GREY, 0.6), edgecolor=OUTLINE, label="conformal tube"),
        GradientSwatch(label=f"inflated tube, dilated by rho = {rho:.1f}"),  # gradient box
        Line2D([], [], marker="p", linestyle="", markerfacecolor=pal.OBSTACLE, markeredgecolor="black",
               markeredgewidth=1.4, markersize=20, label="obstacle footprint at t = 0"),  # pentagon, like the footprint
    ]
    finish(fig, ax, handles, OUTPUT_DIR / "03_footprint_inflation.png", ncol=1)


def plan_trajectory(slabs, t_horizon: float):
    kwargs = dict(DEFAULT_PLANNER_KWARGS)
    kwargs["partition_by_interval"] = True
    kwargs["debug_free_space_snapshots"] = False
    kwargs["debug_output_dir"] = str(OUTPUT_DIR / "free_space_debug")
    t0 = time.time()
    traj = AugmentedGCSPlanner(**kwargs).plan(SCENARIO.start, SCENARIO.goal, SCENARIO.field_bounds, slabs, t_horizon)
    print(f"    planned in {time.time() - t0:.0f}s: arrival t={trajectory_arrival_time(traj, SCENARIO.goal):.2f}s, "
          f"d={np.sum(np.linalg.norm(np.diff(traj.positions, axis=0), axis=1)):.2f} units", flush=True)
    return traj


def image4(ref, n_facets, tau, tmax) -> None:
    _wp, _sh, outer = place_and_assemble(ref, n_facets, inflate=True)
    traj = plan_trajectory(outer, float(SCENARIO.tau_grid[-1]))
    x0, x1, y0, y1 = SCENARIO.field_bounds
    fig, ax = setup_axes((x0, x1), (y0, y1), tmax, "Planned trajectory through the tube")  # == the common frame
    for s_ in outer:  # the inflated tube in the gradient (darker = later), no frame: as in every other planning figure
        add_slab(ax, s_, tube_color(0.5 * (s_.t_start + s_.t_end), tmax), 0.3, edge_alpha=0.0, linewidth=0.0, zorder=1)
    P, T = traj.positions, traj.times
    ax.plot(P[:, 0], P[:, 1], T, color=pal.ROBOT, linewidth=3.2, zorder=FOREGROUND)
    # plot markers with clipping off (scatter markers were clipped at the 3D box)
    ax.plot([SCENARIO.start[0]], [SCENARIO.start[1]], [0.0], marker="*", markersize=18, color=pal.START,
            linestyle="", clip_on=False, zorder=FOREGROUND + 1)
    ax.plot([SCENARIO.goal[0]], [SCENARIO.goal[1]], [trajectory_arrival_time(traj, SCENARIO.goal)], marker="*", markersize=18,
            markerfacecolor=pal.GOAL, markeredgecolor="black", linestyle="", clip_on=False, zorder=FOREGROUND + 1)
    handles = [
        Line2D([], [], color=pal.ROBOT, linewidth=3.2,
               label=f"planned trajectory"),
        GradientSwatch(label=f"inflated tube"),
    ]
    finish(fig, ax, handles, OUTPUT_DIR / "04_planned_trajectory.png", ncol=2)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--only", type=int, nargs="+", choices=[1, 2, 3, 4], default=[1, 2, 3, 4],
                   help="which images to make (default: all four; 4 needs the planner)")
    p.add_argument("--n-facets", type=int, default=4,
                   help="facets per polytope (default 4, the pipeline's standard; 10000 = unsimplified)")
    args = p.parse_args()
    sys.stdout.reconfigure(line_buffering=True)

    print("Building the fork pipeline (Option 3, forward-only tube), ~2 min...", flush=True)
    t0 = time.time()
    ref = run_fork_pipeline_option3(n_facets=UNSIMPLIFIED, verbose=False)
    print(f"    done in {time.time() - t0:.0f}s ({len(ref.slabs)} unsimplified slabs, "
          f"coverage on fresh data {ref.empirical_coverage:.3f})", flush=True)

    tau = np.asarray(SCENARIO.tau_grid, dtype=float)
    tmax = float(tau[-1])
    x0, x1, y0, y1 = SCENARIO.field_bounds
    lims = ((x0, x1), (y0, y1))  # ONE frame for all four images: the whole field

    if 1 in args.only:
        image1(ref, args.n_facets, tau, lims, tmax)
    if 2 in args.only:
        image2(ref, args.n_facets, tau, lims, tmax)
    if 3 in args.only:
        image3(ref, args.n_facets, tau, lims, tmax)
    if 4 in args.only:
        image4(ref, args.n_facets, tau, tmax)
    print(f"\nimages in {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
