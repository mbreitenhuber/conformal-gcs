"""Scene-based figures shared by every example: filmstrip, space-time cube (PNG/PDF + rotatable HTML), time slider.

One neutral description of a scene (`VizScene`) feeds three renderers, so the closed-loop examples (`examples/recursive`)
and the open-loop toy examples (`examples/toy_example`) get identical figures. Each family has an adapter that fills
the description from its own data:

* recursive examples: `examples/recursive/viz_scene.py` (from the scene pickles of `run_recursive`),
* toy examples: `scene_from_toy` below (from the same arguments `render_animation` / `render_spacetime_plot` take).

Renderers
---------
`render_filmstrip`  PNG + PDF: one row per layer (open loop / closed loop / one robot), columns = times.
`render_cube`       PNG + PDF (matplotlib, thesis) and optionally a rotatable Plotly HTML (website).
`render_slider`     one self-contained HTML file: drag a slider (or press play) to move through time. Every frame is
                    pre-computed (`dt` = 0.05 s by default), so scrubbing is smooth; polygons are stored once per
                    (replanning step, time) and shared by all frames that show them.

Colours come from `palette.py` (one colour per object class). A region is a union of convex polytopes in (x, y, t), each
as rows `[ax, ay, at, b]` meaning `ax*x + ay*y + at*t <= b` (the format of `SpacetimeSlab.constraints`).
"""
from __future__ import annotations

import json
import textwrap
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial import HalfspaceIntersection

from .. import geometry
from . import palette as pal
from .labels import T_LABEL, X_LABEL, Y_LABEL, robot_legend_label

GRADIENT_KINDS = ("obstacle", "key_tube")  # prediction tubes: coloured by how far into the future a slice lies
SOLID_KINDS = ("door", "key", "wall", "tube_grey")  # certain, fixed regions: one flat colour; "tube_grey" is the
# palette exemption (rule 6): an obstacle prediction tube drawn flat grey (partition figures)
LEAD_STEP = 1.0  # seconds between the tube slices drawn at one time (filmstrip and slider)
SLIDER_DT = 0.05  # seconds between pre-rendered slider frames (20 frames per simulated second)


# ----------------------------------------------------------------------------- scene description
@dataclass
class Region:
    kind: str  # "obstacle" | "key_tube" | "door" | "key" | "wall" | "cell"
    polys: List[np.ndarray]  # H-reps (m, 4) in (x, y, t)
    label: str = ""  # written on the region if it is solid ("D1", "K1", ...)
    color: Optional[str] = None  # only for kind "cell" (free-space cells: one colour each)


@dataclass
class Step:
    """What the planner held at one replanning step; valid until the next step's time."""

    t: float
    label: str  # title line, e.g. "step 2, classifier: down"
    regions: List[Region]
    plan_t: Optional[np.ndarray] = None  # the plan being followed (absolute time), drawn dashed
    plan_xy: Optional[np.ndarray] = None
    tick: str = ""  # short name on the slider track ("s=2"); empty: no tick


@dataclass
class FixedBox:
    kind: str  # "wall" | "door"
    lo: np.ndarray
    hi: np.ndarray
    label: str = ""


@dataclass
class Agent:
    """An uncontrolled agent's TRUE motion (one realisation)."""

    kind: str  # "obstacle" | "key"
    t: np.ndarray
    xy: np.ndarray
    shape: str = "disk"  # "disk" (radius `size`) | "poly" (`verts`, rotated by `heading`) | "key" (L_inf half-width `size`)
    size: float = 0.0
    verts: Optional[np.ndarray] = None
    heading: Optional[np.ndarray] = None
    label: str = ""


@dataclass
class Layer:
    """One panel / one robot: a planning mode of the same scene."""

    name: str
    steps: List[Step]
    robot_t: Optional[np.ndarray] = None  # executed trajectory; None: no trajectory (the robot stays at the start)
    robot_xy: Optional[np.ndarray] = None
    arrival: Optional[float] = None
    door_open_at: Dict[int, float] = field(default_factory=dict)  # index into `VizScene.fixed` -> time it opens
    note: str = ""

    def step_index_at(self, t: float) -> int:
        idx = 0
        for i, s in enumerate(self.steps):
            if s.t <= t + 1e-9:
                idx = i
        return idx

    def robot_at(self, t: float, start: np.ndarray) -> np.ndarray:
        if self.robot_t is None or len(self.robot_t) < 2:
            return np.asarray(start, dtype=float)
        return np.array([np.interp(t, self.robot_t, self.robot_xy[:, d]) for d in range(2)])


@dataclass
class VizScene:
    title: str
    bounds: Tuple[float, float, float, float]  # (xmin, xmax, ymin, ymax)
    T: float  # time range of the figures
    start: np.ndarray
    goal: np.ndarray
    layers: List[Layer]
    fixed: List[FixedBox] = field(default_factory=list)
    agents: List[Agent] = field(default_factory=list)
    lead_max: float = 0.0  # colour scale of the tube: how far ahead the darkest slice lies (0 -> the whole range T)
    taus: Optional[np.ndarray] = None  # interval boundaries of the certificate (default: every LEAD_STEP seconds)
    slices_per_interval: int = 2
    open_loop: bool = False  # open-loop toy scene: a filmstrip panel shows only the regions' cross-section at its own
    # time (no future slices), coloured by that time; in the cube a door opens at the EARLIEST pickup of any robot

    def __post_init__(self):
        if self.lead_max <= 0:
            self.lead_max = float(self.T)
        if self.taus is None:
            self.taus = np.arange(0.0, self.T + 1e-9, LEAD_STEP)

    @property
    def t_end(self) -> float:
        """When the figures stop being interesting: the last arrival, else the whole range."""
        ends = [l.arrival for l in self.layers if l.arrival is not None]
        return float(max(ends)) if ends else float(self.T)

    def kinds(self) -> List[str]:
        out: List[str] = []
        for l in self.layers:
            for s in l.steps:
                for r in s.regions:
                    if r.kind not in out:
                        out.append(r.kind)
        return out


# ----------------------------------------------------------------------------- geometry
def cross_section(poly: np.ndarray, t: float) -> Optional[np.ndarray]:
    """Polygon (n, 2) of `{(x, y) : poly rows at time t}`, counter-clockwise, or None if empty at that time."""
    rows_t = np.linalg.norm(poly[:, :2], axis=1) <= 1e-12
    b = poly[:, 3] - poly[:, 2] * t
    if np.any(b[rows_t] < -1e-9):
        return None
    A, b = poly[~rows_t, :2], b[~rows_t]
    if A.shape[0] < 3:
        return None
    try:
        c = geometry.chebyshev_center(A, b)
        if c is None:
            return None
        V = HalfspaceIntersection(geometry.to_scipy_halfspaces(A, b), c).intersections
    except Exception:  # degenerate (flat) cuts: nothing to draw
        return None
    return V[np.argsort(np.arctan2(V[:, 1] - c[1], V[:, 0] - c[0]))]


def _interp_xy(t_arr: np.ndarray, xy: np.ndarray, t: float) -> np.ndarray:
    return np.array([np.interp(t, t_arr, xy[:, d]) for d in range(2)])


def _tube_color(kind: str, frac: float) -> str:
    return pal.tube_hex("key" if kind == "key_tube" else "obstacle", frac)


def _solid_style(kind: str) -> Tuple[str, str]:
    return {"door": (pal.DOOR, pal.DOOR_EDGE), "key": (pal.KEY, pal.KEY_EDGE), "wall": (pal.WALL, "#000000"),
            "tube_grey": (pal.TUBE_GREY, "#000000")}[kind]


def slice_times(scene: VizScene, t: float) -> List[Tuple[float, float]]:
    """`(lead, t_cut)` of the tube slices drawn at time t, as in the videos: every certificate interval that has not
    ended is cut at `slices_per_interval` times spread over its not-yet-elapsed part. Slices of future intervals stay
    where they are while time runs; only those of the interval in progress slide towards t."""
    out, n = [], scene.slices_per_interval
    taus = np.asarray(scene.taus, float)
    for k in range(len(taus) - 1):
        if taus[k + 1] <= t + 1e-9:
            continue
        a = max(float(taus[k]), t)
        for j in range(n):
            tc = a + (j + 0.5) / n * (float(taus[k + 1]) - a)
            out.append((tc - t, tc))
    return out


def agent_heading(t: np.ndarray, xy: np.ndarray, initial: float) -> np.ndarray:
    """Heading of a moving body: the direction of motion where there is real motion, else the last valid one (a
    motionless obstacle must not spin on float noise)."""
    d = np.gradient(xy, t, axis=0)
    moving = np.linalg.norm(d, axis=1) > 1e-6
    raw = np.arctan2(d[:, 1], d[:, 0])
    out, last = np.zeros(len(t)), float(initial)
    for i in range(len(t)):
        if moving[i]:
            last = raw[i]
        out[i] = last
    return out


# ----------------------------------------------------------------------------- filmstrip
def _draw_panel(ax, scene: VizScene, layer: Layer, t: float, title: str) -> None:
    from matplotlib.patches import Circle, PathPatch, Polygon, Rectangle
    from matplotlib.path import Path as MplPath

    x0, x1, y0, y1 = scene.bounds
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for i, fb in enumerate(scene.fixed):
        if fb.kind == "wall":
            ax.add_patch(Rectangle(fb.lo, *(fb.hi - fb.lo), facecolor=pal.WALL, edgecolor="none", zorder=1))
        else:
            if layer.door_open_at.get(i, np.inf) <= t + 1e-9:  # open: outline only
                ax.add_patch(Rectangle(fb.lo, *(fb.hi - fb.lo), facecolor="none", edgecolor=pal.DOOR_EDGE, lw=2.4,
                                       zorder=1))
            else:
                ax.add_patch(Rectangle(fb.lo, *(fb.hi - fb.lo), facecolor=pal.DOOR, edgecolor=pal.DOOR_EDGE, lw=2.0,
                                       alpha=0.95, zorder=1))
            if fb.label:
                ax.text(*(0.5 * (fb.lo + fb.hi)), fb.label, ha="center", va="center", fontsize=7, fontweight="bold",
                        zorder=3)
    ax.plot(*scene.start, "k*", ms=11, zorder=6)
    ax.plot(*scene.goal, marker="*", mfc=pal.GOAL, mec="k", ms=13, ls="", zorder=6)

    step = layer.steps[layer.step_index_at(t)] if layer.steps else None
    if step is not None:
        # open loop: only what is certified at this moment (the cross-section at t, coloured by t); closed loop: the
        # whole certificate held now, slices coloured by how far ahead they lie
        cuts = [(t, t)] if scene.open_loop else sorted(slice_times(scene, t), reverse=True)  # far first
        for lead, tc in cuts:
            for kind in GRADIENT_KINDS:
                verts, codes = [], []
                for reg in step.regions:
                    if reg.kind != kind:
                        continue
                    for poly in reg.polys:
                        V = cross_section(poly, tc)
                        if V is not None:
                            verts.extend(list(V) + [V[0]])
                            codes.extend([MplPath.MOVETO] + [MplPath.LINETO] * (len(V) - 1) + [MplPath.CLOSEPOLY])
                if verts:  # one compound path: overlaps between pieces neither darken nor leave seams
                    ax.add_patch(PathPatch(MplPath(np.asarray(verts), codes),
                                           facecolor=_tube_color(kind, lead / max(scene.lead_max, 1e-9)), alpha=0.32,
                                           edgecolor="none", zorder=2))
        for reg in step.regions:
            if reg.kind in SOLID_KINDS:
                fc, ec = _solid_style(reg.kind)
                for n, poly in enumerate(reg.polys):
                    V = cross_section(poly, t)
                    if V is not None:
                        ax.add_patch(Polygon(V, closed=True, facecolor=fc, edgecolor=ec, lw=1.6, alpha=0.9, zorder=2))
                        if reg.label and n == 0:
                            ax.text(*V.mean(axis=0), reg.label, ha="center", va="center", fontsize=7,
                                    fontweight="bold", zorder=3)

    for ag in scene.agents:
        upto = ag.t <= t + 1e-9
        a_now = _interp_xy(ag.t, ag.xy, t)
        col = pal.OBSTACLE if ag.kind == "obstacle" else pal.KEY_EDGE
        ax.plot(ag.xy[upto, 0], ag.xy[upto, 1], color=col, lw=1.2, alpha=0.6, zorder=3)
        if ag.shape == "disk":
            ax.add_patch(Circle(a_now, ag.size, facecolor=pal.OBSTACLE, alpha=0.45, edgecolor=pal.OBSTACLE, zorder=4))
        elif ag.shape == "poly":
            h = float(np.interp(t, ag.t, ag.heading))
            ax.add_patch(Polygon(geometry.rotate_translate(ag.verts, h, a_now), closed=True, facecolor=pal.OBSTACLE,
                                 alpha=0.6, edgecolor="k", zorder=4))
        else:
            ax.add_patch(Rectangle(a_now - ag.size, 2 * ag.size, 2 * ag.size, facecolor="none", edgecolor=pal.KEY_EDGE,
                                   lw=1.6, zorder=4))
            ax.plot(*a_now, marker="D", mfc=pal.KEY, mec="k", ms=7, ls="", zorder=5)
        if ag.label:
            ax.annotate(ag.label, a_now, xytext=(6, 6), textcoords="offset points", fontsize=7, fontweight="bold",
                        zorder=6)

    if layer.robot_t is not None and len(layer.robot_t) > 1:
        done = layer.robot_t <= t + 1e-9
        r_now = layer.robot_at(t, scene.start)
        path = np.vstack([layer.robot_xy[done], r_now[None, :]])
        ax.plot(path[:, 0], path[:, 1], color=pal.ROBOT, lw=2.4, zorder=5)
        if step is not None and step.plan_t is not None:
            ahead = step.plan_t >= t - 1e-9
            if ahead.sum() > 1:
                ax.plot(step.plan_xy[ahead, 0], step.plan_xy[ahead, 1], color=pal.ROBOT, lw=1.4, ls="--", zorder=5)
        ax.plot(*r_now, "o", color=pal.ROBOT, mec="k", ms=8, zorder=7)
    else:
        ax.plot(*scene.start, "o", color=pal.ROBOT, mec="k", ms=8, zorder=7)
    lab = textwrap.fill(step.label, 40) if step is not None and step.label else ""  # long classifier lists must wrap
    ax.set_title(f"{title}\n{lab}{chr(10) if lab else ''}t = {t:.1f} s", fontsize=8)


def _legend_items(scene: VizScene) -> List[dict]:
    """Legend entries as plain dicts (used by the filmstrip and the slider)."""
    kinds = scene.kinds()
    items = [dict(type="line", color=pal.ROBOT, text="robot, executed")]
    if any(s.plan_t is not None for l in scene.layers for s in l.steps):
        items.append(dict(type="dash", color=pal.ROBOT, text="robot, current plan"))
    items += [dict(type="star", color="#000000", text="robot start"), dict(type="star", color=pal.GOAL, text="goal")]
    if any(a.kind == "obstacle" for a in scene.agents):
        items.append(dict(type="dot", color=pal.OBSTACLE, text="obstacle now (true position)"))
    if any(a.kind == "key" for a in scene.agents):
        items.append(dict(type="diamond", color=pal.KEY, text="key now (true position); square: pickup zone"))
    if "wall" in kinds or any(f.kind == "wall" for f in scene.fixed):
        items.append(dict(type="swatch", color=pal.WALL, text="wall"))
    if "door" in kinds or any(f.kind == "door" for f in scene.fixed):
        items.append(dict(type="swatch", color=pal.DOOR, edge=pal.DOOR_EDGE, text="door (closed)"))
        if any(l.door_open_at for l in scene.layers):
            items.append(dict(type="outline", color=pal.DOOR_EDGE, text="door open (key picked up)"))
    if "key" in kinds:
        items.append(dict(type="swatch", color=pal.KEY, edge=pal.KEY_EDGE, text="key: guaranteed-reachable region"))
    return items


def render_filmstrip(scene: VizScene, stem: Path, times: Optional[Sequence[float]] = None, n_cols: int = 5) -> List[Path]:
    """`<stem>.png` and `<stem>.pdf`: rows = layers, columns = times (default: n_cols evenly spaced in [0, t_end])."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap, Normalize
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    stem = Path(stem)
    if times is None:
        times = [round(float(t), 1) for t in np.linspace(0.0, scene.t_end, n_cols)]
        times[-1] = float(scene.t_end)
    n, rows = len(times), len(scene.layers)
    bottom_in = 2.2
    fig_h = 4.0 * rows + bottom_in
    fig = plt.figure(figsize=(3.3 * n, fig_h))
    gs = fig.add_gridspec(rows, n, left=0.02, right=0.98, top=1 - 1.0 / fig_h, bottom=bottom_in / fig_h, wspace=0.08,
                          hspace=0.42)
    for r, layer in enumerate(scene.layers):
        for j, t in enumerate(times):
            _draw_panel(fig.add_subplot(gs[r, j]), scene, layer, float(t), layer.name)
    if scene.title:
        fig.suptitle(scene.title, fontsize=10, y=1 - 0.15 / fig_h)
    kinds = [k for k in GRADIENT_KINDS if k in scene.kinds()]
    for n_bar, kind in enumerate(kinds):
        cax = fig.add_axes([0.30, (bottom_in - 0.55 - 0.5 * n_bar) / fig_h, 0.40, 0.012])
        cmap = ListedColormap([0.32 * np.array(pal.tube_rgb255("key" if kind == "key_tube" else "obstacle", f)[0]) / 255
                               + 0.68 for f in np.linspace(0, 1, 256)])
        cb = fig.colorbar(plt.cm.ScalarMappable(cmap=cmap, norm=Normalize(0, scene.lead_max)), cax=cax,
                          orientation="horizontal")
        what = "key" if kind == "key_tube" else "obstacle"
        cb.set_label(f"{what} region: colour by time (s)" if scene.open_loop
                     else f"{what} tube: how far into the future the prediction lies (s)", fontsize=8)
        cb.ax.tick_params(labelsize=7)
    handles = []
    for it in _legend_items(scene):
        if it["type"] == "line":
            handles.append(Line2D([], [], color=it["color"], lw=2.4, label=it["text"]))
        elif it["type"] == "dash":
            handles.append(Line2D([], [], color=it["color"], lw=1.4, ls="--", label=it["text"]))
        elif it["type"] == "star":
            handles.append(Line2D([], [], marker="*", mfc=it["color"], mec="k", ms=11, ls="", label=it["text"]))
        elif it["type"] == "dot":
            handles.append(Line2D([], [], marker="o", mfc=it["color"], mec=it["color"], alpha=0.5, ls="",
                                  label=it["text"]))
        elif it["type"] == "diamond":
            handles.append(Line2D([], [], marker="D", mfc=it["color"], mec="k", ls="", label=it["text"]))
        elif it["type"] == "outline":
            handles.append(Patch(facecolor="none", edgecolor=it["color"], lw=2.4, label=it["text"]))
        else:
            handles.append(Patch(facecolor=it["color"], edgecolor=it.get("edge", "none"), label=it["text"]))
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 0.0))
    out = []
    for ext, kw in ((".png", dict(dpi=140)), (".pdf", {})):
        p = stem.with_name(stem.name + ext)
        fig.savefig(p, **kw)
        out.append(p)
    plt.close(fig)
    return out


# ----------------------------------------------------------------------------- cube
def _box_mesh(lo, hi, z0, z1):
    x0, y0 = lo
    x1, y1 = hi
    v = np.array([[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0], [x0, y0, z1], [x1, y0, z1], [x1, y1, z1],
                  [x0, y1, z1]])
    tri = np.array([[0, 1, 2], [0, 2, 3], [4, 6, 5], [4, 7, 6], [0, 4, 5], [0, 5, 1], [1, 5, 6], [1, 6, 2],
                    [2, 6, 7], [2, 7, 3], [3, 7, 4], [3, 4, 0]])
    return v[:, 0], v[:, 1], v[:, 2], tri


def _merge(meshes):
    """[(x, y, z, tri), ...] -> one mesh, or None if empty."""
    meshes = [m for m in meshes if m is not None]
    if not meshes:
        return None
    X, Y, Z, T, off = [], [], [], [], 0
    for x, y, z, tri in meshes:
        X.append(x), Y.append(y), Z.append(z), T.append(tri + off)
        off += len(x)
    return np.concatenate(X), np.concatenate(Y), np.concatenate(Z), np.concatenate(T)


def _region_mesh(reg: Region):
    from .spacetime_plot_3d import _cell_mesh_3d

    return _merge([_cell_mesh_3d(p[:, :3], p[:, 3]) for p in reg.polys])


def render_cube(scene: VizScene, stem: Path, layer: int = -1, html: bool = True, plotly_js: str = "cdn") -> List[Path]:
    """Space-time cube (x, y, t) of the regions held by `scene.layers[layer]` at its last step, plus every layer's
    executed robot path and the true agents. Writes `<stem>.png`, `<stem>.pdf` and (html=True) `<stem>.html`.

    The cube is clipped to the field and to t <= min(T, last arrival + 3 s) for display only (a tube extends past the
    field edge and far beyond the robot's arrival). `plotly_js`: "cdn" (small file, needs internet) or True (inline,
    ~4.9 MB, works offline)."""
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    stem = Path(stem)
    x0, x1, y0, y1 = scene.bounds
    z_top = min(float(scene.T), scene.t_end + 3.0)
    lay = scene.layers[layer] if scene.layers else None
    regions = lay.steps[-1].regions if lay is not None and lay.steps else []

    def clip(m):
        if m is None:
            return None
        x, y, z, tri = m
        x, y, z = np.clip(x, x0, x1), np.clip(y, y0, y1), np.clip(z, 0.0, z_top)
        return x, y, z, tri[z[tri].min(axis=1) < z_top - 1e-9]

    groups: Dict[str, List] = {}  # kind -> merged clipped meshes (cells: one entry per region, with its colour)
    for reg in regions:
        m = clip(_region_mesh(reg))
        if m is not None:
            groups.setdefault(reg.kind, []).append((reg, m))
    boxes = []
    for i, fb in enumerate(scene.fixed):
        top = z_top
        if fb.kind == "door" and lay is not None:  # a door is a barrier only until its key is picked up
            opens = [l.door_open_at.get(i, np.inf) for l in scene.layers] if scene.open_loop \
                else [lay.door_open_at.get(i, np.inf)]
            top = min(min(opens), z_top)
        if top > 1e-6:
            boxes.append((fb, clip(_box_mesh(fb.lo, fb.hi, 0.0, top))))
    t_end = scene.t_end
    robots, goal_stars = [], []
    for l in scene.layers:
        if l.robot_t is not None and len(l.robot_t) > 1:
            keep = l.robot_t <= min(l.arrival if l.arrival is not None else np.inf, z_top) + 1e-9
            robots.append((l.name, l.robot_t[keep], np.clip(l.robot_xy[keep], [x0, y0], [x1, y1])))
            if l.arrival is not None and l.arrival <= z_top + 1e-9 \
                    and np.linalg.norm(l.robot_at(l.arrival, scene.start) - scene.goal) <= 0.05:
                goal_stars.append(float(l.arrival))  # this robot reaches the goal: a star at its arrival
    robots = [(robot_legend_label(name, len(robots)), t, xy) for name, t, xy in robots]
    goal_stars = sorted(set(round(z, 6) for z in goal_stars)) or [min(t_end, z_top)]  # nobody arrives: one star
    agent_lines = []
    for ag in scene.agents:
        keep = ag.t <= z_top + 1e-9
        agent_lines.append((ag, ag.t[keep], np.clip(ag.xy[keep], [x0, y0], [x1, y1])))

    # ---- static (thesis)
    fig = plt.figure(figsize=(7.2, 7.2))
    ax = fig.add_subplot(111, projection="3d")
    wires = []  # outlines of the grey tube (partition figures): layered grey fill < outline < free cells
    for kind, items in groups.items():
        for reg, (x, y, z, tri) in items:
            tris = np.stack([x[tri], y[tri], z[tri]], axis=2)
            if kind in GRADIENT_KINDS:
                cols = pal.tube_rgb255("key" if kind == "key_tube" else "obstacle", z[tri].mean(axis=1) / z_top) / 255.0
                fc = np.c_[cols, np.full(len(cols), 0.18)]
            elif kind == "cell":
                fc = reg.color or "#999999"
            else:
                fc = _solid_style(kind)[0]
            ax.add_collection3d(Poly3DCollection(tris, facecolors=fc, alpha=None if kind in GRADIENT_KINDS else 0.35,
                                                 edgecolors="none", zorder=3 if kind == "cell" else 1))
            if kind == "tube_grey":  # palette exemption (rule 6): a solid darker-grey outline on the real polytope edges
                from .spacetime_plot_3d import _wireframe_trace

                wires.append(_wireframe_trace((x, y, z, tri), "", pal.TUBE_GREY_EDGE))
    for fb, m in boxes:
        if m is not None:
            x, y, z, tri = m
            ax.add_collection3d(Poly3DCollection(np.stack([x[tri], y[tri], z[tri]], axis=2),
                                                 facecolors=_solid_style(fb.kind)[0], alpha=0.25, edgecolors="none"))
    for ag, t, xy in agent_lines:
        ax.plot(xy[:, 0], xy[:, 1], t, color=pal.OBSTACLE if ag.kind == "obstacle" else pal.KEY_EDGE, lw=1.6)
    dashes = ["-", "--", "-.", ":"]
    for n, (name, t, xy) in enumerate(robots):
        ax.plot(xy[:, 0], xy[:, 1], t, color=pal.ROBOT, lw=3.0, ls=dashes[n % 4], label=name, zorder=4)
    ax.scatter(*scene.start, 0, marker="*", c="k", s=120, zorder=5)
    for z in goal_stars:
        ax.scatter(*scene.goal, z, marker="*", c=pal.GOAL, edgecolors="k", s=160, zorder=5)
    if wires:
        # mplot3d sorts artists by depth, which mixes the layers up; use fixed layers instead:
        # grey tube fill (zorder 1) < tube outline (2) < free cells (3) < robots (4) < stars (5)
        ax.computed_zorder = False
        nan = lambda v: np.array([np.nan if c is None else c for c in v], dtype=float)  # noqa: E731
        for wire in wires:
            ax.plot(nan(wire.x), nan(wire.y), nan(wire.z), color=pal.TUBE_GREY_EDGE, lw=1.4, alpha=1.0, zorder=2)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_zlim(0, z_top)
    ax.set_box_aspect((1, 1, 1))
    ax.set_xlabel(X_LABEL)
    ax.set_ylabel(Y_LABEL)
    ax.set_zlabel(T_LABEL)
    ax.view_init(elev=24, azim=-58)
    # legend: the robots, plus one entry per tube (gradient box as in make_fork_presentation_images; grey box + outline
    # for the grey partition tube)
    from matplotlib.colors import to_rgba
    from matplotlib.legend_handler import HandlerBase
    from matplotlib.patches import Patch, Rectangle

    class _GradientSwatch(Patch):
        pass

    class _HandlerGradient(HandlerBase):
        def create_artists(self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans):
            n, alpha, w = 32, 0.6, width / 32
            fam = orig_handle.get_gid()

            def blended(k):  # translucent tube colour pre-blended with white: opaque boxes, no overlap seams
                r, g, b, _ = to_rgba(pal.tube_hex(fam, k / (n - 1)))
                return tuple(alpha * c + (1.0 - alpha) for c in (r, g, b))

            return [Rectangle((xdescent + k * w, ydescent), w * 1.05, height, transform=trans, linewidth=0,
                              facecolor=blended(k)) for k in range(n)]

    handles, _labels = ax.get_legend_handles_labels()
    for kind in groups:
        if kind in GRADIENT_KINDS:
            sw = _GradientSwatch(label=("key" if kind == "key_tube" else "obstacle") + " tube")
            sw.set_gid("key" if kind == "key_tube" else "obstacle")
            handles.append(sw)
        elif kind == "tube_grey":
            handles.append(Patch(facecolor=to_rgba(pal.TUBE_GREY, 0.6), edgecolor=pal.TUBE_GREY_EDGE,
                                 label="obstacle tube"))
    if handles:
        ax.legend(handles=handles, loc="upper left", frameon=False, fontsize=8,
                  handler_map={_GradientSwatch: _HandlerGradient()})
    if scene.title:
        ax.set_title(scene.title, fontsize=9)
    fig.tight_layout()
    out = []
    for ext, kw in ((".png", dict(dpi=170)), (".pdf", {})):
        p = stem.with_name(stem.name + ext)
        fig.savefig(p, **kw)
        out.append(p)
    plt.close(fig)

    if html:
        import plotly.graph_objects as go

        f3 = go.Figure()
        names = {"obstacle": "obstacle prediction tube", "key_tube": "key prediction tube",
                 "door": "door", "key": "key: guaranteed-reachable region", "wall": "wall", "cell": "free cells",
                 "tube_grey": "obstacle prediction tube"}
        for kind, items in groups.items():
            m = _merge([mm for _r, mm in items])
            if m is None:
                continue
            x, y, z, tri = m
            kw = dict(x=x, y=y, z=z, i=tri[:, 0], j=tri[:, 1], k=tri[:, 2], flatshading=True, hoverinfo="skip",
                      name=names.get(kind, kind), showlegend=True)
            if kind in GRADIENT_KINDS:
                rgb = pal.tube_rgb255("key" if kind == "key_tube" else "obstacle", z / z_top)
                f3.add_trace(go.Mesh3d(opacity=0.3, vertexcolor=[f"rgb({int(r)},{int(g)},{int(b)})" for r, g, b in rgb],
                                       **kw))
            elif kind == "cell":
                for reg, (cx, cy, cz, ct) in items:
                    f3.add_trace(go.Mesh3d(x=cx, y=cy, z=cz, i=ct[:, 0], j=ct[:, 1], k=ct[:, 2], opacity=0.3,
                                           color=reg.color or "#999999", flatshading=True, hoverinfo="skip",
                                           showlegend=False))
            else:
                f3.add_trace(go.Mesh3d(opacity=0.45, color=_solid_style(kind)[0], **kw))
        seen = set()
        for fb, m in boxes:
            if m is None:
                continue
            x, y, z, tri = m
            f3.add_trace(go.Mesh3d(x=x, y=y, z=z, i=tri[:, 0], j=tri[:, 1], k=tri[:, 2], opacity=0.4,
                                   color=_solid_style(fb.kind)[0], name=fb.kind, legendgroup=fb.kind,
                                   showlegend=fb.kind not in seen, hoverinfo="skip"))
            seen.add(fb.kind)
        for n, (ag, t, xy) in enumerate(agent_lines):
            f3.add_trace(go.Scatter3d(x=xy[:, 0], y=xy[:, 1], z=t, mode="lines", name=ag.label or f"{ag.kind} (true)",
                                      line=dict(color=pal.OBSTACLE if ag.kind == "obstacle" else pal.KEY_EDGE, width=5)))
        plotly_dash = ["solid", "dash", "dashdot", "dot"]
        for n, (name, t, xy) in enumerate(robots):
            f3.add_trace(go.Scatter3d(x=xy[:, 0], y=xy[:, 1], z=t, mode="lines", name=name,
                                      line=dict(color=pal.ROBOT, width=8, dash=plotly_dash[n % 4])))
        f3.add_trace(go.Scatter3d(x=[scene.start[0]] + [scene.goal[0]] * len(goal_stars),
                                  y=[scene.start[1]] + [scene.goal[1]] * len(goal_stars),
                                  z=[0] + goal_stars, mode="markers+text",
                                  text=["start"] + ["goal"] * len(goal_stars),
                                  marker=dict(size=6, color=["#000000"] + [pal.GOAL] * len(goal_stars)),
                                  showlegend=False))
        f3.update_layout(scene=dict(xaxis_title=X_LABEL, yaxis_title=Y_LABEL, zaxis_title=T_LABEL, aspectmode="cube",
                                    xaxis_range=[x0, x1], yaxis_range=[y0, y1], zaxis_range=[0, z_top]),
                         title=scene.title or None, legend=dict(itemsizing="constant"),
                         margin=dict(l=0, r=0, t=40 if scene.title else 10, b=0))
        p = stem.with_name(stem.name + ".html")
        f3.write_html(p, include_plotlyjs=plotly_js, full_html=True)
        out.append(p)
    return out


# ----------------------------------------------------------------------------- slider
def render_slider(scene: VizScene, path: Path, dt: float = SLIDER_DT) -> Path:
    """One self-contained HTML file with every frame pre-computed.

    The tube cross-sections at time t + lead (lead = 0, 1, ..., lead_max) are looked up from a pool keyed by (replanning
    step, time index), so the cross-section at one time is stored once however many frames show it (as the tube slice
    of the current time, one second ahead, ...)."""
    path = Path(path)
    nf = int(round(scene.T / dt)) + 1
    times = np.arange(nf) * dt

    def flat(V: np.ndarray) -> List[float]:
        return np.round(V, 2).ravel().tolist()

    layers = []
    for layer in scene.layers:
        frame_step = [layer.step_index_at(float(t)) for t in times]
        pools: List[Dict[int, list]] = [dict() for _ in layer.steps]
        for f in range(nf):
            si = frame_step[f]
            # open loop (like the video and the filmstrip): only the cross-section at the frame's own time
            wanted = {f} if scene.open_loop else \
                {f} | {min(int(np.floor(tc / dt + 0.5)), nf - 1) for _lead, tc in slice_times(scene, float(times[f]))}
            for j in sorted(wanted):
                if j in pools[si]:
                    continue
                tc = float(times[j])
                entry = []
                for reg in layer.steps[si].regions:  # solid kinds are only drawn at lead 0, tubes at every lead
                    polys =[flat(V) for p in reg.polys if (V := cross_section(p, tc)) is not None]
                    if polys:
                        entry.append([reg.kind, polys, reg.label] if reg.label else [reg.kind, polys])
                pools[si][j] = entry
        robot = None
        if layer.robot_t is not None and len(layer.robot_t) > 1:
            robot = np.round(np.stack([layer.robot_at(float(t), scene.start) for t in times]), 2).ravel().tolist()
        layers.append(dict(
            name=layer.name, robot=robot, fs=frame_step, note=layer.note, arrival=layer.arrival,
            open_at={str(k): v for k, v in layer.door_open_at.items()},
            steps=[dict(t=s.t, label=s.label, tick=s.tick,
                        plan=None if s.plan_t is None else
                        np.round(np.c_[s.plan_t, s.plan_xy][:: max(len(s.plan_t) // 80, 1)], 2).tolist())
                   for s in layer.steps],
            pool=[{str(j): e for j, e in p.items()} for p in pools],
        ))
    agents = []
    for ag in scene.agents:
        xy = np.stack([_interp_xy(ag.t, ag.xy, float(t)) for t in times])
        hd = None if ag.heading is None else np.round(np.interp(times, ag.t, ag.heading), 3).tolist()
        agents.append(dict(kind=ag.kind, shape=ag.shape, size=ag.size, label=ag.label, xy=np.round(xy, 2).ravel().tolist(),
                           hd=hd, verts=None if ag.verts is None else np.round(ag.verts, 3).tolist()))
    data = dict(
        title=scene.title, bounds=list(map(float, scene.bounds)), T=float(scene.T), dt=dt, nf=nf, leadMax=scene.lead_max,
        openLoop=bool(scene.open_loop),
        taus=np.asarray(scene.taus, float).tolist(), nSlices=scene.slices_per_interval, start=np.asarray(scene.start, float).tolist(), goal=np.asarray(scene.goal, float).tolist(),
        stops={"obstacle": list(pal.OBSTACLE_TUBE_STOPS), "key_tube": list(pal.KEY_TUBE_STOPS)},
        colors=dict(robot=pal.ROBOT, obstacle=pal.OBSTACLE, key=pal.KEY, keyEdge=pal.KEY_EDGE, goal=pal.GOAL,
                    wall=pal.WALL, door=pal.DOOR, doorEdge=pal.DOOR_EDGE),
        fixed=[dict(kind=f.kind, lo=np.asarray(f.lo, float).tolist(), hi=np.asarray(f.hi, float).tolist(), label=f.label)
               for f in scene.fixed],
        agents=agents, layers=layers, legend=_legend_items(scene), tubes=[k for k in GRADIENT_KINDS if k in scene.kinds()],
    )
    html = SLIDER_HTML.replace("__TITLE__", (scene.title or "time slider").replace("<", "&lt;")).replace(
        "__DATA__", json.dumps(data, separators=(",", ":")))
    path.write_text(html, encoding="utf-8")
    return path


SLIDER_HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>__TITLE__</title>
<style>
 :root{--bg:#fff;--fg:#222;--mut:#555;--line:#ccc}
 @media (prefers-color-scheme:dark){:root{--bg:#181818;--fg:#ddd;--mut:#aaa;--line:#444}}
 body{font-family:system-ui,sans-serif;margin:0;padding:16px;color:var(--fg);background:var(--bg);max-width:1100px;margin-inline:auto}
 h2{font-size:.95rem;margin:.2rem 0}
 .panels{display:flex;gap:12px;flex-wrap:wrap} .panel{flex:1 1 320px;min-width:0}
 canvas{width:100%;height:auto;border:1px solid var(--line);display:block;background:#fff}
 .info{font-size:.8rem;min-height:2.6em;color:var(--mut);margin-top:3px}
 .ctrl{display:flex;align-items:center;gap:10px;margin:14px 0 2px}
 #t{flex:1} button,select{font-size:.9rem;padding:4px 10px;cursor:pointer}
 .track{position:relative;height:22px;margin:0 6.5em 8px 5.4em;font-size:.7rem;color:var(--mut)}
 .track span{position:absolute;transform:translateX(-50%);white-space:nowrap;top:4px}
 .track span:before{content:"";position:absolute;left:50%;top:-6px;height:5px;border-left:1px solid var(--mut)}
 .legend{display:flex;flex-wrap:wrap;gap:6px 18px;font-size:.78rem;margin-top:8px;align-items:center}
 .legend i{display:inline-block;width:16px;height:10px;margin-right:5px;vertical-align:middle}
 .bar{display:inline-block;height:10px;width:200px;border-radius:2px;vertical-align:middle;margin:0 5px}
</style></head><body>
<div class="panels" id="panels"></div>
<div class="ctrl"><button id="play">&#9654; Play</button>
 <input id="t" type="range" min="0" value="0" step="1" aria-label="time">
 <b id="tl" style="min-width:6em;text-align:right"></b>
 <select id="speed" aria-label="speed"><option value="0.5">0.5&times;</option><option value="1" selected>1&times;</option><option value="2">2&times;</option><option value="4">4&times;</option></select></div>
<div class="track" id="track"></div>
<div class="legend" id="legend"></div>
<script>
const D=__DATA__;
const hex2rgb=h=>[1,3,5].map(i=>parseInt(h.slice(i,i+2),16));
const stops={};for(const k in D.stops)stops[k]=D.stops[k].map(hex2rgb);
function grad(kind,f){f=Math.max(0,Math.min(1,f));const s=stops[kind],x=f*(s.length-1),i=Math.min(Math.floor(x),s.length-2),u=x-i;
 return 'rgb('+[0,1,2].map(c=>Math.round(s[i][c]*(1-u)+s[i+1][c]*u)).join(',')+')'}
const [bx0,bx1,by0,by1]=D.bounds,W=840,S=W/(bx1-bx0),H=Math.round((by1-by0)*S);
const X=x=>(x-bx0)*S,Y=y=>H-(y-by0)*S;
function slices(t){if(D.openLoop)return [[t,Math.min(Math.floor(t/D.dt+.5),D.nf-1)]];/* open loop: the regions at t, coloured by t */
 const out=[],n=D.nSlices;for(let k=0;k<D.taus.length-1;k++){if(D.taus[k+1]<=t+1e-9)continue;const a=Math.max(D.taus[k],t);
 for(let j=0;j<n;j++){const tc=a+(j+.5)/n*(D.taus[k+1]-a);out.push([tc-t,Math.min(Math.floor(tc/D.dt+.5),D.nf-1)])}}
 return out.sort((p,q)=>q[0]-p[0])}
const panels=D.layers.map(L=>{const el=document.createElement('div');el.className='panel';
 el.innerHTML='<h2>'+L.name+'</h2><canvas width="'+W+'" height="'+H+'"></canvas><div class="info"></div>';
 document.getElementById('panels').appendChild(el);return{L,cv:el.querySelector('canvas'),info:el.querySelector('.info')}});
function star(c,x,y,r,fill){c.beginPath();for(let i=0;i<10;i++){const a=-Math.PI/2+i*Math.PI/5,q=i%2?r*.45:r;c.lineTo(x+q*Math.cos(a),y+q*Math.sin(a))}
 c.closePath();c.fillStyle=fill;c.fill();c.strokeStyle='#000';c.lineWidth=1.5;c.stroke()}
function path(c,P){for(let i=0;i<P.length;i+=2){i?c.lineTo(X(P[i]),Y(P[i+1])):c.moveTo(X(P[i]),Y(P[i+1]))}}
function trail(c,arr,upto){c.beginPath();for(let i=0;i<=upto;i++){const x=X(arr[2*i]),y=Y(arr[2*i+1]);i?c.lineTo(x,y):c.moveTo(x,y)}c.stroke()}
function draw(P,f){const {L,cv,info}=P,c=cv.getContext('2d'),si=L.fs[f],st=L.steps[si],t=f*D.dt,pool=L.pool[si];
 c.fillStyle='#fff';c.fillRect(0,0,W,H);c.lineJoin='round';
 D.fixed.forEach((b,i)=>{const w=(b.hi[0]-b.lo[0])*S,h=(b.hi[1]-b.lo[1])*S;
  if(b.kind==='wall'){c.fillStyle=D.colors.wall;c.fillRect(X(b.lo[0]),Y(b.hi[1]),w,h)}
  else{const t0=L.open_at[i];c.lineWidth=3;c.strokeStyle=D.colors.doorEdge;
   if(t0!==undefined&&t0<=t+1e-9){c.strokeRect(X(b.lo[0]),Y(b.hi[1]),w,h)}else{c.globalAlpha=.95;c.fillStyle=D.colors.door;c.fillRect(X(b.lo[0]),Y(b.hi[1]),w,h);c.globalAlpha=1;c.strokeRect(X(b.lo[0]),Y(b.hi[1]),w,h)}
   if(b.label){c.fillStyle='#000';c.font='bold 16px sans-serif';c.textAlign='center';c.textBaseline='middle';c.fillText(b.label,X(b.lo[0])+w/2,Y(b.hi[1])+h/2)}}});
 for(const [lead,j] of slices(t)){const e=pool[j];if(!e)continue;
  for(const kind of D.tubes){c.beginPath();let any=false;
   for(const r of e){if(r[0]!==kind)continue;for(const poly of r[1]){path(c,poly);c.closePath();any=true}}
   if(any){c.globalAlpha=.34;c.fillStyle=grad(kind,lead/D.leadMax);c.fill('nonzero');c.globalAlpha=1}}}
 const e0=pool[f]||[];
 for(const r of e0){const k=r[0];if(k==='obstacle'||k==='key_tube')continue;
  const col=k==='door'?[D.colors.door,D.colors.doorEdge]:k==='key'?[D.colors.key,D.colors.keyEdge]:[D.colors.wall,'#000'];
  for(const poly of r[1]){c.beginPath();path(c,poly);c.closePath();c.globalAlpha=.9;c.fillStyle=col[0];c.fill();c.globalAlpha=1;c.strokeStyle=col[1];c.lineWidth=2;c.stroke()}
  if(r[2]){const p=r[1][0];let sx=0,sy=0,m=p.length/2;for(let i=0;i<p.length;i+=2){sx+=p[i];sy+=p[i+1]}
   c.fillStyle='#000';c.font='bold 16px sans-serif';c.textAlign='center';c.textBaseline='middle';c.fillText(r[2],X(sx/m),Y(sy/m))}}
 star(c,X(D.start[0]),Y(D.start[1]),11,'#000');star(c,X(D.goal[0]),Y(D.goal[1]),13,D.colors.goal);
 for(const a of D.agents){const col=a.kind==='obstacle'?D.colors.obstacle:D.colors.keyEdge,x=a.xy[2*f],y=a.xy[2*f+1];
  c.strokeStyle=col;c.globalAlpha=.6;c.lineWidth=2;trail(c,a.xy,f);c.globalAlpha=1;
  if(a.shape==='disk'){c.beginPath();c.arc(X(x),Y(y),a.size*S,0,7);c.globalAlpha=.5;c.fillStyle=col;c.fill();c.globalAlpha=1;c.stroke()}
  else if(a.shape==='poly'){const h=a.hd[f],ch=Math.cos(h),sh=Math.sin(h);c.beginPath();a.verts.forEach((v,i)=>{const px=x+v[0]*ch-v[1]*sh,py=y+v[0]*sh+v[1]*ch;i?c.lineTo(X(px),Y(py)):c.moveTo(X(px),Y(py))});
   c.closePath();c.globalAlpha=.6;c.fillStyle=col;c.fill();c.globalAlpha=1;c.strokeStyle='#000';c.lineWidth=1.5;c.stroke()}
  else{c.strokeStyle=D.colors.keyEdge;c.lineWidth=2.5;c.strokeRect(X(x-a.size),Y(y+a.size),2*a.size*S,2*a.size*S);
   c.beginPath();c.moveTo(X(x),Y(y)-9);c.lineTo(X(x)+9,Y(y));c.lineTo(X(x),Y(y)+9);c.lineTo(X(x)-9,Y(y));c.closePath();c.fillStyle=D.colors.key;c.fill();c.strokeStyle='#000';c.lineWidth=1.5;c.stroke()}
  if(a.label){c.fillStyle='#000';c.font='bold 15px sans-serif';c.textAlign='left';c.textBaseline='alphabetic';c.fillText(a.label,X(x)+10,Y(y)-10)}}
 if(L.robot){c.strokeStyle=D.colors.robot;c.lineWidth=4.5;trail(c,L.robot,f);
  if(st.plan){c.setLineDash([9,7]);c.lineWidth=2.5;c.beginPath();let first=true;for(const q of st.plan){if(q[0]<t-1e-6)continue;first?c.moveTo(X(q[1]),Y(q[2])):c.lineTo(X(q[1]),Y(q[2]));first=false}c.stroke();c.setLineDash([])}}
 const rx=L.robot?L.robot[2*f]:D.start[0],ry=L.robot?L.robot[2*f+1]:D.start[1];
 c.beginPath();c.arc(X(rx),Y(ry),9,0,7);c.fillStyle=D.colors.robot;c.fill();c.strokeStyle='#000';c.lineWidth=1.5;c.stroke();
 info.textContent=L.note||''}
const sl=document.getElementById('t'),tl=document.getElementById('tl');sl.max=D.nf-1;
function render(){const f=+sl.value;tl.textContent='t = '+(f*D.dt).toFixed(2)+' s';panels.forEach(p=>draw(p,f))}
sl.addEventListener('input',render);render();
const track=document.getElementById('track'),last=D.layers[D.layers.length-1];
const ticks=last.steps.filter(s=>s.tick&&s.t>0),every=ticks.length>6?2:1;/* many replanning steps: every second one, so the labels stay readable */
ticks.forEach((s,i)=>{if((i+1)%every)return;const e=document.createElement('span');e.style.left=(s.t/D.T*100)+'%';e.textContent=s.tick;track.appendChild(e)});
const lg=document.getElementById('legend');
function item(html){const e=document.createElement('span');e.innerHTML=html;lg.appendChild(e)}
for(const it of D.legend){const col=it.color,ed=it.edge||'transparent';
 const sw={line:'<i style="background:'+col+';height:4px"></i>',dash:'<i style="border-top:2px dashed '+col+';height:0"></i>',
  star:'<span style="color:'+col+';text-shadow:0 0 2px #000">&#9733;</span> ',dot:'<i style="background:'+col+';opacity:.55;border-radius:50%;height:10px;width:10px"></i>',
  diamond:'<i style="background:'+col+';transform:rotate(45deg);width:8px;height:8px;border:1px solid #000"></i>',
  outline:'<i style="border:2px solid '+col+'"></i>',swatch:'<i style="background:'+col+';border:1px solid '+ed+'"></i>'}[it.type];
 item(sw+it.text)}
for(const k of D.tubes){const bar='<span class="bar" style="background:linear-gradient(to right,'+[0,.25,.5,.75,1].map(f=>grad(k,f)).join(',')+')"></span>';
 item((k==='key_tube'?'key':'obstacle')+(D.openLoop?' region, colour by time: 0 s'+bar+(+D.leadMax.toFixed(1))+' s':' tube'+bar))}
let playing=false,last_ts=0,acc=0;const btn=document.getElementById('play'),spd=document.getElementById('speed');
function tick(ts){if(!playing)return;acc+=(ts-last_ts)/1000*(+spd.value);last_ts=ts;
 const adv=Math.floor(acc/D.dt);if(adv>0){acc-=adv*D.dt;let f=+sl.value+adv;if(f>=D.nf)f=0;sl.value=f;render()}requestAnimationFrame(tick)}
btn.onclick=()=>{playing=!playing;btn.innerHTML=playing?'&#10074;&#10074; Pause':'&#9654; Play';if(playing){last_ts=performance.now();acc=0;requestAnimationFrame(tick)}};
</script></body></html>
"""


# ----------------------------------------------------------------------------- toy-example adapter
_TOY_KIND = {"door": "door", "key": "key", "wall": "wall", "key_tube": "key_tube", "obstacle_tube": "obstacle"}
_TOY_LABEL = {"door_1": "D1", "door_2": "D2", "key_a": "K1", "key_b": "K2"}


def _toy_regions(slabs, grey_tube: bool = False) -> List[Region]:
    by_mode: Dict[str, List] = {}
    for s in slabs:
        by_mode.setdefault(s.mode, []).append(s.constraints)
    kinds = dict(_TOY_KIND, obstacle_tube="tube_grey") if grey_tube else _TOY_KIND  # palette exemption, rule 6
    return [Region(kind=kinds[pal.slab_class(m)], polys=polys, label=_TOY_LABEL.get(m, ""))
            for m, polys in by_mode.items()]


def scene_from_toy(
    scenario, test_traj_fine: Optional[np.ndarray], slabs, trajectory=None, extra_trajectories=None,
    trajectory_label: str = "robot", extra_obstacles=None, t_horizon: Optional[float] = None, title: str = "",
    grey_tube: bool = False,
) -> VizScene:
    """Scene of an open-loop toy example from the arguments of `render_animation` / `render_spacetime_plot`.
    `trajectory=None`: no robot (pre-planning previews). Doors become fixed boxes that each robot's layer opens at
    its own key pickup (`spacetime_plot_3d.door_open_times`)."""
    from .spacetime_plot_3d import _trajectory_stats, door_open_times, trajectory_arrival_time

    trajs = [] if trajectory is None else [(trajectory_label, trajectory)] + list(extra_trajectories or [])
    if trajs:
        # Open loop: the scene ends at the (latest) goal arrival, like the video (`render_animation`) -- the plan
        # ends there and nothing certifies the robot standing on the goal afterwards.
        T = max(trajectory_arrival_time(tr, scenario.goal) for _n, tr in trajs)
    else:  # pre-planning preview: the whole tube
        T = float(scenario.tau_grid[-1])
        if t_horizon is not None:
            T = max(T, float(t_horizon))
    door_slabs = [s for s in slabs if pal.slab_class(s.mode) == "door"]
    fixed, door_index = [], {}
    for s in door_slabs:  # a door is a fixed axis-aligned box over the whole horizon (`fixed_box_slab`)
        V = cross_section(s.constraints, 0.5 * (s.t_start + s.t_end))
        if V is None:
            continue
        door_index[s.mode] = len(fixed)
        fixed.append(FixedBox(kind="door", lo=V.min(axis=0), hi=V.max(axis=0), label=_TOY_LABEL.get(s.mode, "")))
    # Walls are certain, static boxes too: drawn as fixed boxes over the whole figure range, so they do not vanish
    # once the figures run past the wall slabs' horizon (e.g. a placeholder robot that is too slow).
    wall_ids = set()
    for s in slabs:
        if pal.slab_class(s.mode) != "wall":
            continue
        V = cross_section(s.constraints, 0.5 * (s.t_start + s.t_end))
        if V is None:
            continue
        wall_ids.add(id(s))
        fixed.append(FixedBox(kind="wall", lo=V.min(axis=0), hi=V.max(axis=0)))
    regions = _toy_regions([s for s in slabs if s.mode not in door_index and id(s) not in wall_ids], grey_tube)
    layers = []
    for name, tr in trajs:
        layers.append(Layer(
            name=name, steps=[Step(t=0.0, label="", regions=regions, plan_t=np.asarray(tr.times),
                                   plan_xy=np.asarray(tr.positions))],
            robot_t=np.asarray(tr.times), robot_xy=np.asarray(tr.positions),
            arrival=trajectory_arrival_time(tr, scenario.goal),
            door_open_at={door_index[d]: t for d, t in door_open_times(slabs, tr).items() if d in door_index},
            note=("placeholder trajectory (not planned)" if tr.is_placeholder else
                  "arrival {:.2f} s, path length {:.1f}".format(*_trajectory_stats(tr, scenario.goal)))))
    # layer names (= legend names of the robots): "robot trajectory" alone, "robot (speed limit=12)" with several
    for l in layers:
        l.name = robot_legend_label(l.name, len(layers))
    if not layers:
        layers = [Layer(name="", steps=[Step(t=0.0, label="", regions=regions)])]
    agents = []
    obstacles = ([] if test_traj_fine is None else [(test_traj_fine, scenario.obstacle_initial_heading)])         + list(extra_obstacles or [])
    for traj, h0 in obstacles:
        t = scenario.dt_fine * np.arange(len(traj))
        agents.append(Agent(kind="obstacle", t=t, xy=np.asarray(traj), shape="poly",
                            verts=np.asarray(scenario.obstacle_vertices_local),
                            heading=agent_heading(t, np.asarray(traj), float(h0))))
    tube_ends = [s.t_end for s in slabs if pal.slab_class(s.mode) in ("obstacle_tube", "key_tube")]
    return VizScene(title=title, bounds=tuple(scenario.field_bounds), T=T, start=np.asarray(scenario.start, float),
                    goal=np.asarray(scenario.goal, float), layers=layers, agents=agents, fixed=fixed,
                    lead_max=max(tube_ends) if tube_ends else 0.0,
                    taus=np.unique(np.r_[0.0, np.asarray(scenario.tau_grid, float)]), open_loop=True)


def write_toy_companions(output_path: str, scenario, test_traj_fine, slabs, trajectory, extra_trajectories=None,
                         trajectory_label: str = "robot", extra_obstacles=None, title: str = "") -> List[Path]:
    """Filmstrip (`<stem>_filmstrip.png/.pdf`) and time slider (`<stem>_slider.html`) next to a toy example's video.
    A failure here must not cost the (often long) planner run that produced the trajectory, so it only warns."""
    stem = Path(output_path).with_suffix("")
    try:
        scene = scene_from_toy(scenario, test_traj_fine, slabs, trajectory, extra_trajectories, trajectory_label,
                               extra_obstacles, title=title)
        out = render_filmstrip(scene, stem.with_name(stem.name + "_filmstrip"))
        out.append(render_slider(scene, stem.with_name(stem.name + "_slider.html")))
        return out
    except Exception as exc:  # noqa: BLE001
        print(f"    warning: companion visualizations (filmstrip, slider) failed: {exc!r}")
        return []
