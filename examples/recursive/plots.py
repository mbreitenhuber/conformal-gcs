"""Figures and videos for the recursive examples, all drawn from the per-step snapshots stored in `RunResult`.

* `plot_scene_grid`  -- open loop (top row) vs closed loop (bottom row) at the replanning moments (columns). Each cell
  shows the world at the current time `t` (agent, robot, executed path, planned continuation) and the FULL tube the
  planner holds at that step: every interval from now on, coloured by how far into the future it lies. The open-loop
  tube is the same in every column (only its colours shift with `t`); the closed-loop tube is replaced by the newer
  prediction at every replanning step.
* `make_video`       -- the same two panels animated over time.
* `plot_summary`     -- over all test scenes: paired arrival times, violation rate with a confidence interval and the
  delta line, and certificate occupancy per replanning step.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import animation  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Circle, Patch, PathPatch, Rectangle  # noqa: E402
from matplotlib.path import Path as MplPath  # noqa: E402
from scipy.spatial import HalfspaceIntersection  # noqa: E402

from conformal_gcs import geometry  # noqa: E402
from conformal_gcs.recursive.loop import RunResult, StepSnapshot, TaskSpec  # noqa: E402
from conformal_gcs.visualization import palette as pal  # noqa: E402
from conformal_gcs.visualization.scene_viz import cross_section  # noqa: E402,F401  (shared with the filmstrip/cube/slider)

# All colours come from conformal_gcs/visualization/palette.py (one colour per object class).
ROBOT_COLOR = pal.ROBOT
AGENT_COLOR = pal.OBSTACLE  # an obstacle agent
BRANCH_COLOR = pal.AGENT_COLORS[0]  # one agent per test scene: its branches share this colour and differ by marker
# Prediction tubes: a gradient per agent type, darker = further into the future (also by lightness, so it survives
# colour-vision deficiencies)
TUBE_CMAPS = {"obstacle": pal.tube_cmap("obstacle"), "key": pal.tube_cmap("key")}
TUBE_ALPHA = 0.32  # opacity of the tube fill; the colour bar is drawn at the same opacity (over white)
TUBE_CMAPS_SHOWN = {
    kind: matplotlib.colors.ListedColormap(
        TUBE_ALPHA * cmap(np.linspace(0, 1, 256))[:, :3] + (1 - TUBE_ALPHA), name=f"{kind}_tube_as_drawn")
    for kind, cmap in TUBE_CMAPS.items()
}


def _branch_marker(m: int) -> str:
    return pal.BRANCH_MARKERS[m % len(pal.BRANCH_MARKERS)]


# ----------------------------------------------------------------------------- geometry helpers
def _interval(task: TaskSpec, t: float) -> int:
    return int(np.clip(np.searchsorted(task.tau, t + 1e-9, side="right") - 1, 0, task.n_anchor - 1))


def _snapshot_at(res: RunResult, t: float, task: TaskSpec) -> Optional[StepSnapshot]:
    """The snapshot of the last replanning step at or before time t."""
    best = None
    for sn in res.snapshots:
        if sn.t <= t + 1e-9:
            best = sn
    return best if best is not None else (res.snapshots[0] if res.snapshots else None)


def _interp(times: np.ndarray, pos: np.ndarray, t: float) -> np.ndarray:
    return np.array([np.interp(t, times, pos[:, d]) for d in range(2)])


# ----------------------------------------------------------------------------- tube slices
def _lead_norm(task: TaskSpec) -> matplotlib.colors.Normalize:
    return matplotlib.colors.Normalize(0.0, task.T)


def _tube_slices(task: TaskSpec, snap: StepSnapshot, t: float, n_slices: int):
    """Cross-sections of the certificate held at `snap`, for every interval that has not ended at time `t`.

    Returns `(lead, polygon, kind)` triples; `lead = t_cut - t` is how far into the future the slice lies. Each
    remaining interval is cut at `n_slices` times spread over its not-yet-elapsed part."""
    out = []
    tau = task.tau
    for k in range(task.n_anchor):
        if tau[k + 1] <= t + 1e-9:
            continue
        a = max(float(tau[k]), t)
        cuts = [a + (j + 0.5) / n_slices * (float(tau[k + 1]) - a) for j in range(n_slices)]
        for tc in cuts:
            for poly in snap.obstacle.get(k, []):
                V = cross_section(poly, tc)
                if V is not None:
                    out.append((tc - t, tc, V, "obstacle"))
            for _step, kk, poly in snap.key_pieces:
                if kk == k:
                    V = cross_section(poly, tc)
                    if V is not None:
                        out.append((tc - t, tc, V, "key"))
    return out


# ----------------------------------------------------------------------------- one panel
def _draw_panel(
    ax, task: TaskSpec, res: RunResult, agent_fine: np.ndarray, t: float, title: str, mode_names: Sequence[str],
    snap: Optional[StepSnapshot] = None, n_slices: int = 2,
) -> None:
    """World at time `t`. The certificate held at the active step is drawn in full: every interval from now on,
    coloured by how far into the future it lies (darker = further; obstacle tube vermillion -> indigo, key tube
    yellow -> teal)."""
    x0, x1, y0, y1 = task.field_bounds
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    snap = snap if snap is not None else _snapshot_at(res, t, task)
    agents = [agent_fine] if np.ndim(agent_fine) == 2 else list(agent_fine)
    roles = task.agent_roles
    t_fine = np.linspace(0.0, task.T, agents[0].shape[0])
    norm = _lead_norm(task)
    names_by_agent = [list(mode_names)] if len(mode_names) and isinstance(mode_names[0], str) else list(mode_names)

    for lo, hi in task.walls:
        ax.add_patch(Rectangle(lo, *(hi - lo), facecolor=pal.WALL, edgecolor="none"))
    key_times = getattr(res, "key_times_true", None) or [res.key_time_true]  # old results: one key
    key_ordinal = {a: n for n, a in enumerate(a for a, r in enumerate(roles) if r.kind == "key")}  # K1, K2, ...
    for d, (lo, hi) in enumerate(task.door_boxes):
        keys_of_door = [a for a, r in enumerate(roles) if r.kind == "key" and r.door == d]
        t_open = min([key_times[a] for a in keys_of_door if a < len(key_times)], default=float("inf"))
        if np.isfinite(t_open) and t_open <= t + 1e-9:  # the TRUE pickup time; door open: outline only, no fill
            ax.add_patch(Rectangle(lo, *(hi - lo), facecolor="none", edgecolor=pal.DOOR_EDGE, lw=2.4))
        else:  # closed: filled, with the darker frame
            ax.add_patch(Rectangle(lo, *(hi - lo), facecolor=pal.DOOR, edgecolor=pal.DOOR_EDGE, lw=2.0, alpha=0.95))
        # the door carries the number of its key (D1 opens with K1), written in black at its centre
        if keys_of_door:
            ax.text(*(0.5 * (np.asarray(lo) + np.asarray(hi))), f"D{key_ordinal[keys_of_door[0]] + 1}",
                    ha="center", va="center", fontsize=7, fontweight="bold", color="black", zorder=3)
    ax.plot(*task.robot_start, "k*", ms=11, zorder=6)
    ax.plot(*task.goal, marker="*", mfc=pal.GOAL, mec="k", ms=13, ls="", zorder=6)

    cls_txt = ""
    if snap is not None:
        # The certificate is a UNION of pieces, so all pieces of one slice are filled as ONE compound path (nonzero
        # winding, all polygons counter-clockwise): overlaps between pieces neither darken nor leave seams.
        groups: Dict = {}
        for lead, tc, V, kind in _tube_slices(task, snap, t, n_slices):
            groups.setdefault((kind, round(tc, 6)), (lead, []))[1].append(V)
        for (kind, _tc), (lead, polys) in sorted(groups.items(), key=lambda kv: -kv[1][0]):  # far first
            col = TUBE_CMAPS[kind](norm(min(lead, task.T)))
            verts, codes = [], []
            for V in polys:
                verts.extend(list(V) + [V[0]])
                codes.extend([MplPath.MOVETO] + [MplPath.LINETO] * (len(V) - 1) + [MplPath.CLOSEPOLY])
            path = MplPath(np.asarray(verts), codes)
            ax.add_patch(PathPatch(path, facecolor=col, alpha=TUBE_ALPHA, edgecolor="none", zorder=2))
        classes = getattr(snap, "classified_modes", None) or [snap.classified_mode]
        parts = []
        for a, c in enumerate(classes):
            names = names_by_agent[min(a, len(names_by_agent) - 1)]
            parts.append("not revealed" if c < 0 else names[c])
        cls_txt = parts[0] if len(parts) == 1 else ", ".join(
            f"{(roles[a].name or roles[a].kind + str(a))}: {p}" for a, p in enumerate(parts))

    # agents: true body now (disk for an obstacle, L_inf square for a key) and the trail so far
    upto = t_fine <= t + 1e-9
    n_keys_drawn = 0
    for role, af in zip(roles, agents):
        ax.plot(af[upto, 0], af[upto, 1], color=AGENT_COLOR if role.kind == "obstacle" else pal.KEY_EDGE,
                lw=1.2, alpha=0.6, zorder=3)
        a_now = _interp(t_fine, af, t)
        if role.kind == "obstacle":
            ax.add_patch(Circle(a_now, role.rho, facecolor=AGENT_COLOR, alpha=0.45, edgecolor=AGENT_COLOR, zorder=4))
        else:  # every key has the same colour; with several keys the number (K1, K2) is written next to the marker
            ax.add_patch(Rectangle(a_now - role.rho, 2 * role.rho, 2 * role.rho, facecolor="none",
                                   edgecolor=pal.KEY_EDGE, lw=1.6, zorder=4))
            ax.plot(*a_now, marker="D", mfc=pal.KEY, mec="k", ms=7, ls="", zorder=5)
            if sum(r.kind == "key" for r in roles) > 1:
                ax.annotate(f"K{n_keys_drawn + 1}", a_now, xytext=(6, 6), textcoords="offset points", fontsize=7,
                            fontweight="bold", color="black", zorder=6)
            n_keys_drawn += 1

    # robot: executed path so far, planned continuation, position now
    if res.returned and len(res.times) > 1:
        done = res.times <= t + 1e-9
        r_now = _interp(res.times, res.positions, t)
        path = np.vstack([res.positions[done], r_now[None, :]])
        ax.plot(path[:, 0], path[:, 1], color=ROBOT_COLOR, lw=2.4, zorder=5)
        if snap is not None and snap.plan_times is not None:
            ahead = snap.plan_times >= t - 1e-9
            if ahead.sum() > 1:
                ax.plot(snap.plan_positions[ahead, 0], snap.plan_positions[ahead, 1], color=ROBOT_COLOR, lw=1.4,
                        ls="--", zorder=5)
        ax.plot(*r_now, "o", color=ROBOT_COLOR, mec="k", ms=8, zorder=7)
    else:
        ax.plot(*task.robot_start, "o", color=ROBOT_COLOR, mec="k", ms=8, zorder=7)
    step_txt = f"step {snap.s}, " if snap is not None else ""
    label = "classifier" if len(roles) == 1 else "classifiers"
    ax.set_title(f"{title}\n{step_txt}t = {t:.1f} s, {label}: {cls_txt}", fontsize=8 if len(roles) > 1 else 9)


def _legend_handles(task: TaskSpec) -> List:
    h = [
        Line2D([], [], color=ROBOT_COLOR, lw=2.4, label="robot, executed"),
        Line2D([], [], color=ROBOT_COLOR, lw=1.4, ls="--", label="robot, current plan"),
        Line2D([], [], marker="*", mfc="k", mec="k", ms=11, ls="", label="robot start"),
        Line2D([], [], marker="*", mfc=pal.GOAL, mec="k", ms=13, ls="", label="goal"),
    ]
    roles = task.agent_roles
    if any(r.kind == "obstacle" for r in roles):
        h.append(Line2D([], [], marker="o", mfc=AGENT_COLOR, mec=AGENT_COLOR, ls="", alpha=0.5,
                        label="obstacle now (disk, radius rho)"))
    n_keys = sum(r.kind == "key" for r in roles)
    for i in range(n_keys):
        tag = f" {i + 1}" if n_keys > 1 else ""
        h.append(Line2D([], [], marker="D", mfc=pal.KEY, mec="k", ls="", label=f"key{tag} now (K{i + 1})"))
    if n_keys:
        h.append(Patch(facecolor="none", edgecolor=pal.KEY_EDGE, lw=1.6,
                       label="pickup zone: the robot picks the key up when inside this square"))
        h.append(Patch(facecolor=pal.DOOR, edgecolor=pal.DOOR_EDGE, lw=2.0, alpha=0.95,
                       label="door closed (key not yet picked up)"))
        h.append(Patch(facecolor="none", edgecolor=pal.DOOR_EDGE, lw=2.4, label="door open (key picked up)"))
    return h


def _decorate_figure(fig, task: TaskSpec) -> None:
    """Colour bar(s) (lead time of the tube: one per agent type that occurs) and legend along the bottom."""
    kinds = [k for k, present in (("obstacle", any(r.kind == "obstacle" for r in task.agent_roles)),
                                  ("key", any(r.kind == "key" for r in task.agent_roles))) if present] or ["obstacle"]
    ys = [0.175] if len(kinds) == 1 else [0.235, 0.165]
    for kind, y in zip(kinds, ys):
        cax = fig.add_axes([0.30, y, 0.40, 0.014])
        sm = plt.cm.ScalarMappable(cmap=TUBE_CMAPS_SHOWN[kind], norm=_lead_norm(task))
        cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
        cb.set_label(f"{kind} tube: how far into the future the prediction lies (s)", fontsize=8)
        cb.ax.tick_params(labelsize=8)
    fig.legend(handles=_legend_handles(task), loc="lower center", ncol=2, frameon=False, fontsize=8,
               bbox_to_anchor=(0.5, 0.0))


# ----------------------------------------------------------------------------- scene grid
def plot_scene_grid(
    task: TaskSpec, agent_fine: np.ndarray, open_res: Optional[RunResult], closed_res: RunResult, path: Path,
    mode_names: Sequence[str], header: str = "", n_cols: int = 5,
) -> None:
    """`open_res` None (closed-loop-only example): a single row, the closed loop."""
    steps = [sn.s for sn in closed_res.snapshots] or [0]
    if len(steps) > n_cols:
        steps = sorted({steps[i] for i in np.linspace(0, len(steps) - 1, n_cols).round().astype(int)})
    n = len(steps)
    rows = 1 if open_res is None else 2
    fig, axes = plt.subplots(rows, n, figsize=(3.3 * n, 8.6 if rows == 2 else 5.4), squeeze=False)
    for j, s in enumerate(steps):
        t = float(task.tau[s])
        snap_c = next((sn for sn in closed_res.snapshots if sn.s == s), None)
        if open_res is not None:
            _draw_panel(axes[0, j], task, open_res, agent_fine, t, "open loop", mode_names,
                        snap=_snapshot_at(open_res, 0.0, task))
        _draw_panel(axes[rows - 1, j], task, closed_res, agent_fine, t, "closed loop", mode_names, snap=snap_c)
    fig.suptitle(header, fontsize=10)
    if rows == 2:
        fig.subplots_adjust(left=0.02, right=0.98, top=0.88, bottom=0.26, wspace=0.08, hspace=0.5)
    else:
        fig.subplots_adjust(left=0.02, right=0.98, top=0.84, bottom=0.36, wspace=0.08)
    _decorate_figure(fig, task)
    fig.savefig(path, dpi=140)
    plt.close(fig)


# ----------------------------------------------------------------------------- video
def make_video(
    task: TaskSpec, agent_fine: np.ndarray, open_res: Optional[RunResult], closed_res: RunResult, path: Path,
    mode_names: Sequence[str], header: str = "", fps: int = 12,
) -> Path:
    """One simulated second per video second. mp4 if ffmpeg is available, otherwise gif. Returns the written path.
    `open_res` None (closed-loop-only example): a single panel."""
    ts = np.linspace(0.0, task.T, int(round(task.T * fps)) + 1)
    fig, axes = plt.subplots(1, 1 if open_res is None else 2, figsize=(6.2 if open_res is None else 11, 7.4),
                             squeeze=False)
    axes = list(axes[0])
    fig.subplots_adjust(left=0.02, right=0.98, top=0.84, bottom=0.28, wspace=0.08)
    _decorate_figure(fig, task)

    def update(i: int):
        t = float(ts[i])
        for ax in axes:
            ax.clear()
        if open_res is not None:
            _draw_panel(axes[0], task, open_res, agent_fine, t, "open loop", mode_names,
                        snap=_snapshot_at(open_res, 0.0, task), n_slices=1)
        _draw_panel(axes[-1], task, closed_res, agent_fine, t, "closed loop", mode_names, n_slices=1)
        fig.suptitle(header, fontsize=10)
        return []

    anim = animation.FuncAnimation(fig, update, frames=len(ts), interval=1000 / fps, blit=False)
    if animation.writers.is_available("ffmpeg"):
        out = path.with_suffix(".mp4")
        anim.save(out, writer=animation.FFMpegWriter(fps=fps, bitrate=1800), dpi=100)
    else:
        out = path.with_suffix(".gif")
        anim.save(out, writer=animation.PillowWriter(fps=fps), dpi=80)
    plt.close(fig)
    return out


# ----------------------------------------------------------------------------- summary over scenes
def _wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(c - h, 0.0), min(c + h, 1.0)


def _plot_summary_closed_only(rows: List[Dict], task: TaskSpec, delta: float, mode_names: Sequence[str],
                              path: Path) -> None:
    """Same three panels without an open loop: arrival per scene, closed-loop violation rate, certificate size."""
    n = len(rows)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    lim = task.T
    fail = lim * 1.1
    ax = axes[0]
    ac = np.array([r["closed"]["arrival_time"] if r["closed"]["reached_goal"] and r["closed"]["arrival_time"] is not None
                   else np.nan for r in rows])
    for m, name in enumerate(mode_names):
        sel = np.array([r["agent_mode"] == m for r in rows])
        idx = np.arange(n)[sel]
        ax.scatter(idx, np.where(np.isfinite(ac[sel]), ac[sel], fail), s=28, color=BRANCH_COLOR, marker=_branch_marker(m),
                   label=f"agent branch: {name}", alpha=0.85, edgecolor="k", linewidth=0.4)
    ticks = list(np.linspace(0, lim, 5)) + [fail]
    ax.set_yticks(ticks)
    ax.set_yticklabels([f"{x:.0f}" for x in ticks[:-1]] + ["none"])
    ax.axhline(lim, color="0.8", lw=0.8)
    ax.set_xlabel("test scene")
    ax.set_ylabel("arrival time, closed loop (s)")
    ax.set_title(f"arrival per scene (n={n}); reached in {int(np.isfinite(ac).sum())}", fontsize=9)
    ax.legend(frameon=False, fontsize=8, loc="best")

    ax = axes[1]
    k = int(sum(r["closed"]["violation"] for r in rows))
    lo, hi = _wilson(k, n)
    p = k / max(n, 1)
    ax.bar(0, p, 0.55, color=pal.LOOP_CLOSED)
    ax.errorbar(0, p, yerr=[[p - lo], [hi - p]], color="k", capsize=5)
    ax.text(0, hi + 0.01, f"{k}/{n}", ha="center", fontsize=9)
    ax.axhline(delta, color=pal.REFERENCE_LINE, ls="--", lw=1.0, label=f"delta = {delta}")
    ret, got = np.mean([r["closed"]["returned"] for r in rows]), np.mean([r["closed"]["reached_goal"] for r in rows])
    ax.set_xticks([0])
    ax.set_xticklabels([f"closed loop\nreturned {ret:.0%}, reached {got:.0%}"], fontsize=9)
    ax.set_ylabel("P(returns trajectory and violates)  [95% Wilson]")
    ax.set_ylim(0, max(2.2 * delta, 1.25 * hi))
    ax.set_title("violation rate vs. guarantee (open loop not run)", fontsize=9)
    ax.legend(frameon=False)

    ax = axes[2]
    has_obstacle = any(r.kind == "obstacle" for r in task.agent_roles)
    field = "obstacle_occupancy" if has_obstacle else "key_occupancy"
    n_steps = max((len(r["closed"]["steps"]) for r in rows), default=1)
    for m, name in enumerate(mode_names):
        sel = [r for r in rows if r["agent_mode"] == m]
        if not sel:
            continue
        curve = [np.mean([r["closed"]["steps"][s][field] for r in sel if len(r["closed"]["steps"]) > s] or [np.nan])
                 for s in range(n_steps)]
        ax.plot(range(n_steps), curve, ls="-", marker=_branch_marker(m), color=BRANCH_COLOR,
                label=f"closed loop, {name}")
    ax.set_xlabel("replanning step s")
    ax.set_xticks(range(n_steps))
    ax.set_ylabel("fraction of field x [0, T] inside the certificate")
    ax.set_title("obstacle certificate size (smaller = more free space)" if has_obstacle else
                 "key certificate size (larger = key certified over more space-time)", fontsize=9)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_summary(rows: List[Dict], task: TaskSpec, delta: float, mode_names: Sequence[str], path: Path) -> None:
    if rows and all(r["open"].get("skipped") for r in rows):
        return _plot_summary_closed_only(rows, task, delta, mode_names, path)
    n = len(rows)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    rng = np.random.default_rng(0)

    # (1) paired arrival times; "none" = no trajectory that reached the goal
    ax = axes[0]
    ao = np.array([r["open"]["arrival_time"] if r["open"]["reached_goal"] and r["open"]["arrival_time"] is not None
                   else np.nan for r in rows])
    ac = np.array([r["closed"]["arrival_time"] if r["closed"]["reached_goal"] and r["closed"]["arrival_time"] is not None
                   else np.nan for r in rows])
    lim = task.T
    fail = lim * 1.1
    px = np.where(np.isfinite(ao), ao, fail)
    py = np.where(np.isfinite(ac), ac, fail)
    jx = rng.normal(0, 0.02 * lim, n) * (~np.isfinite(ao))
    jy = rng.normal(0, 0.02 * lim, n) * (~np.isfinite(ac))
    ax.plot([0, fail], [0, fail], color="0.7", lw=1)
    ax.axvline(lim * 1.05, color="0.8", lw=0.8)
    ax.axhline(lim * 1.05, color="0.8", lw=0.8)
    for m, name in enumerate(mode_names):
        sel = np.array([r["agent_mode"] == m for r in rows])
        ax.scatter(px[sel] + jx[sel], py[sel] + jy[sel], s=28, color=BRANCH_COLOR, marker=_branch_marker(m),
                   label=f"agent branch: {name}", alpha=0.85, edgecolor="k", linewidth=0.4)
    ticks = list(np.linspace(0, lim, 5)) + [fail]
    labels = [f"{x:.0f}" for x in ticks[:-1]] + ["none"]
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels)
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels)
    ax.set_xlim(-0.03 * lim, fail * 1.04)
    ax.set_ylim(-0.03 * lim, fail * 1.04)
    ax.set_xlabel("arrival time, open loop (s)")
    ax.set_ylabel("arrival time, closed loop (s)")
    both = np.isfinite(ao) & np.isfinite(ac)
    faster, slower = int(np.sum(ac[both] < ao[both] - 1e-6)), int(np.sum(ac[both] > ao[both] + 1e-6))
    ax.set_title(f"arrival per scene (n={n}); below diagonal = closed loop faster\n"
                 f"both reached: closed faster {faster}, slower {slower}, tie {int(both.sum()) - faster - slower}",
                 fontsize=9)
    ax.legend(frameon=False, fontsize=8, loc="upper left")

    # (2) violation rate with a Wilson interval and the delta line
    ax = axes[1]
    top = 2.2 * delta
    for j, mode in enumerate(("open", "closed")):
        k = int(sum(r[mode]["violation"] for r in rows))
        lo, hi = _wilson(k, n)
        top = max(top, 1.25 * hi)
        p = k / max(n, 1)
        ax.bar(j, p, 0.55, color=[pal.LOOP_OPEN, pal.LOOP_CLOSED][j])
        ax.errorbar(j, p, yerr=[[p - lo], [hi - p]], color="k", capsize=5)
        ax.text(j, hi + 0.01, f"{k}/{n}", ha="center", fontsize=9)
    ax.axhline(delta, color=pal.REFERENCE_LINE, ls="--", lw=1.0, label=f"delta = {delta}")
    ret = [np.mean([r[m]["returned"] for r in rows]) for m in ("open", "closed")]
    got = [np.mean([r[m]["reached_goal"] for r in rows]) for m in ("open", "closed")]
    ax.set_xticks([0, 1])
    ax.set_xticklabels([f"open loop\nreturned {ret[0]:.0%}, reached {got[0]:.0%}",
                        f"closed loop\nreturned {ret[1]:.0%}, reached {got[1]:.0%}"], fontsize=9)
    ax.set_ylabel("P(returns trajectory and violates)  [95% Wilson]")
    ax.set_ylim(0, top)
    ax.set_title("violation rate vs. guarantee", fontsize=9)
    ax.legend(frameon=False)

    # (3) certificate occupancy per replanning step (mean over scenes, per agent branch)
    ax = axes[2]
    has_obstacle = any(r.kind == "obstacle" for r in task.agent_roles)
    field = "obstacle_occupancy" if has_obstacle else "key_occupancy"
    n_steps = max((len(r["closed"]["steps"]) for r in rows), default=1)
    for m, name in enumerate(mode_names):
        col = BRANCH_COLOR
        sel = [r for r in rows if r["agent_mode"] == m]
        if not sel:
            continue
        curve = [np.mean([r["closed"]["steps"][s][field] for r in sel if len(r["closed"]["steps"]) > s] or [np.nan])
                 for s in range(n_steps)]
        base = np.mean([r["open"]["steps"][0][field] for r in sel if r["open"]["steps"]])
        ax.plot(range(n_steps), curve, ls="-", marker=_branch_marker(m), color=col, label=f"closed loop, {name}")
        ax.axhline(base, color=col, ls="--", lw=1.2)
    ax.plot([], [], "k--", label="open loop (one plan)")
    ax.set_xlabel("replanning step s")
    ax.set_xticks(range(n_steps))
    ax.set_ylabel("fraction of field x [0, T] inside the certificate")
    ax.set_title("obstacle certificate size (smaller = more free space)" if has_obstacle else
                 "key certificate size (larger = key certified over more space-time)", fontsize=9)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
