"""2D animation of obstacles, regions and robot trajectories, rendered to MP4 with matplotlib's `FFMpegWriter`
(needs a system `ffmpeg`)."""
from __future__ import annotations

import shutil
from typing import List, Optional, Tuple

import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter, FuncAnimation
from matplotlib.lines import Line2D
from matplotlib.patches import Patch as MplLegendPatch
from matplotlib.patches import Polygon as MplPolygon

from .. import geometry
from ..config import ScenarioConfig
from ..conformal.spacetime_obstacle import SpacetimeSlab
from ..planning.gcs_backend import PlannedTrajectory
from . import palette as pal
from .labels import robot_legend_label
from .spacetime_plot_3d import _trajectory_stats, _tube_t_max, door_open_times, reaches_goal, trajectory_arrival_time

# legend text per tube mode; "static", "door" and "key" are fixed regions, not prediction modes
_TUBE_LEGEND_LABELS = {
    "static": "obstacle prediction",
    "door": "door",
    "key": "key: guaranteed-reachable region",
    "key_uncertainty": "key uncertainty region",
    "wall": "obstacle wall",
    # two independent keys of the two-key example
    "key_a": "K1: guaranteed-reachable region",
    "key_a_uncertainty": "K1 uncertainty region",
    "key_b": "K2: guaranteed-reachable region",
    "key_b_uncertainty": "K2 uncertainty region",
    # two independent doors of the two-key example, labelled inside their boxes
    "door_1": "D1",
    "door_2": "D2",
}


def _tube_legend_label(mode_name: str) -> str:
    if mode_name.startswith("obstacle_"):
        return f"obstacle {mode_name.removeprefix('obstacle_').upper()} prediction"
    if mode_name in _TUBE_LEGEND_LABELS:
        return _TUBE_LEGEND_LABELS[mode_name]
    if pal.slab_class(mode_name) == "obstacle_tube":
        return "obstacle"
    return f"mode: {mode_name}"


# Drawing style per slab (palette.py): door / key / wall solid with frame; prediction tubes (obstacle, raw key
# uncertainty) translucent without frame, coloured by the tube gradient (darker = later). K1/K2 and D1/D2 share
# their class colour and are labelled.
_SOLID_STYLES = {
    "door": {"facecolor": pal.DOOR, "edgecolor": pal.DOOR_EDGE, "alpha": 0.95, "linewidth": 2.0},
    "key": {"facecolor": pal.KEY, "edgecolor": pal.KEY_EDGE, "alpha": 0.9, "linewidth": 1.5},
    "wall": {"facecolor": pal.WALL, "edgecolor": "black", "alpha": 0.9, "linewidth": 1.5},
}
_TUBE_ALPHA = 0.3
_INLINE_KEY_LABELS = {"key_a": "K1", "key_b": "K2"}  # drawn at the centre of the key region in every frame


def _slab_style(mode_name: str, frac: float = 0.5) -> dict:
    """Patch style of one slab. `frac` in [0, 1] only matters for tubes: where on the tube gradient the colour lies
    (0 = t = 0, 1 = end of the tube horizon)."""
    cls = pal.slab_class(mode_name)
    if cls in _SOLID_STYLES:
        return _SOLID_STYLES[cls]
    return {"facecolor": pal.tube_hex(pal.tube_kind_of(mode_name), frac), "edgecolor": "none", "alpha": _TUBE_ALPHA,
            "linewidth": 0}


def _overlay_edge(mode_name: str) -> str:
    """Outline colour of a bounding-cone overlay: the class frame colour, or the darkest end of the tube gradient."""
    cls = pal.slab_class(mode_name)
    if cls in _SOLID_STYLES:
        return _SOLID_STYLES[cls]["edgecolor"]
    return pal.tube_hex(pal.tube_kind_of(mode_name), 1.0)


# extra robots share the robot colour and differ by line style and marker
def _extra_robot_style(i: int) -> Tuple[str, str]:
    return (pal.EXTRA_ROBOT_LINESTYLES[i % len(pal.EXTRA_ROBOT_LINESTYLES)],
            pal.EXTRA_ROBOT_MARKERS[i % len(pal.EXTRA_ROBOT_MARKERS)])


_LEGEND_HANDLELENGTH = 3.0  # legend handle length in font sizes: shows the line on both
# sides of the marker


def _robot_legend_handle(label: str, linestyle: str, marker: str, fontsize: float) -> Line2D:
    """Legend symbol of an extra robot: its line style through its marker, with the dash phase shifted so that a dash
    is centred under the marker."""
    width = 2.0
    _, seq = mlines._get_dash_pattern(linestyle)  # unscaled (on, off, ...) lengths in units of the line width
    if not seq:  # solid
        return Line2D([], [], color=pal.ROBOT, linewidth=width, marker=marker, markeredgecolor="black", markersize=10,
                      label=label)
    handle = _LEGEND_HANDLELENGTH * fontsize  # points; the marker sits in the middle
    period = sum(seq) * width
    shift = (seq[0] * width / 2 - handle / 2) % period  # put the middle of the first dash at the handle's middle
    return Line2D([], [], color=pal.ROBOT, linewidth=width, linestyle=(shift / width, tuple(seq)), marker=marker,
                  markeredgecolor="black", markersize=10, label=label)


def render_animation(
    output_path: str,
    scenario: ScenarioConfig,
    test_traj_fine: Optional[np.ndarray],  # (n_future_fine + 1, 2) true obstacle centroid; None: no obstacle
    slabs: List[SpacetimeSlab],  # spacetime regions drawn as translucent cross-sections
    trajectory: PlannedTrajectory,
    bounding_slabs: Optional[List[SpacetimeSlab]] = None,  # simplified planning regions,
    # drawn as dashed outlines
    extra_trajectories: Optional[List[Tuple[str, PlannedTrajectory]]] = None,  # extra (label, trajectory) pairs
    trajectory_label: str = "robot",  # legend label of the primary trajectory
    event_labels: Optional[List[Tuple[PlannedTrajectory, str]]] = None,  # (trajectory, message) pairs:
    # the message is shown from the trajectory's last time on (e.g. "OUT OF TIME")
    stats_messages: Optional[List[Tuple[PlannedTrajectory, str]]] = None,  # (trajectory,
    # message) pairs: replaces that robot's line in the stats box from its last time on
    fps: int = 20,
    n_frames: int = 150,
    legend_loc: str = "center right",  # legend location
    extra_obstacles: Optional[List[Tuple[np.ndarray, float]]] = None,  # further true obstacles:
    # (fine-grid centroid trajectory (n_future_fine + 1, 2), initial heading) each, same footprint and style
    companions: bool = True,  # also write `<stem>_slider.html` and
    # `<stem>_filmstrip.png/.pdf` (scene_viz.py)
    hold_seconds: float = 2.0,  # how long the final frame is held
    title: str = "Open Loop",  # headline, `labels.example_title("open", "<Name>")` -> "Open Loop: <Name>-Example"
    legend_bbox: Optional[Tuple[float, float]] = None,  # `bbox_to_anchor` of the legend (axes coordinates)
) -> None:
    n_robots = 1 + len(extra_trajectories or [])
    trajectory_label = robot_legend_label(trajectory_label, n_robots)
    extra_trajectories = [(robot_legend_label(l, n_robots), tr) for l, tr in (extra_trajectories or [])]
    # A door is a barrier until its key is picked up, then it is drawn as an outline only (like the closed-loop
    # videos). With several robots in one panel the door opens at the EARLIEST pickup.
    door_open: dict = {}
    for tr in [trajectory] + [tr for _, tr in extra_trajectories]:
        for d, t_open in door_open_times(slabs, tr).items():
            door_open[d] = min(door_open.get(d, np.inf), t_open)
    show_obstacle = test_traj_fine is not None
    # Render window [0, latest goal arrival]: the open-loop guarantee ends at the arrival. The last frame is held for
    # `hold_seconds` with the arrival times and distances on screen.
    shown = [trajectory] + [tr for _, tr in (extra_trajectories or [])]
    t_end = max(trajectory_arrival_time(traj, scenario.goal) for traj in shown)
    all_reached = all(reaches_goal(tr, scenario.goal) for tr in shown)
    end_note = "goal reached, end of run" if all_reached else "end of run"
    render_times = np.linspace(0.0, float(t_end), n_frames)
    n_hold = max(0, int(round(hold_seconds * fps)))

    if show_obstacle:
        fine_times = scenario.dt_fine * np.arange(scenario.n_future_fine + 1)
        obs_x = np.interp(render_times, fine_times, test_traj_fine[:, 0])
        obs_y = np.interp(render_times, fine_times, test_traj_fine[:, 1])
        dxy = np.gradient(np.stack([obs_x, obs_y], axis=1), render_times, axis=0)
        # heading only where there is real motion (np.interp leaves ~1e-14 noise), else hold the last one
        speed = np.linalg.norm(dxy, axis=1)
        moving = speed > 1e-6
        raw_heading = np.arctan2(dxy[:, 1], dxy[:, 0])
        obs_heading = np.zeros_like(raw_heading)
        # start with the obstacle's initial heading
        last_heading = scenario.obstacle_initial_heading
        for i in range(len(obs_heading)):
            if moving[i]:
                last_heading = raw_heading[i]
            obs_heading[i] = last_heading

    robot_x = np.interp(render_times, trajectory.times, trajectory.positions[:, 0])
    robot_y = np.interp(render_times, trajectory.times, trajectory.positions[:, 1])

    extra_xy = [
        (
            label,
            np.interp(render_times, traj.times, traj.positions[:, 0]),
            np.interp(render_times, traj.times, traj.positions[:, 1]),
        )
        for label, traj in (extra_trajectories or [])
    ]

    xmin, xmax, ymin, ymax = scenario.field_bounds
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_aspect("equal")
    ax.set_title(title)

    ax.plot(*scenario.start, marker="*", color=pal.START, markersize=14, linestyle="", label="start")
    ax.plot(*scenario.goal, marker="*", color=pal.GOAL, markersize=14, linestyle="",
            markeredgecolor="black", label="goal")

    (robot_trail,) = ax.plot([], [], color=pal.ROBOT, linewidth=2, alpha=0.7)
    (robot_dot,) = ax.plot([], [], marker="o", color=pal.ROBOT, markeredgecolor="black", markersize=10,
                           label=trajectory_label)
    extra_robot_artists = []  # (trail, dot) per extra trajectory
    extra_legend_handles = []  # one legend symbol (line through the marker) per extra trajectory
    legend_fontsize = 8
    for i, (label, _, _) in enumerate(extra_xy):
        linestyle, marker = _extra_robot_style(i)
        (extra_trail,) = ax.plot([], [], color=pal.ROBOT, linestyle=linestyle, linewidth=2, alpha=0.7)
        # the legend symbol is a proxy with the line through the marker (`_robot_legend_handle`)
        (extra_dot,) = ax.plot([], [], marker=marker, color=pal.ROBOT, markeredgecolor="black", markersize=10,
                               linestyle="", label="_nolegend_")
        extra_legend_handles.append(_robot_legend_handle(label, linestyle, marker, legend_fontsize))
        extra_robot_artists.append((extra_trail, extra_dot))

    # per robot (duration, arc length), shown once the robot reaches the goal
    robot_stats = [(pal.ROBOT, "robot" if n_robots == 1 else trajectory_label, trajectory,
                    *_trajectory_stats(trajectory, scenario.goal))]
    for i, (label, traj) in enumerate(extra_trajectories or []):
        robot_stats.append((pal.ROBOT, label, traj, *_trajectory_stats(traj, scenario.goal)))
    stats_overrides = {id(traj): msg for traj, msg in (stats_messages or [])}
    obstacle_patch = None
    obs_trail = None
    if show_obstacle:
        obstacle_patch = MplPolygon(scenario.obstacle_vertices_local, closed=True,
                                     facecolor=pal.OBSTACLE, edgecolor="black", alpha=0.9, label="obstacle")
        ax.add_patch(obstacle_patch)
        (obs_trail,) = ax.plot([], [], color=pal.OBSTACLE, linewidth=1, alpha=0.5)
    extra_obs = []  # per extra obstacle: (x, y, heading, patch, trail), all sampled at `render_times`
    if extra_obstacles:
        extra_fine_times = scenario.dt_fine * np.arange(scenario.n_future_fine + 1)
        for traj_fine, initial_heading in extra_obstacles:
            ex = np.interp(render_times, extra_fine_times, traj_fine[:, 0])
            ey = np.interp(render_times, extra_fine_times, traj_fine[:, 1])
            edxy = np.gradient(np.stack([ex, ey], axis=1), render_times, axis=0)
            # same heading rule as the primary obstacle
            e_moving = np.linalg.norm(edxy, axis=1) > 1e-6
            e_raw = np.arctan2(edxy[:, 1], edxy[:, 0])
            eh = np.zeros_like(e_raw)
            last = float(initial_heading)
            for i in range(len(eh)):
                if e_moving[i]:
                    last = e_raw[i]
                eh[i] = last
            e_patch = MplPolygon(scenario.obstacle_vertices_local, closed=True,
                                 facecolor=pal.OBSTACLE, edgecolor="black", alpha=0.9)
            ax.add_patch(e_patch)
            (e_trail,) = ax.plot([], [], color=pal.OBSTACLE, linewidth=1, alpha=0.5)
            extra_obs.append((ex, ey, eh, e_patch, e_trail))

    tube_patches = []
    time_text = ax.text(0.02, 0.98, "", transform=ax.transAxes, va="top", fontsize=10,
                         bbox=dict(boxstyle="round", facecolor="white", alpha=0.8))
    stats_text = ax.text(0.98, 0.02, "", transform=ax.transAxes, ha="right", va="bottom", fontsize=9,
                          bbox=dict(boxstyle="round", facecolor="white", alpha=0.85))
    warn_text = None
    if trajectory.is_placeholder:
        warn_text = ax.text(
            0.5, 0.02, "PLACEHOLDER TRAJECTORY — NOT PLANNED (augmented-gcs not yet integrated)",
            transform=ax.transAxes, ha="center", va="bottom", fontsize=9, color=pal.ALERT_TEXT,
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.85),
        )

    # event labels (lower centre), shown once their trigger time has passed
    event_text = None
    if event_labels:
        event_text = ax.text(
            0.5, 0.25, "", transform=ax.transAxes, ha="center", va="center", fontsize=16, color=pal.ALERT_TEXT,
            weight="bold", bbox=dict(boxstyle="round", facecolor="white", alpha=0.9),
        )

    # one proxy legend patch per slab mode (the tube patches are recreated every frame)
    tube_legend_handles = []
    seen_labels = set()  # conformal modes share one "obstacle" row
    for mode in sorted({slab.mode for slab in slabs}):
        # "door_1"/"door_2" are labelled inside their boxes, not in the legend
        if mode.startswith("door_") or _tube_legend_label(mode) in seen_labels:
            continue
        seen_labels.add(_tube_legend_label(mode))
        tube_legend_handles.append(MplLegendPatch(label=_tube_legend_label(mode), **_slab_style(mode)))
    if door_open:  # the open door's look
        tube_legend_handles.append(MplLegendPatch(facecolor="none", edgecolor=pal.DOOR_EDGE, linewidth=2.4,
                                                  label="door open (key picked up)"))
    if bounding_slabs is not None:
        bound_labels = {}
        for mode in sorted({slab.mode for slab in bounding_slabs}):
            bound_labels.setdefault(f"bounding cone: {_tube_legend_label(mode)}", mode)
        tube_legend_handles += [MplLegendPatch(facecolor="none", edgecolor=_overlay_edge(mode), linewidth=1.6,
                                               label=label) for label, mode in bound_labels.items()]
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles=handles + extra_legend_handles + tube_legend_handles, loc=legend_loc, fontsize=legend_fontsize,
              handlelength=_LEGEND_HANDLELENGTH, bbox_to_anchor=legend_bbox)

    # "D1"/"D2" labels inside the named door boxes, drawn once
    for slab in slabs:
        if not slab.mode.startswith("door_"):
            continue
        cx, cy = slab.center_start[0], slab.center_start[1]
        ax.text(cx, cy, _tube_legend_label(slab.mode), ha="center", va="center",
                fontsize=11, color="black", weight="bold", zorder=6)

    def _tube_polygons_at(t: float, slab_list):
        # Past a mode's last t_end, hold its last cross-section (per mode), so regions do not vanish when the render
        # window runs past their horizon.
        polys = []
        if not slab_list:
            return polys
        mode_max_t_end: dict = {}
        for slab in slab_list:
            mode_max_t_end[slab.mode] = max(mode_max_t_end.get(slab.mode, slab.t_end), slab.t_end)
        for slab in slab_list:
            t_query = min(t, mode_max_t_end[slab.mode])
            if not (slab.t_start - 1e-9 <= t_query <= slab.t_end + 1e-9):
                continue
            frac = 0.0 if slab.t_end == slab.t_start else (t_query - slab.t_start) / (slab.t_end - slab.t_start)
            guess = slab.center_start + frac * (slab.center_end - slab.center_start)
            verts = geometry.cross_section_2d(slab.constraints, t_query, guess)
            if verts is not None:
                polys.append((slab.mode, verts, t_query))
        return polys

    dynamic_patches = []
    tube_t_max = _tube_t_max(slabs)  # the tube gradient reaches its last colour here

    def _init():
        robot_trail.set_data([], [])
        robot_dot.set_data([], [])
        artists = [robot_trail, robot_dot, time_text, stats_text]
        for extra_trail, extra_dot in extra_robot_artists:
            extra_trail.set_data([], [])
            extra_dot.set_data([], [])
            artists.extend([extra_trail, extra_dot])
        if show_obstacle:
            obs_trail.set_data([], [])
            artists.append(obs_trail)
        for _ex, _ey, _eh, _e_patch, e_trail in extra_obs:
            e_trail.set_data([], [])
            artists.append(e_trail)
        time_text.set_text("")
        stats_text.set_text("")
        if event_text is not None:
            event_text.set_text("")
        return artists

    def _update(frame_idx: int):
        for p in dynamic_patches:
            p.remove()
        dynamic_patches.clear()

        holding = frame_idx >= n_frames - 1  # the arrival frame and its hold frames: the scene is frozen
        frame_idx = min(frame_idx, n_frames - 1)
        t = render_times[frame_idx]
        # tubes are drawn independently of whether a true obstacle trajectory is given
        for mode_name, verts, t_q in _tube_polygons_at(t, slabs):
            # tubes darken with time: colour by where t_q lies in the tube horizon
            style = _slab_style(mode_name, min(t_q / tube_t_max, 1.0))
            if door_open.get(mode_name, np.inf) <= t + 1e-9:  # key picked up: the door is open, outline only
                style = {"facecolor": "none", "edgecolor": pal.DOOR_EDGE, "alpha": 1.0, "linewidth": 2.4}
            patch = MplPolygon(verts, closed=True, zorder=1, **style)
            ax.add_patch(patch)
            dynamic_patches.append(patch)
            key_label = _INLINE_KEY_LABELS.get(mode_name)
            if key_label is not None:  # K1 / K2: same colour, told apart by the label at the region's centre
                cx, cy = verts.mean(axis=0)
                dynamic_patches.append(ax.text(cx, cy, key_label, ha="center", va="center", fontsize=11,
                                               color="black", weight="bold", zorder=6))
        if bounding_slabs is not None:
            for mode_name, verts, _t_q in _tube_polygons_at(t, bounding_slabs):
                patch = MplPolygon(verts, closed=True, fill=False, edgecolor=_overlay_edge(mode_name),
                                    linewidth=1.6, zorder=2)
                ax.add_patch(patch)
                dynamic_patches.append(patch)

        if show_obstacle:
            obstacle_patch.set_xy(geometry.rotate_translate(
                scenario.obstacle_vertices_local, obs_heading[frame_idx], np.array([obs_x[frame_idx], obs_y[frame_idx]])
            ))
            obs_trail.set_data(obs_x[: frame_idx + 1], obs_y[: frame_idx + 1])
        for ex, ey, eh, e_patch, e_trail in extra_obs:
            e_patch.set_xy(geometry.rotate_translate(
                scenario.obstacle_vertices_local, eh[frame_idx], np.array([ex[frame_idx], ey[frame_idx]])
            ))
            e_trail.set_data(ex[: frame_idx + 1], ey[: frame_idx + 1])
        robot_trail.set_data(robot_x[: frame_idx + 1], robot_y[: frame_idx + 1])
        robot_dot.set_data([robot_x[frame_idx]], [robot_y[frame_idx]])
        time_text.set_text(f"t = {t:5.2f} s  ({end_note})" if holding else f"t = {t:5.2f} s")
        # each robot's stats line appears once it has arrived
        eps = 1e-6
        stats_lines = []
        for _, label, traj, duration, length in robot_stats:
            if t < duration - eps:
                continue
            override = stats_overrides.get(id(traj))
            stats_lines.append(override if override is not None else f"{label}: t={duration:.2f}s, d={length:.2f} units")
        stats_text.set_text("\n".join(stats_lines))
        if event_text is not None:
            # event labels appear once their trigger time has passed
            event_lines = [msg for traj, msg in event_labels if t >= traj.times[-1] - eps]
            event_text.set_text("\n".join(event_lines))
        artists = [robot_trail, robot_dot, time_text, stats_text, *dynamic_patches]
        if event_text is not None:
            artists.append(event_text)
        for (extra_trail, extra_dot), (_, ex, ey) in zip(extra_robot_artists, extra_xy):
            extra_trail.set_data(ex[: frame_idx + 1], ey[: frame_idx + 1])
            extra_dot.set_data([ex[frame_idx]], [ey[frame_idx]])
            artists.extend([extra_trail, extra_dot])
        if show_obstacle:
            artists.extend([obs_trail, obstacle_patch])
        for _ex, _ey, _eh, e_patch, e_trail in extra_obs:
            artists.extend([e_trail, e_patch])
        return artists

    anim = FuncAnimation(fig, _update, frames=n_frames + n_hold, init_func=_init, blit=False)
    writer = FFMpegWriter(fps=fps, bitrate=2400)
    # fail early with a clear message if the ffmpeg binary is missing
    if shutil.which("ffmpeg") is None:
        plt.close(fig)
        raise RuntimeError(
            "ffmpeg not found on PATH -- matplotlib.animation.FFMpegWriter needs the "
            "system ffmpeg binary (not a pip package). Install it, e.g.:\n"
            "  conda install -c conda-forge ffmpeg -y   # if using conda (no sudo needed)\n"
            "  sudo apt install ffmpeg                  # if using apt\n"
            "See README.md."
        )
    anim.save(output_path, writer=writer)
    plt.close(fig)
    if companions:
        from .scene_viz import write_toy_companions

        for p in write_toy_companions(output_path, scenario, test_traj_fine, slabs, trajectory, extra_trajectories,
                                      trajectory_label, extra_obstacles, title=title):
            print(f"    wrote {p}")
