"""Filmstrip, space-time cube and time slider for the recursive (closed-loop) examples.

Builds a `conformal_gcs.visualization.scene_viz.VizScene` from one scene pickle of `run_recursive` (open loop and closed
loop on the same scene, every replanning step's certificate included) and renders it. `run_recursive` calls
`make_scene_viz` for the scenes it selects; to (re)make the figures for results that already exist, with no planning:

    python -m examples.recursive.make_viz --all                        # every finished example in outputs/recursive
    python -m examples.recursive.make_viz --example obstacle           # selected scenes of one example
    python -m examples.recursive.make_viz --example obstacle --scene 3 --only slider,cube
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from conformal_gcs.recursive.loop import RunResult
from conformal_gcs.visualization.scene_viz import (
    SLIDER_DT, Agent, FixedBox, Layer, Region, Step, VizScene, render_cube, render_filmstrip, render_slider,
)

ALL_KINDS = ("filmstrip", "cube", "slider")


def _classifier_text(ex, snap) -> str:
    roles = ex.task.agent_roles
    classes = getattr(snap, "classified_modes", None) or [snap.classified_mode]
    names_by_agent = [[m.name for m in a.modes] for a in ex.agents]
    parts = []
    for a, c in enumerate(classes):
        names = names_by_agent[min(a, len(names_by_agent) - 1)]
        parts.append("not revealed" if c < 0 else names[c])
    if len(parts) == 1:
        return f"classifier: {parts[0]}"
    return "classifiers: " + ", ".join(f"{(roles[a].name or roles[a].kind + str(a))}: {p}" for a, p in enumerate(parts))


def _layer(ex, name: str, res: RunResult, door_index: Dict[int, int]) -> Layer:
    task = ex.task
    roles = task.agent_roles
    steps: List[Step] = []
    for sn in res.snapshots:
        regions = []
        obstacle_polys = [p for k in sorted(sn.obstacle) for p in sn.obstacle[k]]
        if obstacle_polys:
            regions.append(Region("obstacle", obstacle_polys))
        key_polys = [p for _s, _k, p in sn.key_pieces]
        if key_polys:
            regions.append(Region("key_tube", key_polys))
        steps.append(Step(
            t=float(sn.t), label=f"step {sn.s}, {_classifier_text(ex, sn)}", regions=regions,
            plan_t=None if sn.plan_times is None else np.asarray(sn.plan_times),
            plan_xy=None if sn.plan_positions is None else np.asarray(sn.plan_positions), tick=f"s={sn.s}"))
    key_times = list(getattr(res, "key_times_true", None) or [res.key_time_true])
    open_at: Dict[int, float] = {}
    for d in range(len(task.door_boxes)):
        keys_of_door = [a for a, r in enumerate(roles) if r.kind == "key" and r.door == d]
        t_open = min([key_times[a] for a in keys_of_door if a < len(key_times)], default=float("inf"))
        if np.isfinite(t_open):
            open_at[door_index[d]] = float(t_open)
    has_path = res.returned and len(res.times) > 1
    arrived = has_path and res.reached_goal and np.isfinite(res.arrival_time)
    if not res.returned:
        note = "no feasible trajectory: the robot never leaves its start"
    elif not arrived:
        note = "trajectory returned, goal not reached"
    else:
        note = f"arrival {res.arrival_time:.2f} s, path length {res.path_length:.1f}"
    if res.violation:
        note += " (VIOLATION)"
    return Layer(
        name=name, steps=steps, robot_t=np.asarray(res.times) if has_path else None,
        robot_xy=np.asarray(res.positions) if has_path else None, arrival=float(res.arrival_time) if arrived else None,
        door_open_at=open_at, note=note)


def scene_from_recursive(ex, data: dict, title: str = "") -> VizScene:
    """`data`: the content of `scenes/scene_XX.pkl` (`fine`, `open`, `closed`)."""
    task = ex.task
    roles = task.agent_roles
    fine = data["fine"]
    fines = [fine] if np.ndim(fine) == 2 else list(fine)
    n_key = sum(r.kind == "key" for r in roles)
    n_obs = sum(r.kind == "obstacle" for r in roles)
    key_ordinal = {a: n for n, a in enumerate(a for a, r in enumerate(roles) if r.kind == "key")}
    fixed = [FixedBox("wall", np.asarray(lo, float), np.asarray(hi, float)) for lo, hi in task.walls]
    door_index: Dict[int, int] = {}
    for d, (lo, hi) in enumerate(task.door_boxes):
        keys_of_door = [a for a, r in enumerate(roles) if r.kind == "key" and r.door == d]
        label = f"D{key_ordinal[keys_of_door[0]] + 1}" if keys_of_door else ""
        door_index[d] = len(fixed)
        fixed.append(FixedBox("door", np.asarray(lo, float), np.asarray(hi, float), label))
    agents, k_i, o_i = [], 0, 0
    for r, af in zip(roles, fines):
        t = np.linspace(0.0, task.T, len(af))
        if r.kind == "key":
            k_i += 1
            agents.append(Agent("key", t, np.asarray(af), shape="key", size=r.rho, label=f"K{k_i}" if n_key > 1 else ""))
        else:
            o_i += 1
            agents.append(Agent("obstacle", t, np.asarray(af), shape="disk", size=r.rho,
                                label=f"O{o_i}" if n_obs > 1 else ""))
    layers = []
    if data.get("open") is not None and not getattr(data["open"], "skipped", False):
        layers.append(_layer(ex, "open loop", data["open"], door_index))
    layers.append(_layer(ex, "closed loop", data["closed"], door_index))
    return VizScene(title=title, bounds=tuple(task.field_bounds), T=float(task.T), start=np.asarray(task.robot_start, float),
                    goal=np.asarray(task.goal, float), layers=layers, fixed=fixed, agents=agents,
                    taus=np.asarray(task.tau, float))


def make_scene_viz(ex, data: dict, out_dir: Path, stem: str, title: str = "", only: Sequence[str] = ALL_KINDS,
                   dt: float = SLIDER_DT, force: bool = True) -> List[Path]:
    """Writes `<stem>_filmstrip.png/.pdf`, `<stem>_cube.png/.pdf/.html` and `<stem>_slider.html` into `out_dir`
    (only the kinds in `only`; with force=False an existing slider/cube/filmstrip is kept)."""
    scene = scene_from_recursive(ex, data, title)
    out: List[Path] = []
    if "filmstrip" in only and (force or not (out_dir / f"{stem}_filmstrip.png").exists()):
        out += render_filmstrip(scene, out_dir / f"{stem}_filmstrip")
    if "cube" in only and (force or not (out_dir / f"{stem}_cube.png").exists()):
        out += render_cube(scene, out_dir / f"{stem}_cube", layer=-1)
    if "slider" in only and (force or not (out_dir / f"{stem}_slider.html").exists()):
        out.append(render_slider(scene, out_dir / f"{stem}_slider.html", dt=dt))
    return out
