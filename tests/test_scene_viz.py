"""Smoke tests for the shared filmstrip / space-time cube / time slider on a synthetic scene (no planning)."""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from conformal_gcs.visualization.scene_viz import (
    Agent, FixedBox, Layer, Region, Step, VizScene, cross_section, render_cube, render_filmstrip, render_slider,
)


def _box(lo, hi, t0, t1, vx=0.0):
    return np.array([[1, 0, -vx, hi[0]], [-1, 0, vx, -lo[0]], [0, 1, 0, hi[1]], [0, -1, 0, -lo[1]],
                     [0, 0, -1, -t0], [0, 0, 1, t1]], dtype=float)


def _scene(n_layers=2) -> VizScene:
    T = 6.0
    tube = [_box([8 + 0.3 * k, 4], [10 + 0.3 * k, 8], k, k + 1, vx=0.3) for k in range(6)]
    key = [_box([3, 12], [5, 14], k, k + 1) for k in range(6)]
    times = np.linspace(0, T, 31)
    xy = np.stack([2 + 14 * times / T, np.full_like(times, 8.0)], axis=1)
    layers = []
    for n in range(n_layers):
        steps = [Step(t=float(s), label=f"step {s}", tick=f"s={s}", plan_t=times, plan_xy=xy,
                      regions=[Region("obstacle", tube[s:]), Region("key_tube", key[s:])]) for s in range(3)]
        layers.append(Layer(name=f"layer {n}", steps=steps, robot_t=times if n else None,
                            robot_xy=xy if n else None, arrival=5.0 if n else None, door_open_at={1: 2.0},
                            note="" if n else "no feasible trajectory"))
    agent_t = np.linspace(0, T, 61)
    return VizScene(
        title="synthetic", bounds=(0, 20, 0, 20), T=T, start=np.array([2.0, 8.0]), goal=np.array([18.0, 8.0]),
        layers=layers,
        fixed=[FixedBox("wall", np.array([7.5, 0.0]), np.array([8.5, 4.0])),
               FixedBox("door", np.array([7.5, 4.0]), np.array([8.5, 6.0]), "D1")],
        agents=[Agent("obstacle", agent_t, np.stack([12 + 0.3 * agent_t, 6 + 0 * agent_t], axis=1), "disk", 0.4),
                Agent("key", agent_t, np.stack([4 + 0 * agent_t, 13 + 0 * agent_t], axis=1), "key", 0.6, label="K1")])


def test_cross_section_respects_time_window():
    poly = _box([0, 0], [2, 2], 1.0, 2.0)
    assert cross_section(poly, 1.5) is not None
    assert cross_section(poly, 3.0) is None


def test_filmstrip_cube_slider_are_written(tmp_path: Path):
    scene = _scene()
    assert (tmp_path / "f.png").exists() is False
    out = render_filmstrip(scene, tmp_path / "f")
    out += render_cube(scene, tmp_path / "c")
    out.append(render_slider(scene, tmp_path / "s.html", dt=0.1))
    names = sorted(p.name for p in out)
    assert names == ["c.html", "c.pdf", "c.png", "f.pdf", "f.png", "s.html"]
    assert all(p.stat().st_size > 2000 for p in out)


def test_slider_data_is_dense_and_consistent(tmp_path: Path):
    scene = _scene()
    p = render_slider(scene, tmp_path / "s.html", dt=0.1)
    data = json.loads(re.search(r"const D=(\{.*?\});\nconst hex2rgb", p.read_text(encoding="utf-8"), re.S).group(1))
    assert data["nf"] == 61 and len(data["layers"]) == 2
    for layer in data["layers"]:
        assert len(layer["fs"]) == 61 and layer["fs"][0] == 0 and layer["fs"][-1] == 2  # last step takes over
        # every frame's lead-0 slice exists in the pool of the step that frame uses
        assert all(str(f) in layer["pool"][layer["fs"][f]] for f in range(61))
    assert data["layers"][0]["robot"] is None and len(data["layers"][1]["robot"]) == 2 * 61
    assert len(data["agents"][0]["xy"]) == 2 * 61
    assert data["layers"][1]["open_at"] == {"1": 2.0}


def test_cube_without_robot_still_renders(tmp_path: Path):
    scene = _scene(n_layers=1)  # the only layer has no trajectory
    out = render_cube(scene, tmp_path / "c", html=False)
    assert [p.suffix for p in out] == [".png", ".pdf"]


def test_grey_tube_exemption_renders_flat_grey(tmp_path: Path):
    """Palette exemption (rule 6): an obstacle tube region of kind "tube_grey" renders in cube and filmstrip."""
    scene = _scene(n_layers=1)
    for step in scene.layers[0].steps:
        for reg in step.regions:
            if reg.kind == "obstacle":
                reg.kind = "tube_grey"
    out = render_cube(scene, tmp_path / "c") + render_filmstrip(scene, tmp_path / "f")
    assert all(p.stat().st_size > 2000 for p in out)
    assert "obstacle prediction tube" in (tmp_path / "c.html").read_text(encoding="utf-8")


def test_trajectory_arrival_time_is_when_the_robot_reaches_the_goal_for_good():
    from types import SimpleNamespace

    from conformal_gcs.visualization.spacetime_plot_3d import trajectory_arrival_time

    t = np.linspace(0.0, 10.0, 101)
    goal = np.array([10.0, 0.0])

    def traj(x):
        return SimpleNamespace(times=t, positions=np.stack([x, np.zeros_like(x)], axis=1))

    assert abs(trajectory_arrival_time(traj(np.clip(2.5 * t, 0, 10)), goal) - 4.0) < 0.02  # waits there until T = 10
    assert trajectory_arrival_time(traj(np.clip(t, 0, 5)), goal) == 10.0  # never arrives: the final time
    assert trajectory_arrival_time(traj((np.where(t < 5, 2 * t, 20 - 2 * t)).clip(0, 10)), goal) == 10.0  # leaves again
