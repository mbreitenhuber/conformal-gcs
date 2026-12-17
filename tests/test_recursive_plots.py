"""Smoke tests for the recursive figures/videos on synthetic results (no planning, no calibration)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from conformal_gcs.recursive.loop import RunResult, StepLog, StepSnapshot, TaskSpec
from examples.recursive.plots import make_video, plot_scene_grid, plot_summary

NAMES = ["left", "straight", "right"]


def _box(lo, hi, t0, t1):
    return np.array([
        [1, 0, 0, hi[0]], [-1, 0, 0, -lo[0]], [0, 1, 0, hi[1]], [0, -1, 0, -lo[1]], [0, 0, -1, -t0], [0, 0, 1, t1],
    ], dtype=float)


def _task(kind="avoid"):
    door = (np.array([14.5, 14.5]), np.array([16.0, 16.0])) if kind == "key_door" else None
    return TaskSpec(name="fake", kind=kind, field_bounds=(0, 20, 0, 20), robot_start=np.array([2.0, 8.0]),
                    goal=np.array([18.0, 8.0]), dt=1.0, n_anchor=6, v_max=1.8, rho=0.8, planner_kwargs={}, door=door)


def _result(task, mode, shrink):
    tau = task.tau
    snaps, steps = [], []
    n_steps = 1 if mode == "open" else 3
    for s in range(n_steps):
        w = 3.0 if mode == "open" else 3.0 / (1 + s)
        obstacle = {k: [_box([8 + k, 5 - w + 2], [10 + k, 9 + w], tau[k], tau[k + 1])] for k in range(s, task.n_anchor)}
        key = [(s, s + 1, _box([8, 8], [10, 10], tau[s + 1], tau[s + 2]))] if task.kind == "key_door" else []
        snaps.append(StepSnapshot(
            s=s, t=float(tau[s]), status="replanned", unlocked=s >= 2, classified_mode=-1 if s == 0 else 1,
            robot_pos=np.array([2.0 + 2 * s, 8.0]), obstacle=obstacle, key_pieces=key,
            plan_times=np.array([tau[s], task.T]), plan_positions=np.array([[2.0 + 2 * s, 8.0], [18.0, 8.0]]),
        ))
        steps.append(dict(obstacle_occupancy=0.3 * w / 3.0 * shrink, key_occupancy=0.1 * (s + 1)))
    times = np.linspace(0, task.T, 25)
    pos = np.stack([2 + 16 * times / task.T, np.full_like(times, 8.0)], axis=1)
    res = RunResult(
        task=task.name, mode=mode, returned=True, first_feasible_step=0, reached_goal=True, arrival_time=5.0,
        path_length=16.0, collision=False, min_clearance=1.0, door_violation=False, key_time_true=2.0, violation=False,
        steps=[StepLog(s=i, t=float(tau[i]), status="replanned", solve_seconds=1.0, n_obstacle_polys=1,
                       obstacle_occupancy=d["obstacle_occupancy"], n_key_pieces=0, classified_mode=-1, unlocked=False,
                       key_occupancy=d["key_occupancy"]) for i, d in enumerate(steps)],
        times=times, positions=pos, snapshots=snaps,
    )
    return res


def _agent(task):
    t = np.linspace(0, task.T, 61)
    return np.stack([10 + 0.5 * t, 2 + 1.5 * t], axis=1)


def _rows(task, n=6):
    def metrics(res, mode):
        return dict(returned=True, reached_goal=True, arrival_time=5.0 - (0.5 if mode == "closed" else 0.0),
                    violation=False, path_length=16.0,
                    steps=[dict(obstacle_occupancy=l.obstacle_occupancy, key_occupancy=l.key_occupancy)
                           for l in res.steps])
    o, c = _result(task, "open", 1.0), _result(task, "closed", 1.0)
    return [dict(scene=i, agent_mode=i % 3, open=metrics(o, "open"), closed=metrics(c, "closed")) for i in range(n)]


def test_grid_and_summary_render_for_both_kinds(tmp_path: Path):
    for kind in ("avoid", "key_door"):
        task = _task(kind)
        o, c = _result(task, "open", 1.0), _result(task, "closed", 1.0)
        plot_scene_grid(task, _agent(task), o, c, tmp_path / f"{kind}_grid.png", NAMES, "header")
        plot_summary(_rows(task), task, 0.1, NAMES, tmp_path / f"{kind}_summary.png")
        assert (tmp_path / f"{kind}_grid.png").stat().st_size > 5000
        assert (tmp_path / f"{kind}_summary.png").stat().st_size > 5000


def test_video_is_written(tmp_path: Path):
    task = _task("key_door")
    o, c = _result(task, "open", 1.0), _result(task, "closed", 1.0)
    out = make_video(task, _agent(task), o, c, tmp_path / "v", NAMES, "header", fps=4)
    assert out.exists() and out.stat().st_size > 1000


def test_closed_loop_only_figures_and_metrics(tmp_path: Path):
    """No open-loop run: one-row grid, single-panel video, a summary without the paired panel, skipped metrics."""
    from examples.recursive.run_recursive import _metrics, _outcome

    task = _task("avoid")
    c = _result(task, "closed", 1.0)
    plot_scene_grid(task, _agent(task), None, c, tmp_path / "grid.png", NAMES, "header")
    assert (tmp_path / "grid.png").stat().st_size > 5000
    out = make_video(task, _agent(task), None, c, tmp_path / "v", NAMES, "header", fps=4)
    assert out.exists() and out.stat().st_size > 1000
    skipped = _metrics(None)
    assert skipped["skipped"] and _outcome(skipped) == "not run"
    rows = [dict(r, open=skipped) for r in _rows(task)]
    plot_summary(rows, task, 0.1, NAMES, tmp_path / "summary.png")
    assert (tmp_path / "summary.png").stat().st_size > 5000


def test_build_calibrations_skips_the_open_loop(monkeypatch):
    """closed_loop_only: exactly one calibration (the closed loop, R = n_replan) and no open-loop object."""
    from dataclasses import replace

    from examples.recursive import get_example
    from examples.recursive import run_recursive as rr

    calls = []
    monkeypatch.setattr(rr, "_calibrate", lambda ex, n_facets, n_replan, verbose: calls.append(n_replan) or "closed")
    ex = get_example("key_carried_deferred")
    open_, closed = rr.build_calibrations(replace(ex, closed_loop_only=True), 4)
    assert open_ is None and closed == "closed" and calls == [ex.n_replan]
    calls.clear()
    open_, closed = rr.build_calibrations(ex, 4)
    assert open_ == "closed" and calls == [ex.n_replan, 1]
