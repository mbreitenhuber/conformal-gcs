"""Waypoint branches: agents that follow a path instead of a straight line (dynamics, generator, validator)."""
import hashlib
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from conformal_gcs.recursive.dynamics import AgentSpec, BranchMode, simulate_scenes  # noqa: E402

# sha256 prefixes of the straight-line simulator output, recorded BEFORE waypoints existed: they must not change
_BASELINE = {
    "fork": "dfa04b83ea75891a",
    "stop": "30ec744cba993023",
    "rate": "a3de5e0302fcec40",
}


def _baseline_specs():
    return {
        "fork": AgentSpec(start=np.array([5.0, 10.0]), heading0=0.0, speed=1.0, speed_noise_std=0.08, speed_max=1.4,
                          heading_noise_std=0.05, t_branch=2.0,
                          modes=[BranchMode("up", 0.9), BranchMode("straight", 0.0), BranchMode("down", -0.9)]),
        "stop": AgentSpec(start=np.array([4.0, 7.0]), heading0=0.85, speed=1.5, speed_noise_std=0.1, speed_max=1.8,
                          heading_noise_std=0.05, t_branch=0.5,
                          modes=[BranchMode("enter", 0.0), BranchMode("turn", 0.9),
                                 BranchMode("stop", 0.0, speed_factor=0.0)]),
        "rate": AgentSpec(start=np.array([1.0, 1.0]), heading0=1.0, speed=1.2, speed_noise_std=0.1, speed_max=1.5,
                          heading_noise_std=0.07, t_branch=1.0,
                          modes=[BranchMode("a", 0.3, turn_rate=0.2), BranchMode("b", -0.3, turn_rate=-0.1)]),
    }


@pytest.mark.parametrize("key", list(_BASELINE))
def test_straight_line_agents_are_unchanged(key):
    sc = simulate_scenes(_baseline_specs()[key], 64, 123, 10, 1.0, 10)
    assert hashlib.sha256(sc.fine.tobytes() + sc.mode.tobytes()).hexdigest()[:16] == _BASELINE[key]


def _dist_to_polyline(pts, poly):
    best = np.full(len(pts), np.inf)
    for a, b in zip(poly[:-1], poly[1:]):
        ab = b - a
        t = np.clip(((pts - a) @ ab) / (ab @ ab), 0.0, 1.0)
        best = np.minimum(best, np.hypot(*(pts - (a + t[:, None] * ab)).T))
    return best


def _corridor_spec(**kw):
    base = dict(start=np.array([2.0, 2.0]), heading0=0.0, speed=1.5, speed_noise_std=0.1, speed_max=1.8,
                heading_noise_std=0.05, t_branch=0.0, modes=[BranchMode("go", 0.0, waypoints=((10.0, 2.0), (10.0, 10.0)))])
    base.update(kw)
    return AgentSpec(**base)


def test_agent_follows_an_l_shaped_corridor_around_the_corner():
    sc = simulate_scenes(_corridor_spec(), 200, 3, 9, 1.0, 10)
    poly = np.array([[2.0, 2.0], [10.0, 2.0], [10.0, 10.0]])
    d = _dist_to_polyline(sc.fine.reshape(-1, 2), poly)
    # a straight-line agent with heading noise drifts far off this path; a follower stays near it
    assert np.quantile(d, 0.99) < 0.6
    # it really got round the corner: after ~9 s at 1.5 m/s (13.5 m of the 16 m path) it is on the vertical leg
    last = sc.fine[:, -1]
    assert np.all(last[:, 0] > 9.0) and np.all(last[:, 1] > 4.0)


def test_straight_line_with_the_same_noise_would_not_follow_the_corridor():
    spec = _corridor_spec(modes=[BranchMode("go", 0.0)])
    sc = simulate_scenes(spec, 100, 3, 9, 1.0, 10)
    assert sc.fine[:, -1, 1].max() < 6.0  # never turns north


def test_agent_keeps_going_after_the_last_waypoint_and_never_exceeds_speed_max():
    spec = _corridor_spec(modes=[BranchMode("go", 0.0, waypoints=((6.0, 2.0),))])
    sc = simulate_scenes(spec, 50, 4, 8, 1.0, 10)
    assert np.all(sc.fine[:, -1, 0] > 10.0)  # carried on east past (6, 2)
    step = np.hypot(*np.diff(sc.fine, axis=1).transpose(2, 0, 1))
    assert step.max() <= spec.speed_max * 0.1 + 1e-9


def test_branches_follow_their_own_waypoints_after_a_common_approach():
    spec = AgentSpec(
        start=np.array([2.0, 10.0]), heading0=0.0, speed=1.5, speed_noise_std=0.1, speed_max=1.8, heading_noise_std=0.05,
        t_branch=4.0, approach=((8.0, 10.0),),
        modes=[BranchMode("north", 0.0, waypoints=((8.0, 14.0), (14.0, 14.0))),
               BranchMode("south", 0.0, waypoints=((8.0, 6.0), (14.0, 6.0))),
               BranchMode("stop", 0.0, speed_factor=0.0)],
    )
    sc = simulate_scenes(spec, 300, 5, 9, 1.0, 10)
    end = sc.fine[:, -1]
    north, south, stop = (sc.mode == 0), (sc.mode == 1), (sc.mode == 2)
    assert north.any() and south.any() and stop.any()
    assert np.all(end[north, 1] > 12.5) and np.all(end[south, 1] < 7.5)
    assert np.all(np.hypot(*(end[stop] - sc.fine[stop][:, 40]).T) < 1e-9)  # stopped at the branching time
    # before the branch every scene is on the common approach
    before = sc.fine[:, :40]
    assert np.quantile(np.abs(before[..., 1] - 10.0), 0.99) < 0.4


def _sketch(**agent_kw):
    agent = dict(
        name="guard", kind="obstacle", start=[14.0, 18.0], start_varies_to=None, heading_deg=-90.0, speed=1.5, radius=0.8,
        speed_noise_std=0.1, heading_noise_std=0.05, behaviour="uncertain", t_branch=1.667,  # 2.5 m of approach at 1.5 m/s
        approach=[[14.0, 15.5]],
        branches=[dict(name="west", speed_factor=1.0, waypoints=[[9.5, 15.5], [5.0, 15.5]]),
                  dict(name="east", speed_factor=1.0, waypoints=[[18.0, 15.5]]),
                  dict(name="stop", speed_factor=0.0, heading_offset_deg=0.0)],
    )
    agent.update(agent_kw)
    return dict(
        name="tmp_wp", scenario="waypoint test", field=[20, 20], dt=1.0, n_anchor=12, n_replan=4, robot_speed_limit=5.0,
        robot_start=[2.0, 2.0], goal=[18.0, 2.0], walls=[dict(lo=[9.0, 0.0], hi=[10.0, 14.0])], doors=[], agents=[agent],
    )


def _build(sketch, tmp_path):
    import importlib.util

    from examples.recursive import get_example
    from examples.recursive.base import EXAMPLES
    from examples.recursive.sketchpad import generate as gen

    _, py = gen.write_example(sketch, tmp_path / "sk", tmp_path / "gen")
    spec = importlib.util.spec_from_file_location(f"_gen_{sketch['name']}", py)
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
        return get_example(sketch["name"]), py.read_text(encoding="utf-8")
    finally:
        EXAMPLES.pop(sketch["name"], None)


def test_sketch_with_waypoints_becomes_an_example_that_follows_them(tmp_path):
    ex, text = _build(_sketch(), tmp_path)
    ag = ex.agent
    assert ag.approach == ((14.0, 15.5),) and ag.has_paths()
    assert [m.name for m in ag.modes] == ["west", "east", "stop"]
    assert ag.modes[0].waypoints == ((9.5, 15.5), (5.0, 15.5)) and ag.modes[2].waypoints == ()
    assert "approach=" in text and "waypoint(s)" in text
    sc = simulate_scenes(ag, 120, 1, ex.task.n_anchor, ex.task.dt, 10)
    end = sc.fine[:, -1]
    assert np.all(end[sc.mode == 0, 0] < 7.0) and np.all(end[sc.mode == 1, 0] > 16.0)
    # the western branch really goes round the wall: it stays on the corridor line y = 15.5 while on its path (t = 2..7 s;
    # after the last waypoint it drifts like any free agent)
    west = sc.fine[sc.mode == 0][:, 20:70]
    assert np.quantile(np.abs(west[..., 1] - 15.5), 0.99) < 0.3


def test_fixed_agent_follows_its_path_for_the_whole_horizon_and_ignores_the_t_branch_override(tmp_path):
    sk = _sketch(behaviour="fixed", branches=[], approach=[[14.0, 15.5], [9.5, 15.5], [5.0, 15.5]])
    ex, _ = _build(sk, tmp_path)
    assert ex.agent.t_branch >= 1e5 and [m.name for m in ex.agent.modes] == ["go"]
    sc = simulate_scenes(ex.agent, 50, 2, ex.task.n_anchor, ex.task.dt, 10)
    assert np.all(sc.fine[:, -1, 0] < 5.0)  # arrived at the far end of the corridor and kept going west


def test_validator_checks_waypoints_and_warns_about_walls():
    from examples.recursive.sketchpad.validate import validate

    assert validate(_sketch()).ok and not validate(_sketch()).warnings
    bad = validate(_sketch(approach=[[14.0, 25.0]]))
    assert any("outside the field" in e for e in bad.errors)
    bad = validate(_sketch(branches=[dict(name="a", speed_factor=1.0, waypoints="x"), dict(name="b", speed_factor=1.0)]))
    assert any("list of [x, y]" in e for e in bad.errors) and any("needs waypoints or heading_offset" in e for e in bad.errors)
    crossing = _sketch(branches=[dict(name="west", speed_factor=1.0, waypoints=[[5.0, 8.0]]),
                                 dict(name="east", speed_factor=1.0, waypoints=[[18.0, 15.5]])])
    rep = validate(crossing)
    assert rep.ok and any("branch 'west' passes through a wall" in w for w in rep.warnings)
    assert not any("east" in w for w in rep.warnings)


def test_corridor_patrol_template_is_valid_and_its_guard_takes_the_gap(tmp_path):
    import json

    from examples.recursive.sketchpad import generate as gen
    from examples.recursive.sketchpad.validate import validate

    template = json.loads((gen.SKETCHES_DIR / "templates" / "corridor_patrol_sketch.json").read_text(encoding="utf-8"))
    rep = validate(template)
    assert rep.ok and not rep.warnings, (rep.errors, rep.warnings)
    ex, _ = _build(dict(template, name="tmp_patrol"), tmp_path)
    sc = simulate_scenes(ex.agent, 90, 7, ex.task.n_anchor, ex.task.dt, 10)
    assert set(sc.mode) == {0, 1, 2}
    # the western guard goes THROUGH the gap above the wall (x 9..10, y <= 14) and never cuts through the wall itself
    west = sc.fine[sc.mode == 0].reshape(-1, 2)
    assert not np.any((west[:, 0] > 9.0) & (west[:, 0] < 10.0) & (west[:, 1] < 14.0))
    assert np.any((west[:, 0] > 9.0) & (west[:, 0] < 10.0) & (west[:, 1] > 15.0))


def test_sketches_without_waypoints_render_exactly_as_before():
    from examples.recursive.sketchpad import generate as gen

    sk = _sketch(scenario="plain forks")
    sk["scenario"] = "plain forks"
    sk["agents"][0]["branches"] = [dict(name=n, heading_offset_deg=d, speed_factor=1.0)
                                   for n, d in (("l", 30), ("r", -30))]
    sk["agents"][0].pop("approach")
    text = gen.render_module(sk)
    rows = text.split("AGENTS = [")[1].split("\n\n\n")[0]
    assert "approach=" not in rows, rows
    assert "waypoint(s)" not in text.split('"""')[1] and "follows a path" not in text
    assert "('l', 0.523598776, 1.0)" in rows


def test_waypoint_simulation_is_deterministic_in_seed():
    a = simulate_scenes(_corridor_spec(), 30, 9, 6, 1.0, 10).fine
    b = simulate_scenes(_corridor_spec(), 30, 9, 6, 1.0, 10).fine
    c = simulate_scenes(_corridor_spec(), 30, 10, 6, 1.0, 10).fine
    assert np.array_equal(a, b) and not np.array_equal(a, c)
