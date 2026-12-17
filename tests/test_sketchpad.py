"""Tests for the Maze Sketchpad: validator, JSON -> module generator (golden checks against the hand-written examples),
and the local server. No calibration, no planner."""
from __future__ import annotations

import copy
import http.client
import importlib.util
import json
import threading
from pathlib import Path

import numpy as np
import pytest

from examples.recursive import get_example
from examples.recursive.base import EXAMPLES
from examples.recursive.sketchpad import generate as gen
from examples.recursive.sketchpad.server import make_server
from examples.recursive.sketchpad.validate import EXAMPLES_DIR, free_path_length, validate

TEMPLATES = gen.SKETCHES_DIR / "templates"


def template(name: str) -> dict:
    return json.loads((TEMPLATES / f"{name}_sketch.json").read_text(encoding="utf-8"))


def build(sketch: dict, tmp_path: Path, name: str):
    """Generate `sketch` under a throw-away name into tmp_path, import the module and return the example."""
    sk = dict(sketch, name=name)
    _, py = gen.write_example(sk, tmp_path / "sk", tmp_path / "gen")
    spec = importlib.util.spec_from_file_location(f"_generated_{name}", py)
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
        return get_example(name)
    finally:
        EXAMPLES.pop(name, None)


def assert_same_example(a, b, atol=1e-3):
    ta, tb = a.task, b.task
    key = lambda w: (tuple(np.round(w[0], 3)), tuple(np.round(w[1], 3)))  # noqa: E731
    assert sorted(map(key, ta.walls)) == sorted(map(key, tb.walls))
    assert sorted(map(key, ta.door_boxes)) == sorted(map(key, tb.door_boxes))
    assert np.allclose(ta.robot_start, tb.robot_start) and np.allclose(ta.goal, tb.goal)
    assert ta.field_bounds == tb.field_bounds and ta.dt == tb.dt and ta.n_anchor == tb.n_anchor and ta.kind == tb.kind
    assert ta.planner_kwargs["speed_limit"] == tb.planner_kwargs["speed_limit"]
    assert ta.planner_kwargs["rounding_kwargs"] == tb.planner_kwargs["rounding_kwargs"]
    assert [(r.kind, r.door, r.name) for r in ta.agent_roles] == [(r.kind, r.door, r.name) for r in tb.agent_roles]
    assert np.allclose([r.rho for r in ta.agent_roles], [r.rho for r in tb.agent_roles])
    assert np.allclose([r.v_max for r in ta.agent_roles], [r.v_max for r in tb.agent_roles])
    assert a.n_replan == b.n_replan and a.classifier == b.classifier
    assert len(a.agents) == len(b.agents)
    for x, y in zip(a.agents, b.agents):
        assert np.allclose(x.start, y.start, atol=atol) and x.heading0 == pytest.approx(y.heading0, abs=1e-5)
        assert (x.speed, x.speed_max, x.speed_noise_std, x.heading_noise_std, x.t_branch) == pytest.approx(
            (y.speed, y.speed_max, y.speed_noise_std, y.heading_noise_std, y.t_branch))
        assert [m.name for m in x.modes] == [m.name for m in y.modes]
        assert [m.heading_offset for m in x.modes] == pytest.approx([m.heading_offset for m in y.modes], abs=2e-3)
        assert [m.speed_factor for m in x.modes] == pytest.approx([m.speed_factor for m in y.modes])


# ------------------------------------------------------------------ golden checks against the hand-written examples
@pytest.mark.parametrize("sketch_name, hand, overrides", [
    ("two_keys", "two_keys", {}),
])
def test_generated_example_matches_the_hand_written_one(tmp_path, sketch_name, hand, overrides):
    generated = build(template(sketch_name), tmp_path, f"tmp_{sketch_name}")
    assert_same_example(generated, get_example(hand, **overrides))


def test_generation_is_deterministic_and_checkable(tmp_path):
    sk = dict(template("corridor_patrol"), name="tmp_det")
    jp, pp = gen.write_example(sk, tmp_path / "sk", tmp_path / "gen")
    first = pp.read_text(encoding="utf-8")
    gen.write_example(sk, tmp_path / "sk", tmp_path / "gen")
    assert pp.read_text(encoding="utf-8") == first and gen.is_up_to_date(jp, tmp_path / "gen")
    assert gen.main(["--check", str(jp), "--generated-dir", str(tmp_path / "gen")]) == 0
    pp.write_text(first + "# edited\n", encoding="utf-8")
    assert not gen.is_up_to_date(jp, tmp_path / "gen")
    assert gen.main(["--check", str(jp), "--generated-dir", str(tmp_path / "gen")]) == 1
    assert "GENERATED" in first and "do not edit" in first


def test_fixed_agent_and_overrides(tmp_path):
    sk = template("corridor_patrol")
    sk["agents"][0]["behaviour"] = "fixed"
    ex = build(sk, tmp_path, "tmp_fixed")
    assert [m.name for m in ex.agent.modes] == ["go"] and ex.task.kind == "avoid"
    sk2 = template("two_keys")
    sk2["agents"][0]["branches"][1].update(heading_offset_deg=60.0, heading_offset_rad=1.0472)
    base_offset = build(sk2, tmp_path, "tmp_unscaled").agent.modes[1].heading_offset
    assert base_offset == pytest.approx(1.0472)  # nonzero, so angle_scale is really tested
    sk2["name"] = "tmp_over"
    gen.write_example(sk2, tmp_path / "sk2", tmp_path / "gen2")
    spec = importlib.util.spec_from_file_location("_gen_over", tmp_path / "gen2" / "tmp_over.py")
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
        ex = get_example("tmp_over", t_branch=1.5, angle_scale=0.5, n_anchor=12, speed_limit=5.0, classifier="none")
    finally:
        EXAMPLES.pop("tmp_over", None)
    assert ex.agent.t_branch == 1.5 and ex.task.n_anchor == 12 and ex.task.planner_kwargs["speed_limit"] == 5.0
    assert ex.agent.modes[1].heading_offset == pytest.approx(base_offset * 0.5) and ex.classifier.kind == "none"


def test_door_seam_extends_touching_walls_only():
    walls = [((12, 0), (13, 9)), ((12, 11), (13, 20)), ((0, 0), (1, 5))]
    out = gen.apply_door_seam(walls, [((12, 9), (13, 11))], 0.3)
    assert out[0] == ((12, 0), (13, pytest.approx(9.3))) and out[1] == ((12, pytest.approx(10.7)), (13, 20)) and out[2] == walls[2]
    assert gen.apply_door_seam(walls, [((12, 9), (13, 11))], 0.0) == walls


# ------------------------------------------------------------------ validator
def test_all_templates_are_valid_and_report_the_free_path():
    for name in ("corridor_patrol", "two_keys"):
        rep = validate(template(name))
        assert rep.ok, (name, rep.errors)
        assert rep.info["free_path_doors_open"]["length"] > 10
    two = validate(template("two_keys"))
    assert two.info["free_path_doors_locked"] is None  # the keys are needed


def test_validator_rejects_broken_sketches():
    def errors(mutate):
        sk = template("two_keys")
        mutate(sk)
        return " | ".join(validate(sk).errors)

    assert "not linked to a key" in errors(lambda s: s["doors"][0].update(opened_by=None))
    assert "not a key agent" in errors(lambda s: s["doors"][0].update(opened_by="nobody"))
    assert "opens 2 doors" in errors(lambda s: s["doors"][1].update(opened_by="key 1"))
    assert "used twice" in errors(lambda s: s["agents"][1].update(name="key 1"))
    assert "not supported" in errors(lambda s: s["agents"][0].update(start_varies_to=[5, 5]))
    assert "inside a wall" in errors(lambda s: s.update(robot_start=[12.5, 3]))
    assert "name must be" in errors(lambda s: s.update(name="Bad Name"))
    assert "hand-written" in errors(lambda s: s.update(name="base"))
    assert "n_replan" in errors(lambda s: s.update(n_replan=8))
    assert "before the horizon" in errors(lambda s: s["agents"][0].update(t_branch=9))
    assert "outside the field" in errors(lambda s: s["walls"][0]["hi"].__setitem__(0, 99))
    assert "cannot be reached" in errors(lambda s: s["walls"].append({"lo": [8, 0], "hi": [9, 20]}))
    assert "more than the horizon" in errors(lambda s: s.update(robot_speed_limit=0.2))
    assert "lo < hi" in errors(lambda s: s["walls"][0].update(lo=[13, 0], hi=[12, 9]))


def test_free_path_goes_around_a_wall_and_none_when_closed():
    wall = [((5.0, 0.0), (6.0, 9.0))]
    assert free_path_length((10, 10), [], [], (1, 5), (9, 5)) == pytest.approx(8.0, abs=0.1)
    assert 18.0 < free_path_length((10, 10), wall, [], (1, 1), (9, 1)) < 20.5  # around the top of the wall (y = 9) and back
    assert free_path_length((10, 10), wall + [((5.0, 9.0), (6.0, 10.0))], [], (1, 1), (9, 1)) is None
    door = [((5.0, 9.0), (6.0, 10.0))]
    assert free_path_length((10, 10), wall, door, (1, 1), (9, 1)) is None
    assert free_path_length((10, 10), wall, [], (1, 1), (9, 1)) is not None


# ------------------------------------------------------------------ the local server
@pytest.fixture
def server(tmp_path):
    srv = make_server(0, tmp_path / "sk", tmp_path / "gen")
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    yield srv
    srv.shutdown()
    srv.server_close()


def call(srv, method, path, body=None, token=True, host=None, origin=None):
    conn = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=10)
    headers = {"Host": host or f"127.0.0.1:{srv.port}"}
    if token:
        headers["X-Sketchpad-Token"] = srv.token
    if origin:
        headers["Origin"] = origin
    data = None
    if body is not None:
        data = json.dumps(body).encode()
        headers["Content-Type"] = "application/json"
    conn.request(method, path, body=data, headers=headers)
    resp = conn.getresponse()
    raw = resp.read()
    conn.close()
    return resp.status, raw


def test_server_serves_the_page_with_the_token_and_guards_the_api(server):
    status, raw = call(server, "GET", "/", token=False)
    page = raw.decode()
    assert status == 200 and server.token in page and 'content="__TOKEN__"' not in page and "Maze Sketchpad" in page
    assert call(server, "GET", "/api/ping")[0] == 200
    assert call(server, "GET", "/api/ping", token=False)[0] == 403
    assert call(server, "GET", "/api/ping", host="evil.example:80")[0] == 403
    assert call(server, "GET", "/api/ping", origin="http://evil.example")[0] == 403
    assert call(server, "POST", "/api/save", {"sketch": {}}, token=False)[0] == 403
    status, raw = call(server, "GET", "/api/list")
    assert status == 200 and any(t["name"] == "corridor_patrol_sketch" for t in json.loads(raw)["templates"])
    assert call(server, "GET", "/api/sketch?kind=templates&name=two_keys_sketch")[0] == 200
    assert call(server, "GET", "/api/sketch?kind=templates&name=..%2Fbase")[0] == 400


def test_server_saves_validates_and_refuses_bad_names(server, tmp_path):
    sk = dict(template("corridor_patrol"), name="tmp_server_example")
    status, raw = call(server, "POST", "/api/validate", {"sketch": sk})
    assert status == 200 and json.loads(raw)["ok"]
    status, raw = call(server, "POST", "/api/save", {"sketch": sk})
    out = json.loads(raw)
    assert status == 200 and out["run"] == "sbatch cluster/run_recursive.sh tmp_server_example"
    assert (tmp_path / "sk" / "tmp_server_example.json").is_file() and (tmp_path / "gen" / "tmp_server_example.py").is_file()
    assert call(server, "POST", "/api/save", {"sketch": sk})[0] == 409
    assert call(server, "POST", "/api/save", {"sketch": sk, "overwrite": True})[0] == 200
    for bad in ("../escape", "a/b", "Base", "base", ""):
        status, _ = call(server, "POST", "/api/save", {"sketch": dict(sk, name=bad)})
        assert status == 400, bad
    broken = copy.deepcopy(sk)
    broken["robot_start"] = [9.5, 5.0]  # inside the wall x in [9, 10], y in [0, 14]
    assert call(server, "POST", "/api/save", {"sketch": broken, "overwrite": True})[0] == 400
    assert sorted(p.name for p in (tmp_path / "gen").iterdir()) == ["tmp_server_example.py"]  # nothing else was written


def test_generated_package_is_importable_and_registers_every_module():
    import examples.recursive.generated as generated  # noqa: F401

    for name in ("key_carried_deferred", "two_keys", "key_and_rover_sketch"):
        assert name in EXAMPLES
    assert EXAMPLES_DIR.name == "recursive"


def test_deferred_start_and_closed_loop_only_flags(tmp_path):
    """The two scenario switches reach the generated example; the default output does not mention them."""
    sk = template("corridor_patrol")
    plain = build(sk, tmp_path, "tmp_flags_off")
    assert plain.allow_deferred_start is False and plain.closed_loop_only is False
    assert "ALLOW_DEFERRED_START" not in gen.render_module(dict(sk, name="tmp_flags_off"))
    on = build(dict(sk, allow_deferred_start=True, closed_loop_only=True), tmp_path, "tmp_flags_on")
    assert on.allow_deferred_start is True and on.closed_loop_only is True
    only_def = build(dict(sk, allow_deferred_start=True), tmp_path, "tmp_flags_def")
    assert only_def.allow_deferred_start is True and only_def.closed_loop_only is False
    assert on.smoke().closed_loop_only is True  # survives the smoke copy
    bad = validate(dict(sk, closed_loop_only="yes"), EXAMPLES_DIR)
    assert not bad.ok and any("closed_loop_only" in e for e in bad.errors)
