"""Terminal condition of the planner: final time fixed to T, free arrival time t_a, a target chain of goal cells."""
import numpy as np
import pytest

from conformal_gcs.conformal.spacetime_obstacle import SpacetimeSlab
from conformal_gcs.planning import gcs_backend as gb


def _slab(lo, hi, t0, t1, name="obs"):
    c = np.array([
        [1.0, 0.0, 0.0, hi[0]], [-1.0, 0.0, 0.0, -lo[0]], [0.0, 1.0, 0.0, hi[1]], [0.0, -1.0, 0.0, -lo[1]],
        [0.0, 0.0, -1.0, -t0], [0.0, 0.0, 1.0, t1],
    ])
    centre = 0.5 * (np.asarray(lo, float) + np.asarray(hi, float))
    return SpacetimeSlab(name, 0, t0, t1, c, centre, centre)


# ---------------------------------------------------------------------------------------------------- pure helpers
def test_time_range_at_xy_of_a_box_and_of_a_tilted_slab():
    box = _slab((4, 3), (6, 7), 1.0, 3.0)
    assert gb._time_range_at_xy(box.constraints[:, :3], box.constraints[:, 3], np.array([5.0, 5.0]), 0.0, 6.0) == (1.0, 3.0)
    assert gb._time_range_at_xy(box.constraints[:, :3], box.constraints[:, 3], np.array([9.0, 5.0]), 0.0, 6.0) is None
    # x - t <= 2 and t <= 5  at x = 4 means t >= 2 (a tilted face)
    A = np.array([[1.0, 0.0, -1.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
    b = np.array([2.0, 5.0, 8.0])
    assert gb._time_range_at_xy(A, b, np.array([4.0, 1.0]), 0.0, 6.0) == pytest.approx((2.0, 5.0))
    assert gb._time_range_at_xy(A, b, np.array([4.0, 9.0]), 0.0, 6.0) is None  # y <= 8 violated


def test_target_must_not_overlap_a_door():
    door = _slab((8, 4), (10, 6), 0.0, 6.0, "door")
    with pytest.raises(ValueError, match="locked door"):
        gb._assert_target_clear_of_doors(np.array([9.0, 5.0]), [door], 6.0)
    gb._assert_target_clear_of_doors(np.array([2.0, 5.0]), [door], 6.0)  # elsewhere: fine


# ---------------------------------------------------------------------------------------------------- the planner
@pytest.fixture(scope="module")
def planner_env():
    pytest.importorskip("pydrake")
    pytest.importorskip("gcs")
    return gb.AugmentedGCSPlanner(cell_method="reverse_search", solver=None, speed_limit=5.0, continuity=1,
                                  max_rounded_paths=10, preprocessing=True, terminal="fixed_time")


FIELD = (0.0, 10.0, 0.0, 10.0)


def _run(planner, slabs, T=6.0, start=(1.0, 5.0), goal=(9.0, 5.0)):
    return planner.plan(np.array(start), np.array(goal), FIELD, slabs, T)


def _inside(p, t, slab):
    A, b = slab.constraints[:, :3], slab.constraints[:, 3]
    return bool(np.all(A @ np.array([p[0], p[1], t]) <= b - 1e-3))


def test_plan_ends_on_the_goal_at_the_fixed_final_time_and_waits_there(planner_env, capfd):
    plan = _run(planner_env, [_slab((4, 3), (6, 7), 0.0, 3.0)])
    out = capfd.readouterr().out
    assert "target chain" in out and "solving once" in out
    assert plan.times[0] == pytest.approx(0.0, abs=1e-6) and plan.times[-1] == pytest.approx(6.0, abs=1e-4)
    assert np.allclose(plan.positions[0], (1.0, 5.0), atol=1e-3) and np.allclose(plan.positions[-1], (9.0, 5.0), atol=1e-3)
    assert np.all(np.diff(plan.times) >= -1e-9)
    reach = np.flatnonzero(np.linalg.norm(plan.positions - (9.0, 5.0), axis=1) < 1e-2)
    assert reach.size and plan.times[reach[0]] < 5.9  # arrived well before T ...
    assert np.all(np.linalg.norm(plan.positions[reach[0]:] - (9.0, 5.0), axis=1) < 1e-2)  # ... and then stays
    assert not any(_inside(p, t, _slab((4, 3), (6, 7), 0.0, 3.0)) for p, t in zip(plan.positions, plan.times))


def test_arrival_time_is_optimised_not_left_arbitrary(planner_env):
    plan = _run(planner_env, [])  # nothing in the way: 8 m at speed limit 5 -> about 1.6 s
    reach = np.flatnonzero(np.linalg.norm(plan.positions - (9.0, 5.0), axis=1) < 1e-2)
    assert plan.times[reach[0]] < 2.2


def test_an_obstacle_over_the_goal_splits_the_chain_and_the_robot_still_ends_there(planner_env, capfd):
    over_goal = _slab((8, 4), (10, 6), 2.0, 4.0)
    plan = _run(planner_env, [over_goal])
    out = capfd.readouterr().out
    assert "target chain: 2 target cell(s)" in out or "target chain: 3 target cell(s)" in out
    assert np.allclose(plan.positions[-1], (9.0, 5.0), atol=1e-3) and plan.times[-1] == pytest.approx(6.0, abs=1e-4)
    assert not any(_inside(p, t, over_goal) for p, t in zip(plan.positions, plan.times))


def test_goal_occupied_at_the_end_of_the_horizon_is_reported(planner_env):
    with pytest.raises(RuntimeError, match="end of the horizon"):
        _run(planner_env, [_slab((8, 4), (10, 6), 5.0, 6.0)])


# ---------------------------------------------------------------------------------------------------- open loop (default)
def test_merged_point_vertex_is_wired_to_every_cell():
    """The key-door open loop merges the goal cells of its layers into ONE target vertex (augmented-gcs merged_target)."""
    pytest.importorskip("gcs")
    from gcs.core.graph import HPolytope, RawGCS

    raw = RawGCS(vertices=[], edges=[])
    a = raw.add_vertex(HPolytope.make_box([0.0, 0.0, 0.0], [2.0, 2.0, 2.0]), name="layer0")
    b = raw.add_vertex(HPolytope.make_box([0.0, 0.0, 0.0], [2.0, 2.0, 2.0]), name="layer1")
    idx = gb._add_merged_point_vertex(raw, np.array([1.0, 1.0, 1.0]), [a, b, a])  # duplicates are ignored
    pairs = {(e.u, e.v) for e in raw.edges}
    assert len(raw.vertices) == 3 and {(a, idx), (idx, a), (b, idx), (idx, b)} <= pairs


def test_candidate_goal_times_skip_those_below_the_feasibility_floor():
    times = gb._candidate_goal_times({"n_goal_time_candidates": 5}, t_horizon=10.0, t_min_feasible=5.0)
    assert times == pytest.approx([6.0, 8.0, 10.0])
    assert gb._candidate_goal_times({}, 15.0, 0.0)[0] == pytest.approx(1.0)  # 15 candidates, ascending


def test_unknown_terminal_mode_is_rejected():
    with pytest.raises(ValueError, match="terminal"):
        gb.AugmentedGCSPlanner(terminal="nope")._terminal_mode()


def test_candidate_times_ends_the_path_at_its_arrival_time(capfd):
    """"candidate_times" (former open-loop default): the path stops on the goal when it arrives, no waiting until T."""
    pytest.importorskip("pydrake")
    pytest.importorskip("gcs")
    planner = gb.AugmentedGCSPlanner(cell_method="reverse_search", solver=None, speed_limit=5.0, continuity=1,
                                     max_rounded_paths=10, preprocessing=True, terminal="candidate_times")
    plan = _run(planner, [])  # 8 m at speed limit 5: the earliest candidate arrival time (>= 1.6 s) is about 2 s
    out = capfd.readouterr().out
    assert "goal-cell candidates ready" in out and "solving once" not in out and "target chain" not in out
    assert np.allclose(plan.positions[-1], (9.0, 5.0), atol=1e-3)
    assert plan.times[-1] < 4.0  # ends at the arrival, far before T = 6


def test_goal_segment_target_is_entered_from_every_cell_touching_the_goal_line():
    pytest.importorskip("gcs")
    from gcs.core.graph import HPolytope, RawGCS

    raw = RawGCS(vertices=[], edges=[])
    a = raw.add_vertex(HPolytope.make_box([0.0, 0.0, 0.0], [10.0, 10.0, 2.0]), name="I1")  # contains the goal line
    b = raw.add_vertex(HPolytope.make_box([0.0, 0.0, 2.0], [10.0, 10.0, 4.0]), name="I2")  # contains it too
    c = raw.add_vertex(HPolytope.make_box([0.0, 0.0, 0.0], [5.0, 10.0, 4.0]), name="left")  # misses x = 9
    idx = gb._add_goal_segment_target(raw, np.array([9.0, 5.0]), 4.0)
    pairs = {(e.u, e.v) for e in raw.edges}
    assert pairs == {(a, idx), (b, idx)}  # directed: the path ends there, nothing leaves the target
    assert c not in {u for u, _ in pairs}
    with pytest.raises(RuntimeError, match="never free"):
        gb._add_goal_segment_target(raw, np.array([20.0, 5.0]), 4.0)


def test_goal_injection_skips_times_at_which_the_goal_is_occupied():
    injected = []
    blocker = _slab((8, 4), (10, 6), 0.0, 2.0)  # covers the goal for t in [0, 2]
    n = gb._inject_goal_points(np.array([9.0, 5.0]), [1.0, 3.0], [blocker], [injected.append])
    assert n == 1 and len(injected) == 1 and injected[0][2] == pytest.approx(3.0)


def test_open_loop_default_is_free_arrival_with_one_solve(capfd):
    """Default ("free_arrival", as in augmented-gcs): ONE solve against the goal segment; the path ends at its
    arrival time, which the solver chooses (no grid), far before T."""
    pytest.importorskip("pydrake")
    pytest.importorskip("gcs")
    planner = gb.AugmentedGCSPlanner(cell_method="reverse_search", solver=None, speed_limit=5.0, continuity=1,
                                     max_rounded_paths=10, preprocessing=True)
    assert planner._terminal_mode() == "free_arrival"
    plan = _run(planner, [])  # 8 m at speed limit 5: the fastest arrival is 1.6 s
    out = capfd.readouterr().out
    assert "goal segment" in out and "solving once" in out and "candidates ready" not in out
    assert np.allclose(plan.positions[-1], (9.0, 5.0), atol=1e-3)
    assert plan.times[-1] < 4.0  # ends at the arrival, not at T = 6


def test_free_arrival_waits_out_an_obstacle_on_the_goal(capfd):
    """The goal is covered for t in [0, 3]: the path may only enter the goal segment afterwards."""
    pytest.importorskip("pydrake")
    pytest.importorskip("gcs")
    planner = gb.AugmentedGCSPlanner(cell_method="reverse_search", solver=None, speed_limit=5.0, continuity=1,
                                     max_rounded_paths=10, preprocessing=True)
    blocker = _slab((8, 4), (10, 6), 0.0, 3.0)
    plan = _run(planner, [blocker])
    assert np.allclose(plan.positions[-1], (9.0, 5.0), atol=1e-3)
    assert plan.times[-1] >= 3.0 - 1e-4


def _key_door_env():
    pytest.importorskip("pydrake")
    pytest.importorskip("gcs")
    door = _slab((4.5, 0.0), (5.5, 10.0), 0.0, 8.0, "door")  # a full-height wall: the goal side needs the key
    return door, np.array([1.5, 7.5]), np.array([2.5, 8.5])


def _key_door_plan(terminal):
    door, key_lo, key_hi = _key_door_env()
    planner = gb.AugmentedGCSPlanner(cell_method="reverse_search", solver=None, speed_limit=5.0, continuity=1,
                                     max_rounded_paths=10, preprocessing=True, merge_level=1, terminal=terminal)
    return planner.plan_key_door(np.array([1.0, 1.0]), np.array([9.0, 1.0]), FIELD, [], door, key_lo, key_hi, 8.0)


def test_key_door_open_loop_merges_the_goal_cells_and_ends_at_the_arrival(capfd):
    plan = _key_door_plan("candidate_times")
    out = capfd.readouterr().out
    assert "merged goal-cell candidates ready" in out and "merged goal (locked + unlocked layer)" in out
    assert np.allclose(plan.positions[-1], (9.0, 1.0), atol=1e-3) and plan.times[-1] < 6.0  # not waiting until T = 8


def test_key_door_free_arrival_ends_at_the_arrival(capfd):
    plan = _key_door_plan("free_arrival")
    out = capfd.readouterr().out
    assert "goal segment" in out and "solving once" in out
    assert np.allclose(plan.positions[-1], (9.0, 1.0), atol=1e-3) and plan.times[-1] < 6.0  # not waiting until T = 8


def test_key_door_fixed_time_still_ends_at_T(capfd):
    plan = _key_door_plan("fixed_time")
    assert "target chain" in capfd.readouterr().out
    assert np.allclose(plan.positions[-1], (9.0, 1.0), atol=1e-3) and plan.times[-1] == pytest.approx(8.0, abs=1e-4)
