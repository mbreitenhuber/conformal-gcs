"""Tests for the multi-agent / experiment extensions of the recursive pipeline (fake planners, tiny budgets)."""
from __future__ import annotations

import numpy as np
import pytest
from conformal_region_designer.clustering import MeanShiftClustering

from conformal_gcs.config import CalibrationConfig
from conformal_gcs.conformal.spacetime_obstacle import SpacetimeSlab
from conformal_gcs.planning.gcs_backend import PlannedTrajectory
from conformal_gcs.recursive.calibration_cl import calibrate_closed_loop, calibrate_joint
from conformal_gcs.recursive.dynamics import AgentSpec, BranchMode, simulate_scenes
from conformal_gcs.recursive.loop import AgentRole, TaskSpec, plan_step_doors, run_closed_loop
from conformal_gcs.recursive.predictors import UNREVEALED, ClassifierSpec, ModeClassifierPredictor


def _box(lo, hi, t0, t1):
    return np.array([
        [1, 0, 0, hi[0]], [-1, 0, 0, -lo[0]], [0, 1, 0, hi[1]], [0, -1, 0, -lo[1]], [0, 0, -1, -t0], [0, 0, 1, t1],
    ], dtype=float)


def _spec(start=(0.0, 0.0), **kw):
    base = dict(start=np.array(start, float), heading0=0.0, speed=1.0, speed_noise_std=0.08, speed_max=1.4,
                heading_noise_std=0.05, t_branch=1.0,
                modes=[BranchMode("up", 0.9), BranchMode("straight", 0.0), BranchMode("down", -0.9)])
    base.update(kw)
    return AgentSpec(**base)


def _cfg(seed=3, n=80, n_train=100):
    return CalibrationConfig(delta=0.1, n_trajectories_per_mode=n, n_train_per_mode=n_train, cal_split_fraction=0.5,
                             seed=seed, clustering=MeanShiftClustering(bandwidth=1.0))


class FakePlanner:
    """Straight line start -> goal; records which planner entry point was used."""

    def __init__(self):
        self.calls = []

    def _line(self, start, goal, H):
        return PlannedTrajectory(times=np.array([0.0, H]), positions=np.stack([np.asarray(start), np.asarray(goal)]))

    def plan(self, start, goal, bounds, obstacles, H):
        self.calls.append(("plan",))
        return self._line(start, goal, H)

    def plan_key_door(self, start, goal, bounds, obstacles, door, t_horizon=0.0, key_regions=None, **kw):
        self.calls.append(("key_door", len(key_regions or [])))
        return self._line(start, goal, t_horizon)

    def plan_two_key_door(self, start, goal, bounds, obstacles, door_a, door_b, key_a, key_b, H):
        self.calls.append(("two_key_door", len(key_a), len(key_b)))
        return self._line(start, goal, H)


# ------------------------------------------------------------------ dynamics and classifier variants
def test_stop_branch_stops_the_agent_and_default_factor_changes_nothing():
    spec = _spec(modes=[BranchMode("go", 0.0), BranchMode("stop", 0.0, speed_factor=0.0)], t_branch=1.0)
    sc = simulate_scenes(spec, 200, seed=1, n_anchor=5, dt_coarse=1.0, substeps=10)
    late = np.linalg.norm(sc.coarse[:, 5] - sc.coarse[:, 2], axis=1)
    assert late[sc.mode == 1].max() < 1e-6 and late[sc.mode == 0].mean() > 2.0
    step = np.linalg.norm(np.diff(sc.fine, axis=1), axis=2) / 0.1
    assert step.max() <= spec.speed_max + 1e-9


def test_classifier_spec_parse_and_variants():
    assert ClassifierSpec.parse("none").kind == "none"
    assert ClassifierSpec.parse("noise:1.5").feature_noise == 1.5
    assert ClassifierSpec.parse("pmin:0.9").p_min == 0.9
    with pytest.raises(ValueError):
        ClassifierSpec.parse("bogus")
    spec = _spec()
    train = simulate_scenes(spec, 300, 2, 6, 1.0, 10)
    test = simulate_scenes(spec, 100, 3, 6, 1.0, 10)
    none = ModeClassifierPredictor(6, 4, ClassifierSpec(kind="none")).fit(train.coarse, train.mode)
    assert (none.classify_batch(test.coarse, 3) == UNREVEALED).all()
    noisy = ModeClassifierPredictor(6, 4, ClassifierSpec(feature_noise=3.0)).fit(train.coarse, train.mode)
    a, b = noisy.classify_batch(test.coarse, 3), noisy.classify_batch(test.coarse, 3)
    assert (a == b).all()  # deterministic per history
    clean = ModeClassifierPredictor(6, 4).fit(train.coarse, train.mode)
    # noisy features make the classifier less confident: fewer scenes clear `p_min`, so fewer are revealed
    revealed = lambda p: float(np.mean(p.classify_batch(test.coarse, 3) != UNREVEALED))  # noqa: E731
    assert revealed(clean) > revealed(noisy)
    rep = clean.accuracy_by_step(test.coarse, test.mode)
    assert len(rep) == 4 and rep[0]["revealed"] == 0.0 and rep[3]["revealed"] > 0.5


# ------------------------------------------------------------------ joint calibration
def test_joint_calibration_of_one_agent_equals_the_single_agent_one_and_shares_the_quantile():
    N, R = 3, 1  # two pairs per agent: the per-pair shape fitting is the expensive part, this checks logic only
    specs = [_spec(), _spec(start=(0.0, 3.0), speed_noise_std=0.2, heading_noise_std=0.12)]
    trains = [simulate_scenes(s, 100, 1 + i, N, 1.0, 10) for i, s in enumerate(specs)]
    cals = [simulate_scenes(s, 80, 11 + i, N, 1.0, 10) for i, s in enumerate(specs)]
    checks = [simulate_scenes(s, 60, 21 + i, N, 1.0, 10) for i, s in enumerate(specs)]
    single = calibrate_closed_loop(trains[0], trains[0].mode, cals[0], checks[0], N, R, _cfg(5), verbose=False)
    one = calibrate_joint(trains[:1], cals[:1], checks[:1], N, R, [_cfg(5)], verbose=False)
    assert one.target_score == pytest.approx(single.target_score)
    assert one.agents[0].shapes.keys() == single.shapes.keys()
    two = calibrate_joint(trains, cals, checks, N, R, [_cfg(5), _cfg(6)], verbose=False)
    assert all(a.target_score == two.target_score for a in two.agents)
    # the max over agents dominates agent 0's own score, so the shared quantile is at least agent 0's alone
    assert two.target_score >= single.target_score - 1e-9
    assert 0.0 <= two.empirical_coverage <= 1.0


# ------------------------------------------------------------------ planner dispatch by locked doors
def _two_door_task():
    return TaskSpec(
        name="t", kind="multi", field_bounds=(0, 20, 0, 20), robot_start=np.array([1.0, 1.0]),
        goal=np.array([19.0, 19.0]), dt=1.0, n_anchor=4, v_max=1.0, rho=1.0, planner_kwargs={},
        doors=[(np.array([5.0, 5.0]), np.array([6.0, 6.0])), (np.array([9.0, 9.0]), np.array([10.0, 10.0]))],
        roles=[AgentRole("key", 1.0, 1.0, door=0), AgentRole("key", 1.0, 1.0, door=1)],
    )


def test_plan_step_doors_dispatches_on_the_number_of_locked_doors():
    task, c = _two_door_task(), np.zeros(2)
    ka = [SpacetimeSlab("a", 1, 1.0, 2.0, _box([2, 2], [3, 3], 1, 2), c, c)]
    kb = [SpacetimeSlab("b", 1, 1.0, 2.0, _box([7, 7], [8, 8], 1, 2), c, c)] * 2
    planner, start = FakePlanner(), np.array([1.0, 1.0])
    for unlocked, expected in (([False, False], ("two_key_door", 1, 2)), ([True, False], ("key_door", 2)),
                               ([False, True], ("key_door", 1)), ([True, True], ("plan",))):
        planner.calls.clear()
        assert plan_step_doors(task, planner, 0.0, start, [], {0: ka, 1: kb}, unlocked) is not None
        assert planner.calls[-1] == expected


# ------------------------------------------------------------------ the multi-agent loop end to end (fake planner)
def test_multi_agent_loop_with_a_key_an_obstacle_and_deferred_bookkeeping():
    N, R = 3, 2  # three pairs per agent (the minimum for two replanning steps)
    specs = [_spec(start=(3.0, 3.0)), _spec(start=(8.0, 2.0), heading0=np.pi / 2)]
    trains = [simulate_scenes(s, 100, 1 + i, N, 1.0, 10) for i, s in enumerate(specs)]
    cals = [simulate_scenes(s, 80, 11 + i, N, 1.0, 10) for i, s in enumerate(specs)]
    checks = [simulate_scenes(s, 40, 21 + i, N, 1.0, 10) for i, s in enumerate(specs)]
    joint = calibrate_joint(trains, cals, checks, N, R, [_cfg(5), _cfg(6)], verbose=False)
    task = TaskSpec(
        name="m", kind="multi", field_bounds=(0, 12, 0, 12), robot_start=np.array([1.0, 1.0]),
        goal=np.array([11.0, 11.0]), dt=1.0, n_anchor=N, v_max=1.4, rho=1.0, planner_kwargs={},
        doors=[(np.array([9.0, 9.0]), np.array([10.0, 10.0]))],
        roles=[AgentRole("key", 1.0, 1.4, door=0, name="key"), AgentRole("obstacle", 0.8, 1.4, name="guard")],
    )
    test = [simulate_scenes(s, 1, 31 + i, N, 1.0, 10) for i, s in enumerate(specs)]
    fine = np.stack([t.fine[0] for t in test])
    planner = FakePlanner()
    res = run_closed_loop(task, joint, fine, 10, planner, verbose=False, plan_cache={})
    assert res.returned and len(res.snapshots) == R and len(res.key_times_true) == 2
    assert np.isinf(res.key_times_true[1])  # the obstacle agent is not a key
    sn = res.snapshots[-1]
    assert len(sn.classified_modes) == 2 and len(sn.unlocked_doors) == 1
    assert planner.calls[0][0] == "key_door"  # one locked door at step 0
    assert sn.key_pieces is not None and isinstance(sn.obstacle, dict)
    with pytest.raises(ValueError):  # one trajectory for two roles
        run_closed_loop(task, joint, fine[0], 10, planner, verbose=False)


# ------------------------------------------------------------------ overrides, presets
def test_overrides_change_the_example_and_unknown_ones_are_rejected():
    from examples.recursive import EXAMPLES, get_example
    from examples.recursive.base import parse_overrides

    ex = get_example("key_carried_deferred", branch_angle=0.5, n_replan=3, n_anchor=6, classifier="noise:1.0")
    assert ex.agent.modes[0].heading_offset == 0.5 and ex.n_replan == 3 and ex.task.n_anchor == 6
    assert ex.classifier.feature_noise == 1.0 and ex.params["branch_angle"] == 0.5
    assert parse_overrides(["a=1", "b=0.5", "c=x", "d=true"]) == {"a": 1, "b": 0.5, "c": "x", "d": True}
    with pytest.raises(TypeError):
        get_example("key_carried_deferred", no_such_parameter=1)
    for name in ("key_guard", "two_keys"):
        assert name in EXAMPLES
    kg, tk = get_example("key_guard"), get_example("two_keys")
    assert [r.kind for r in kg.task.agent_roles] == ["key", "obstacle"] and len(kg.agents) == 2
    assert len(tk.task.door_boxes) == 2 and [r.door for r in tk.task.agent_roles] == [0, 1]


# ------------------------------------------------------------------ planner-free grid reachability
def test_grid_reach_matches_free_space_and_proves_a_blocked_wall():
    from examples.recursive.base import RecursiveExample
    from examples.recursive.reach_grid import grid_reach

    N, R = 3, 1
    spec = _spec(start=(5.0, 9.0), heading0=0.0)  # far from the robot's line y = 5
    trains, cals, checks = (simulate_scenes(spec, n, s, N, 1.0, 10) for n, s in ((100, 1), (80, 2), (40, 3)))
    calib = calibrate_closed_loop(trains, trains.mode, cals, checks, N, R, _cfg(5), verbose=False)

    def example(walls, goal=(9.0, 5.0)):
        task = TaskSpec(name="g", kind="avoid", field_bounds=(0, 10, 0, 10), robot_start=np.array([1.0, 5.0]),
                        goal=np.array(goal), dt=1.0, n_anchor=N, v_max=1.4, rho=0.5,
                        planner_kwargs=dict(speed_limit=4.0), walls=walls)
        return RecursiveExample(name="g", description="", task=task, agent=spec, n_replan=R)

    free = grid_reach(example([]), calib)
    assert free["free_space"] == pytest.approx(2.0, abs=0.45) and free["earliest"] is not None
    assert free["earliest"] >= free["free_space"] - 1e-9
    assert free["goal_free_at_end"]  # the agent is far from the goal
    # a goal the agent drives onto before the end of the horizon (it is at about (8, 9) at T = 3): not free at T
    assert not grid_reach(example([], goal=(8.0, 9.0)), calib)["goal_free_at_end"]
    blocked = grid_reach(example([(np.array([4.5, 0.0]), np.array([5.5, 10.0]))]), calib)
    assert blocked["earliest"] is None and blocked["free_space"] is None


# ------------------------------------------------------------------ the two coverage experiments (tiny budgets)
def test_closed_loop_coverage_trial_and_plot(tmp_path, monkeypatch):
    from examples.recursive import run_coverage_cl as rc

    monkeypatch.setattr(rc, "DCAL1_SIZE", 30)
    monkeypatch.setattr(rc, "DCAL2_SIZE", 120)
    monkeypatch.setattr(rc, "N_CHECK", 200)
    monkeypatch.setattr(rc, "N_TRAIN", 80)
    monkeypatch.setattr(rc, "N_ANCHOR", 3)  # two pairs only: this test checks the logic, not the numbers
    monkeypatch.setattr(rc, "N_REPLAN", 1)
    by_k = {}
    for k in (1, 2):
        t = rc.trial(k, k * 100_000)
        assert all(0.0 <= t[a] <= 1.0 for a in rc.ARMS) and len(t["c_naive"]) == k
        assert t["joint"] >= 0.6  # joint calibration sits near the 0.9 target even at this tiny budget
        by_k[k] = [t]
    rc.plot(by_k, tmp_path)
    assert (tmp_path / "coverage_vs_K.png").stat().st_size > 5000


def test_closed_loop_path_coverage_trial_with_a_fake_planner(tmp_path, monkeypatch):
    from examples.recursive import run_path_coverage_cl as rp

    monkeypatch.setattr(rp, "AugmentedGCSPlanner", lambda **kw: FakePlanner())
    monkeypatch.setattr(rp, "DCAL1", 30)
    monkeypatch.setattr(rp, "DCAL2", 80)
    monkeypatch.setattr(rp, "N_TRAIN", 60)
    monkeypatch.setattr(rp, "N_ANCHOR", 3)  # two pairs only: this test checks the logic, not the numbers
    monkeypatch.setattr(rp, "N_REPLAN", 1)
    task = rp.make_task(2, rp.make_slalom_agents(2))
    assert len(task.agent_roles) == 2 and all(r.kind == "obstacle" for r in task.agent_roles)
    t = rp.trial(2, 200_000, n_scenes=2, verbose=False)
    assert set(t["arms"]) == set(rp.ARMS)
    for arm in rp.ARMS:
        a = t["arms"][arm]
        assert a["returned"] == 2 and 0 <= a["collision_free"] <= 2 and len(a["thresholds"]) == 2
    rp.plot({2: [t]}, tmp_path)
    assert (tmp_path / "path_coverage_vs_K.png").stat().st_size > 5000


def test_fit_region_robust_retries_a_degenerate_cluster_with_a_finer_grid():
    from types import SimpleNamespace

    from conformal_gcs.conformal.calibration import fit_region_robust

    class QhullError(Exception):  # same class name as scipy's, which is what the helper looks at
        pass

    class Stub:
        def __init__(self, fail_times):
            self.de = SimpleNamespace(grid_size=100)
            self.cl = SimpleNamespace(bandwidth=1.0)
            self.fail_times, self.calls = fail_times, []

        def fit(self, Z, verbose=False):
            self.calls.append((self.de.grid_size, self.cl.bandwidth))
            if len(self.calls) <= self.fail_times:
                raise QhullError("QH6214 not enough points")

    ok = Stub(0)
    fit_region_robust(ok, None)
    assert ok.calls == [(100, 1.0)]  # a fit that works the first time is untouched
    st = Stub(2)
    fit_region_robust(st, None)
    assert len(st.calls) == 3 and st.calls[1][0] == 200 and st.calls[2][0] == 300 and st.calls[2][1] > st.calls[1][1] > 1.0
    with pytest.raises(QhullError):
        fit_region_robust(Stub(10), None)
    with pytest.raises(ValueError):  # anything but a Qhull failure is not swallowed

        class Bad(Stub):
            def fit(self, Z, verbose=False):
                raise ValueError("boom")

        fit_region_robust(Bad(0), None)
