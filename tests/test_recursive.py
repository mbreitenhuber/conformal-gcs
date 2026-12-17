"""Unit tests for `conformal_gcs.recursive` (no GCS solves; one tiny calibration at the end)."""
from __future__ import annotations

import numpy as np

from conformal_gcs.recursive import polytopes as pt
from conformal_gcs.recursive.certificates import RunningKeyCertificate, RunningObstacleCertificate, _key_box_rows
from conformal_gcs.recursive.dynamics import AgentSpec, BranchMode, simulate_scenes
from conformal_gcs.recursive.predictors import UNREVEALED, ModeClassifierPredictor


def _box(lo, hi, t0, t1):
    return np.array([
        [1, 0, 0, hi[0]], [-1, 0, 0, -lo[0]], [0, 1, 0, hi[1]], [0, -1, 0, -lo[1]], [0, 0, -1, -t0], [0, 0, 1, t1],
    ], dtype=float)


def _spec(**kw):
    base = dict(start=np.array([0.0, 0.0]), heading0=0.0, speed=1.0, speed_noise_std=0.1, speed_max=1.3,
                heading_noise_std=0.05, t_branch=1.0,
                modes=[BranchMode("up", 0.9), BranchMode("straight", 0.0), BranchMode("down", -0.9)])
    base.update(kw)
    return AgentSpec(**base)


# ------------------------------------------------------------------ polytopes
def test_prune_drops_redundant_rows_and_detects_empty():
    box = _box([0, 0], [1, 1], 0, 1)
    redundant = np.vstack([box, [[1, 0, 0, 5.0]]])  # x <= 5 is implied by x <= 1
    assert pt.prune(redundant).shape[0] == 6
    assert pt.intersect(_box([0, 0], [1, 1], 0, 1), _box([2, 2], [3, 3], 0, 1)) is None


def test_intersection_is_the_overlap():
    inter = pt.intersect(_box([0, 0], [2, 2], 0, 1), _box([1, 1], [3, 3], 0, 1))
    inside = np.array([[1.5, 1.5, 0.5]])
    outside = np.array([[0.5, 0.5, 0.5], [2.5, 2.5, 0.5]])
    assert pt.contains(inter, inside).all() and not pt.contains(inter, outside).any()


def test_shift_time_preserves_membership():
    # a sloped slab: x <= 1 + 0.5 t
    C = np.vstack([_box([-5, -5], [5, 5], 0, 4), [[1, 0, -0.5, 1.0]]])
    pts = np.array([[1.4, 0.0, 1.0], [2.9, 0.0, 4.0], [2.2, 0.0, 1.0]])
    shifted = pt.shift_time(C, 1.0)
    pts_shifted = pts - np.array([0, 0, 1.0])
    assert (pt.contains(C, pts) == pt.contains(shifted, pts_shifted)).all()


# ------------------------------------------------------------------ dynamics / predictor
def test_scene_speed_is_hard_bounded_and_modes_separate():
    spec = _spec()
    sc = simulate_scenes(spec, 300, seed=1, n_anchor=6, dt_coarse=1.0, substeps=10)
    step = np.linalg.norm(np.diff(sc.fine, axis=1), axis=2) / 0.1
    assert step.max() <= spec.speed_max + 1e-9
    end = sc.coarse[:, -1, 1]  # y at the final anchor
    assert end[sc.mode == 0].mean() > end[sc.mode == 1].mean() > end[sc.mode == 2].mean()


def test_classifier_reveals_the_branch_only_after_it_happened():
    spec = _spec()
    train = simulate_scenes(spec, 400, seed=2, n_anchor=6, dt_coarse=1.0, substeps=10)
    test = simulate_scenes(spec, 200, seed=3, n_anchor=6, dt_coarse=1.0, substeps=10)
    pred = ModeClassifierPredictor(n_anchor=6, n_replan=4).fit(train.coarse, train.mode)
    assert (pred.classify_batch(test.coarse, 0) == UNREVEALED).all()
    late = pred.classify_batch(test.coarse, 3)  # two seconds after the branch
    assert np.mean(late == test.mode) > 0.9
    Z = pred.residual_matrix(test.coarse, [(5, 0), (5, 3)])
    assert np.abs(Z[:, 1]).mean() < np.abs(Z[:, 0]).mean()  # same target anchor, much shorter lead


# ------------------------------------------------------------------ certificates
def test_running_obstacle_certificate_only_shrinks():
    cert = RunningObstacleCertificate()
    cert.update({0: [_box([0, 0], [4, 4], 0, 1), _box([6, 0], [10, 4], 0, 1)]})  # two branches
    rng = np.random.default_rng(0)
    pts = np.column_stack([rng.uniform(-1, 11, 400), rng.uniform(-1, 5, 400), rng.uniform(0, 1, 400)])
    before = cert.contains(pts)
    cert.update({0: [_box([0, 0], [4, 4], 0, 1)]})  # the revealed branch
    after = cert.contains(pts)
    assert after.sum() < before.sum() and not (after & ~before).any()
    assert len(cert.intervals[0]) == 1  # the other branch's tuple is empty and gets pruned


def test_key_box_shrinks_inward_and_union_only_grows():
    rows = _key_box_rows(np.array([-1.0, -1.0]), np.array([1.0, 1.0]), L=0.5, t0=0.0, t1=1.0)
    assert pt.contains(rows, np.array([[0.0, 0.0, 1.0], [0.9, 0.0, 0.0]])).all()
    assert not pt.contains(rows, np.array([[0.9, 0.0, 1.0]])).any()  # shrunk by L*dt = 0.5 on each side
    cert = RunningKeyCertificate()
    cert.update(0, {1: pt.prune(_box([0, 0], [1, 1], 1, 2))})
    p = np.array([[0.5, 0.5, 1.5], [5.0, 5.0, 1.5]])
    first = cert.contains(p)
    cert.update(1, {1: pt.prune(_box([4.5, 4.5], [5.5, 5.5], 1, 2))})
    assert cert.contains(p).sum() >= first.sum() and cert.contains(p).all()


def test_key_margin_keeps_the_detected_pickup_inside_the_exact_certificate():
    from conformal_gcs.recursive.loop import TaskSpec

    task = TaskSpec(name="k", kind="key_door", field_bounds=(0, 20, 0, 20), robot_start=np.zeros(2),
                    goal=np.ones(2), dt=1.0, n_anchor=4, v_max=1.0, rho=2.0, planner_kwargs={})
    assert task.rho_inner == 2.0 - task.key_margin and task.unlock_tol < task.key_margin
    # a plan grazing the shrunk box from OUTSIDE by solver tolerance (2e-3) is detected ...
    rows = _key_box_rows(np.array([-1.0, -1.0]), np.array([1.0, 1.0]), L=0.5, t0=0.0, t1=1.0)
    grazing = np.array([[1.002, 0.0, 0.0]])
    assert not pt.contains(rows, grazing, tol=1e-4).any() and pt.contains(rows, grazing, tol=task.unlock_tol).all()
    # ... and anything detected is still inside the box built with the TRUE pickup half-width
    exact = _key_box_rows(np.array([-1.0 - task.key_margin] * 2), np.array([1.0 + task.key_margin] * 2), 0.5, 0.0, 1.0)
    edge = np.array([[1.0 + task.unlock_tol, 0.0, 0.0]])
    assert pt.contains(rows, edge, tol=task.unlock_tol + 1e-12).all() and pt.contains(exact, edge).all()
    # the obstacle task keeps its radius untouched
    avoid = TaskSpec(name="a", kind="avoid", field_bounds=(0, 1, 0, 1), robot_start=np.zeros(2), goal=np.ones(2),
                     dt=1.0, n_anchor=2, v_max=1.0, rho=0.8, planner_kwargs={})
    assert avoid.rho_inner == 0.8


def test_plan_step_cache_solves_identical_problems_once():
    from conformal_gcs.conformal.spacetime_obstacle import SpacetimeSlab
    from conformal_gcs.planning.gcs_backend import PlannedTrajectory
    from conformal_gcs.recursive.loop import TaskSpec, plan_step

    class CountingPlanner:
        calls = 0

        def plan(self, start, goal, bounds, obstacles, horizon):
            CountingPlanner.calls += 1
            return PlannedTrajectory(times=np.array([0.0, horizon]), positions=np.stack([start, goal]))

    task = TaskSpec(name="t", kind="avoid", field_bounds=(0, 20, 0, 20), robot_start=np.array([2.0, 8.0]),
                    goal=np.array([18.0, 8.0]), dt=1.0, n_anchor=4, v_max=1.0, rho=0.5, planner_kwargs={})
    c = np.zeros(2)
    slab = lambda hi: [SpacetimeSlab("s", 1, 1.0, 2.0, _box([5, 5], [hi, hi], 1, 2), c, c)]
    cache: dict = {}
    start = task.robot_start
    p1 = plan_step(task, CountingPlanner(), 0.0, start, slab(7), [], False, cache=cache)
    p2 = plan_step(task, CountingPlanner(), 0.0, start, slab(7), [], False, cache=cache)  # same problem
    assert CountingPlanner.calls == 1 and p2 is p1
    plan_step(task, CountingPlanner(), 0.0, start, slab(8), [], False, cache=cache)  # different certificate
    plan_step(task, CountingPlanner(), 0.0, start + 0.1, slab(7), [], False, cache=cache)  # different start
    assert CountingPlanner.calls == 3
    plan_step(task, CountingPlanner(), 0.0, start, slab(7), [], False)  # no cache: always solved
    assert CountingPlanner.calls == 4


def test_running_obstacle_cap_merges_inside_the_old_pieces():
    cert = RunningObstacleCertificate(max_polys=2)
    cert.update({0: [_box([0, 0], [6, 6], 0, 1)]})
    rng = np.random.default_rng(1)
    pts = np.column_stack([rng.uniform(-1, 7, 600), rng.uniform(-1, 7, 600), rng.uniform(0, 1, 600)])
    before = cert.contains(pts)
    # three overlapping new pieces -> more than max_polys exact intersections -> merged by hull
    new = [_box([0, 0], [2, 6], 0, 1), _box([1, 0], [3, 6], 0, 1), _box([2, 0], [4, 6], 0, 1)]
    cert.update({0: new})
    after = cert.contains(pts)
    exact = np.zeros(len(pts), dtype=bool)
    for b in new:
        exact |= pt.contains(b, pts)
    assert not (after & ~before).any()  # still inside the previous running certificate
    assert (after >= exact).all()  # still contains the exact intersection (valid outer certificate)
    assert len(cert.intervals[0]) == 1
