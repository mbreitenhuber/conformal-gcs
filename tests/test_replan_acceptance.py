"""The recursive loop adopts a solution of P_s only if it is strictly better than the rest of the previous plan
(`loop.plan_cost`: path length + time until the goal, on [tau_s, T])."""
import numpy as np

from conformal_gcs.planning.gcs_backend import PlannedTrajectory
from conformal_gcs.recursive.loop import TaskSpec, _wait_plan, plan_cost


def _task():
    return TaskSpec(name="t", kind="avoid", field_bounds=(0, 20, 0, 20), robot_start=np.array([2.0, 8.0]),
                    goal=np.array([18.0, 8.0]), dt=1.0, n_anchor=10, v_max=2.0, rho=0.5, planner_kwargs={})


def test_cost_is_remaining_length_plus_time_to_goal():
    task = _task()
    # straight from (2, 8) to the goal (length 16) between t = 0 and t = 4, then waiting until T = 10
    plan = PlannedTrajectory(times=np.array([0.0, 4.0, 10.0]),
                             positions=np.array([[2.0, 8.0], [18.0, 8.0], [18.0, 8.0]]))
    # (arrival counts within goal_tol = 0.05 of the goal, hence the slightly lower value)
    assert abs(plan_cost(task, plan, 0.0) - (16.0 + 4.0)) < 0.1
    # from t = 1 only the remaining 12 units and 3 s count
    assert abs(plan_cost(task, plan, 1.0) - (12.0 + 3.0)) < 0.1


def test_a_detour_costs_more_and_waiting_costs_infinity():
    task = _task()
    straight = PlannedTrajectory(times=np.array([0.0, 4.0, 10.0]),
                                 positions=np.array([[2.0, 8.0], [18.0, 8.0], [18.0, 8.0]]))
    detour = PlannedTrajectory(times=np.array([0.0, 3.0, 6.0, 10.0]),
                               positions=np.array([[2.0, 8.0], [10.0, 14.0], [18.0, 8.0], [18.0, 8.0]]))
    assert plan_cost(task, detour, 0.0) > plan_cost(task, straight, 0.0)
    assert plan_cost(task, _wait_plan(np.array([2.0, 8.0]), 0.0, 10.0), 0.0) == float("inf")
