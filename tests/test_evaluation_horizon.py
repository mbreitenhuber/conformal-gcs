"""The evaluation compares the executed trajectory with the realised agents over the WHOLE horizon [0, T] (the robot
stands on the goal until T, so an agent driving over it during that wait is a collision)."""
import numpy as np

from conformal_gcs.recursive.loop import TaskSpec, _evaluate

T = 6.0


def _task():
    return TaskSpec(name="t", kind="avoid", field_bounds=(0, 20, 0, 20), robot_start=np.array([2.0, 8.0]),
                    goal=np.array([18.0, 8.0]), dt=1.0, n_anchor=6, v_max=2.0, rho=0.5, planner_kwargs={})


def _evaluate_with_agent(agent_xy_of_t):
    task = _task()
    # the robot reaches the goal at t = 3 and stays until T
    times = np.array([0.0, 3.0, T])
    positions = np.array([[2.0, 8.0], [18.0, 8.0], [18.0, 8.0]])
    t_fine = np.linspace(0.0, T, 61)
    agent = np.array([agent_xy_of_t(t) for t in t_fine])
    return _evaluate(task, "closed", times, positions, t_fine, [agent], True, 0, [])


def test_an_agent_that_drives_onto_the_goal_after_the_arrival_is_a_collision():
    res = _evaluate_with_agent(lambda t: (18.0, 15.0) if t < 4.5 else (18.0, 8.0))  # arrives on the goal at t = 4.5
    assert res.reached_goal and abs(res.arrival_time - 3.0) < 0.1
    assert res.collision and res.min_clearance < 0 and res.violation


def test_an_agent_that_keeps_away_during_the_wait_is_not_a_collision():
    res = _evaluate_with_agent(lambda t: (18.0, 15.0))
    assert res.reached_goal and not res.collision and not res.violation
    assert abs(res.min_clearance - (7.0 - 0.5)) < 1e-6


def test_a_collision_before_the_arrival_is_still_found():
    res = _evaluate_with_agent(lambda t: (10.0, 8.0))  # sits on the robot's route
    assert res.collision and res.violation
