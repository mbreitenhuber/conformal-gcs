"""Example 2 -- a key carried by a forking agent; the goal sits in a room whose only entrance is a door
(task kind "key_door"; room, walls and door as in `uncertain_key_room_scenario.py`).

The key moves east along a corridor and at t_branch commits to one of three branches. Eroded by the footprint
`rho_key`, the guaranteed-reachable key region needs EVERY mode's erosion to contain the aim point (5.29), so
once the branches have separated by more than ~2 (rho_key - spread) the open-loop certificate is EMPTY: the key
cannot be certified after that. After the commitment is visible, the classifier reveals the branch, and the running
INNER certificate (a union over steps) gains pieces that did not exist at t = 0.

* `key_carried_deferred` (the deferred-start extension): the key starts so far away that the robot cannot
  reach it inside the early window; P_1 is infeasible. Open loop therefore never returns a trajectory; closed loop
  waits (`allow_deferred_start`) and starts as soon as a certified pick-up exists.

Tuned with `run_recursive.py --reach` (open-loop calibration + reachability of the certified key regions; with
`KEY_RHO = 1.0` and the robot's speed limit 6.5): best slack -0.60 s (no open-loop plan can exist). The key start is
chosen so that all three branches stay inside the field and clear of the walls and the door for the whole horizon,
except the 'up' branch, which leaves the field at t ~ 5.5 s (the closed loop must pick the key up before that).

Overrides (`--set`, sweeps): `branch_angle` (fork width), `t_branch`, `n_replan`, `n_anchor`, `classifier`.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from conformal_gcs.recursive.dynamics import AgentSpec, BranchMode
from conformal_gcs.recursive.loop import TaskSpec
from conformal_gcs.recursive.predictors import ClassifierSpec

from .base import RecursiveExample, register
from .planner import planner_kwargs

FIELD_BOUNDS = (0.0, 20.0, 0.0, 20.0)
ROBOT_START = np.array([2.0, 2.0])
GOAL = np.array([18.0, 18.0])
# The room [15, 20]^2 is closed by two walls and the door in its inner corner.
WALLS = [
    (np.array([14.5, 16.0]), np.array([15.5, 20.0])),
    (np.array([16.0, 14.5]), np.array([20.0, 15.5])),
]
DOOR = (np.array([14.5, 14.5]), np.array([16.0, 16.0]))

DT = 1.0
KEY_SPEED = 1.0
KEY_SPEED_MAX = 1.3  # == L_fwd
KEY_RHO = 1.0  # L_inf footprint half-width for erosion (small: the key cannot be certified once branches separate)


def _example(name: str, description: str, key_start, t_branch: float, n_replan: int, n_anchor: int,
             deferred: bool, branch_angle: float, classifier: str) -> RecursiveExample:
    agent = AgentSpec(
        start=np.asarray(key_start, dtype=float), heading0=0.0, speed=KEY_SPEED, speed_noise_std=0.08,
        speed_max=KEY_SPEED_MAX, heading_noise_std=0.05, t_branch=t_branch,
        modes=[BranchMode("up", +branch_angle), BranchMode("straight", 0.0), BranchMode("down", -branch_angle)],
    )
    task = TaskSpec(
        name=name, kind="key_door", field_bounds=FIELD_BOUNDS, robot_start=ROBOT_START, goal=GOAL, dt=DT,
        n_anchor=n_anchor, v_max=KEY_SPEED_MAX, rho=KEY_RHO,
        planner_kwargs=planner_kwargs(speed_limit=6.5), walls=WALLS, door=DOOR,
    )
    return RecursiveExample(
        name=name, description=description, task=task, agent=agent, n_replan=n_replan,
        cluster_bandwidth=1.0, allow_deferred_start=deferred,
        classifier=ClassifierSpec.parse(classifier),
    )


@register("key_carried_deferred")
def key_carried_deferred(
    branch_angle: float = 0.9, t_branch: float = 1.0, n_replan: int = 5, n_anchor: Optional[int] = None,
    classifier: str = "logreg",
) -> RecursiveExample:
    return _example(
        "key_carried_deferred", "variant B: key too far for an early pick-up; open loop infeasible, closed loop waits",
        key_start=(2.0, 16.5), t_branch=t_branch, n_replan=int(n_replan),
        n_anchor=9 if n_anchor is None else int(n_anchor), deferred=True, branch_angle=branch_angle,
        classifier=classifier,
    )
