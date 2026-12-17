"""Example 5 -- two keys, two doors (the recursive counterpart of `two_key_two_door_room_joint_scenario.py`).

Two parallel gates close the way to the goal: gate 1 (x ~ 12.5, door y in [9, 11]) opens with key 1, gate 2
(x ~ 16, door y in [4, 6]) with key 2. Both keys are carried by forking agents on the robot's side of the gates. Key 1
is the calm one (small positional noise) and key 2 the noisy one, as in the static example; both are calibrated
JOINTLY, so one shared quantile covers both tubes (the price of the joint guarantee shows up as a larger tube for the
calm key). The planner uses its four-state construction while both doors are locked; after one pick-up the remaining
door is a one-key problem, after both there is no door left.

Variant A: both certified windows are reachable in time (the open loop has a plan at step 0), but only just; closed
loop can pick a key up later at its revealed position, which is shorter for the branches that carry the key towards
the gates.

First guess -- tune with `--reach` (it handles two keys). Overrides: `branch_angle`, `t_branch`, `n_replan`,
`n_anchor`, `classifier` (both agents).
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from conformal_gcs.recursive.dynamics import AgentSpec, BranchMode
from conformal_gcs.recursive.loop import AgentRole, TaskSpec
from conformal_gcs.recursive.predictors import ClassifierSpec

from .base import RecursiveExample, register
from .planner import planner_kwargs

FIELD_BOUNDS = (0.0, 20.0, 0.0, 20.0)
ROBOT_START = np.array([6.0, 18.0])
GOAL = np.array([18.0, 1.5])
SEAM = 0.3  # walls overlap the door box slightly so the free-space decomposition sees them as touching
GATE_A = (12.0, 13.0, 9.0, 11.0)  # x0, x1, door y0, y1
GATE_B = (15.5, 16.5, 4.0, 6.0)


def _gate(g):
    x0, x1, y0, y1 = g
    walls = [(np.array([x0, 0.0]), np.array([x1, y0 + SEAM])), (np.array([x0, y1 - SEAM]), np.array([x1, 20.0]))]
    return walls, (np.array([x0, y0]), np.array([x1, y1]))


WALLS_A, DOOR_A = _gate(GATE_A)
WALLS_B, DOOR_B = _gate(GATE_B)
DT = 1.0
KEY_SPEED = 1.0


@register("two_keys")
def two_keys(
    branch_angle: float = 0.9, t_branch: float = 2.0, n_replan: int = 5, n_anchor: Optional[int] = None,
    classifier: str = "logreg",
) -> RecursiveExample:
    modes = [BranchMode("up", +branch_angle), BranchMode("straight", 0.0), BranchMode("down", -branch_angle)]
    key_a = AgentSpec(  # calm
        start=np.array([3.0, 13.0]), heading0=0.0, speed=KEY_SPEED, speed_noise_std=0.05, speed_max=1.3,
        heading_noise_std=0.03, t_branch=t_branch, modes=list(modes),
    )
    key_b = AgentSpec(  # noisy
        start=np.array([5.0, 5.0]), heading0=0.0, speed=KEY_SPEED, speed_noise_std=0.12, speed_max=1.5,
        heading_noise_std=0.08, t_branch=t_branch, modes=list(modes),
    )
    task = TaskSpec(
        name="two_keys", kind="multi", field_bounds=FIELD_BOUNDS, robot_start=ROBOT_START, goal=GOAL, dt=DT,
        n_anchor=8 if n_anchor is None else int(n_anchor), v_max=1.5, rho=1.0,
        planner_kwargs=planner_kwargs(speed_limit=6.5, rounding_kwargs={"k": 2000}),
        walls=WALLS_A + WALLS_B, doors=[DOOR_A, DOOR_B],
        roles=[AgentRole("key", 1.0, key_a.speed_max, door=0, name="key 1"),
               AgentRole("key", 1.5, key_b.speed_max, door=1, name="key 2")],
    )
    return RecursiveExample(
        name="two_keys", description="two keys / two doors, calm and noisy key calibrated jointly",
        task=task, agents=[key_a, key_b], n_replan=int(n_replan), cluster_bandwidth=1.0,
        classifier=ClassifierSpec.parse(classifier),
    )
