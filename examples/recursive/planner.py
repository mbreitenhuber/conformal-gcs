"""Planner settings shared by the recursive examples: the project's standard (`run_common.DEFAULT_PLANNER_KWARGS`),
without the free-space debug snapshots (one PNG set per solve would be hundreds of files over a closed-loop run)."""
from __future__ import annotations

from examples.toy_example.run_common import DEFAULT_PLANNER_KWARGS


def planner_kwargs(**overrides) -> dict:
    kwargs = dict(DEFAULT_PLANNER_KWARGS)
    kwargs["debug_free_space_snapshots"] = False
    # the recursive setting plans over a FIXED horizon T with a free arrival time (the robot waits at the goal until T);
    # the open-loop examples keep the planner's default ("free_arrival": the path ends at its arrival)
    kwargs["terminal"] = "fixed_time"
    kwargs.update(overrides)
    return kwargs
