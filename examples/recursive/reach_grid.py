"""Planner-free reachability on a grid: can an OPEN-LOOP trajectory exist at all, and how early could it arrive?

Time-expanded reachability through the open-loop certificates of step 0. State = which keys have been picked up (one
bit per key agent); a locked door blocks its box. The robot moves at most `speed_limit` per time step (one cell per
step; the neighbourhood alternates between 8- and 4-connected, which is within ~20 % of a Euclidean disk). Obstacle
tubes block cells; passing through an inner key piece sets that key's bit.

The grid over-approximates what the planner can do, so "never" PROVES that no open-loop plan exists (variant B), while
a number is a slightly optimistic estimate of the earliest arrival (variant A). Use it to tune an example locally: the
only cost is the open-loop calibration (minutes).
"""
from __future__ import annotations

from typing import Dict

import numpy as np
from scipy.ndimage import binary_dilation

from conformal_gcs.recursive import polytopes as pt
from conformal_gcs.recursive.calibration_cl import JointCalibration
from conformal_gcs.recursive.certificates import key_step_pieces, obstacle_step_tubes

from .base import RecursiveExample


def grid_reach(ex: RecursiveExample, calib, res: float = 0.25, margin: float = 0.0) -> Dict:
    """`earliest` (first time a goal cell is reachable in the open-loop tube, None if never) and `free_space` (the
    same without any agent and with every door open -- the lower bound).

    `margin` enlarges every tube piece by that clearance (in length units): with 0 the grid happily squeezes through
    arbitrarily thin free channels, which the real planner (smooth curves, a convex decomposition) cannot. An example
    that is feasible only at margin 0 is a knife-edge; use a margin of ~0.3 to judge it."""
    task = ex.task
    roles = task.agent_roles
    calibs = list(calib.agents) if isinstance(calib, JointCalibration) else [calib]
    tau, T = task.tau, task.T
    v = float(task.planner_kwargs.get("speed_limit", 5.0))
    x0, x1, y0, y1 = task.field_bounds
    xs, ys = np.arange(x0, x1 + res / 2, res), np.arange(y0, y1 + res / 2, res)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    flat_xy = np.column_stack([X.ravel(), Y.ravel()])

    def box(lo, hi):
        return (X >= lo[0]) & (X <= hi[0]) & (Y >= lo[1]) & (Y <= hi[1])

    walls = np.zeros_like(X, dtype=bool)
    for lo, hi in task.walls:
        walls |= box(lo, hi)
    doors = [box(lo, hi) for lo, hi in task.door_boxes]

    obstacle_pieces, key_pieces = [], {}
    for a, (role, cb, spec) in enumerate(zip(roles, calibs, ex.agents)):
        hist = np.asarray([spec.start])
        pred = cb.predictor.predict(hist, 0)
        if role.kind == "obstacle":
            obstacle_pieces.append(obstacle_step_tubes(cb, 0, hist[0], pred, tau, role.v_max, role.rho))
        else:
            key_pieces[a] = key_step_pieces(cb, 0, hist[0], pred, tau, role.v_max, role.rho_inner(task.key_margin))
    key_ids = sorted(key_pieces)
    n_states = 2 ** len(key_ids)
    dt_g = res / v
    n_steps = int(np.ceil(T / dt_g))
    goal_cells = np.hypot(X - task.goal[0], Y - task.goal[1]) <= max(res, task.goal_tol)
    start_cell = np.zeros_like(X, dtype=bool)
    start_cell[int(np.argmin(np.abs(xs - task.robot_start[0]))), int(np.argmin(np.abs(ys - task.robot_start[1])))] = True

    def mask_at(pieces_by_interval, t):
        k = int(np.clip(np.searchsorted(tau, t + 1e-9, side="right") - 1, 0, task.n_anchor - 1))
        polys = pieces_by_interval.get(k, [])
        polys = polys if isinstance(polys, list) else [polys]
        pts = np.column_stack([flat_xy, np.full(flat_xy.shape[0], t)])
        hit = np.zeros(flat_xy.shape[0], dtype=bool)
        for p in polys:
            hit |= pt.contains(p, pts, tol=margin)
        return hit.reshape(X.shape)

    def propagate(with_tubes: bool, doors_open: bool):
        R = [np.zeros_like(X, dtype=bool) for _ in range(n_states)]
        R[0] = start_cell.copy()
        for step in range(1, n_steps + 1):
            t = step * dt_g
            struct = np.ones((3, 3), bool) if step % 2 else np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], bool)
            blocked_obst = np.zeros_like(X, dtype=bool)
            keymask = {}
            if with_tubes:
                for pieces in obstacle_pieces:
                    blocked_obst |= mask_at(pieces, t)
                for a in key_ids:
                    keymask[a] = mask_at(key_pieces[a], t)
            new = []
            for state in range(n_states):
                free = ~walls & ~blocked_obst
                if not doors_open:
                    for d, dm in enumerate(doors):
                        opened = any((state >> key_ids.index(a)) & 1
                                     for a in key_ids if roles[a].door == d)
                        if not opened:
                            free &= ~dm
                new.append(binary_dilation(R[state], structure=struct) & free)
            if with_tubes:
                for state in range(n_states):  # picking a key; ascending order handles chains of pickups
                    for bit, a in enumerate(key_ids):
                        if not (state >> bit) & 1:
                            gain = new[state] & keymask[a]
                            if gain.any():
                                new[state | (1 << bit)] = new[state | (1 << bit)] | gain
            R = new
            if any((r & goal_cells).any() for r in R):
                return t
            if not any(r.any() for r in R):
                return None
        return None

    # The planner ends every plan ON the goal at the horizon T (fixed final time), so the goal must lie outside every
    # step-0 tube at T. The grid time-expansion above stops at the first arrival and does not look at this.
    blocked_end = np.zeros_like(X, dtype=bool)
    for pieces in obstacle_pieces:
        blocked_end |= mask_at(pieces, T - 1e-6)
    gi, gj = int(np.argmin(np.abs(xs - task.goal[0]))), int(np.argmin(np.abs(ys - task.goal[1])))
    return dict(earliest=propagate(True, False), free_space=propagate(False, True), res=res, speed=v,
                goal_free_at_end=bool(not blocked_end[gi, gj]))


def print_grid_reach(ex: RecursiveExample, calib, margins=(0.0, 0.3)) -> None:
    print(f"\n[{ex.name}] planner-free grid estimate of the OPEN-LOOP problem at step 0 "
          f"(robot speed limit {ex.task.planner_kwargs.get('speed_limit')}, horizon {ex.task.T:g}):")
    for i, margin in enumerate(margins):
        out = grid_reach(ex, calib, margin=margin)
        fs, ea = out["free_space"], out["earliest"]
        if i == 0:
            print("  fastest arrival without any agent    : "
                  + ("never (blocked by the walls)" if fs is None else f"{fs:.2f} s"))
        tag = "no clearance " if margin == 0 else f"clearance {margin:.1f}"
        if ea is None:
            print(f"  open-loop tube, {tag}: NEVER -> no open-loop plan can exist (variant B)")
        else:
            extra = "" if fs is None else f"  (+{ea - fs:.2f} s because of the agents)"
            print(f"  open-loop tube, {tag}: {ea:.2f} s{extra}")
        if out["goal_free_at_end"]:
            print(f"  goal free at the end of the horizon (t = {ex.task.T:g}), {tag}: yes")
        else:
            print(f"  goal free at the end of the horizon (t = {ex.task.T:g}), {tag}: NO -> the planner needs the goal "
                  f"outside every tube at T (fixed final time): it will report the problem infeasible. Move the goal, "
                  f"shorten the horizon or change the agent.")
    print("  An example that needs margin 0 is a knife-edge for the real planner; variant A should survive a "
          "clearance of about 0.3 with room to spare in the horizon.")
