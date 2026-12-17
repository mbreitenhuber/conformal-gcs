"""Cheap pre-check for the key examples: can an OPEN-LOOP plan exist at all?

At step 0 the open-loop inner key certificate has a piece in interval `k` only while the key's branches are still close
enough for one aim point to work for every branch. This module lists those pieces and tests, with straight-line
distances at the planner's `speed_limit` (ignoring walls), whether the robot can be inside one of them in time AND
still reach the goal by the end of the horizon:

    ||p - start|| / v <= t   and   t + ||p - goal|| / v <= T      for some (p, t) in a piece.

The test is a NECESSARY condition. "not reachable" therefore proves that no open-loop trajectory exists (the open
loop returns nothing and the closed loop has to wait); "reachable" only says the planner may find one. Points are
sampled (vertices, edge midpoints, centroid of the cross-section at several times), so a verdict "not reachable" by a
small margin should be read as borderline.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np

from conformal_gcs.recursive.calibration_cl import ClosedLoopCalibration
from conformal_gcs.recursive.certificates import key_step_pieces

from .base import RecursiveExample
from .plots import cross_section


def _sample_points(V: np.ndarray) -> np.ndarray:
    mid = 0.5 * (V + np.roll(V, -1, axis=0))
    return np.vstack([V, mid, V.mean(axis=0, keepdims=True)])


def open_loop_reachability(ex: RecursiveExample, calib_open: ClosedLoopCalibration, n_times: int = 9) -> List[Dict]:
    task = ex.task
    tau = task.tau
    v = float(task.planner_kwargs.get("speed_limit", 5.0))
    start, goal = np.asarray(task.robot_start, float), np.asarray(task.goal, float)
    y0 = ex.agent.start  # the key's pose at t = 0 is fixed (nominal-start protocol)
    hist = np.asarray([y0])
    pred = calib_open.predictor.predict(hist, 0)
    pieces = key_step_pieces(calib_open, 0, hist[0], pred, tau, task.v_max, task.rho_inner)
    rows = []
    for k in range(task.n_anchor):
        row = dict(k=k, t0=float(tau[k]), t1=float(tau[k + 1]), certified=k in pieces, best_slack=None, reachable=False)
        if k in pieces:
            best = -np.inf
            for t in np.linspace(tau[k], tau[k + 1], n_times):
                V = cross_section(pieces[k], float(t))
                if V is None:
                    continue
                pts = _sample_points(V)
                to_key = t - np.linalg.norm(pts - start, axis=1) / v  # >= 0: the robot is there in time
                to_goal = task.T - t - np.linalg.norm(pts - goal, axis=1) / v  # >= 0: and can still make the goal
                best = max(best, float(np.max(np.minimum(to_key, to_goal))))
            row["best_slack"] = None if not np.isfinite(best) else best
            row["reachable"] = bool(np.isfinite(best) and best >= 0.0)
        rows.append(row)
    return rows


def print_reachability(ex: RecursiveExample, rows: List[Dict]) -> None:
    task = ex.task
    v = task.planner_kwargs.get("speed_limit", 5.0)
    d_key = float(np.linalg.norm(ex.agent.start - task.robot_start))
    print(f"\n[{ex.name}] open-loop key certificate at step 0; robot speed limit {v}, key starts {d_key:.1f} from the robot "
          f"(branches at t = {ex.agent.t_branch}, key footprint half-width {task.rho}, horizon {task.T:g})")
    print("  interval      window        certified   best slack (s)   reachable in time")
    for r in rows:
        slack = "      -" if r["best_slack"] is None else f"{r['best_slack']:+7.2f}"
        print(f"  k={r['k']}   [{r['t0']:.0f}, {r['t1']:.0f}] s   {'yes' if r['certified'] else 'no ':>9}   {slack:>12}   "
              f"{'yes' if r['reachable'] else 'no'}")
    if any(r["reachable"] for r in rows):
        print("  => an open-loop trajectory may exist (necessary condition met). The closed loop can only gain "
              "through the detour or timing of that early pick-up.")
    else:
        print("  => NO open-loop trajectory can exist: no certified key region is reachable in time. "
              "The open loop returns nothing; the closed loop has to wait for the branch to be revealed.")
