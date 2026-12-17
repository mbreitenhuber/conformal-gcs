"""Re-solve one saved closed-loop planning problem P_s with other planner settings (Table 7.6).

A closed-loop run saves per scene `scenes/scene_XX.pkl` with the robot position and the running obstacle and key
certificates of every step, which is all P_s depends on.

    python -m examples.recursive.replay_step --example frozen_robot_branch --scene 1 --step 1 --variant native
    sbatch cluster/run_replay.sh frozen_robot_branch --scene 1 --step 1 --variant $v

Variants (`VARIANTS`): `baseline` reproduces the run; `flow2000`, `native`, `distance`, `turning` change only the
rounding; the rest remove one ingredient at a time (key layer, fixed final time, rover, walls) to locate what breaks
the planner; `rover_box*` replace the rover tube by merged static boxes (still a valid outer certificate). `--goal X Y`
moves the goal. Results go to `outputs/recursive/<example>/replay/`.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import pickle
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

from conformal_gcs.planning.gcs_backend import AugmentedGCSPlanner
from conformal_gcs.recursive import polytopes as pt
from conformal_gcs.recursive.certificates import RunningKeyCertificate, _key_box_rows
from conformal_gcs.recursive.loop import _solve_step, detect_unlock
from conformal_gcs.conformal.spacetime_obstacle import SpacetimeSlab

from . import get_example
from .base import parse_overrides

OUTPUT_ROOT = Path("outputs/recursive")

FREE_ARRIVAL = dict(terminal="candidate_times")  # the open-loop terminal: the path ends at its arrival time

# name -> planner-kwarg overrides and problem simplifications; rounding variants first, then the diagnostic ladder.
VARIANTS: Dict[str, dict] = {
    "baseline": dict(),  # what the run used
    "flow2000": dict(kw=dict(rounding_strategy="dijkstra-flow", rounding_kwargs={"k": 2000})),
    "native": dict(kw=dict(rounding_strategy=None, max_rounded_paths=100, max_rounding_trials=1000)),  # Drake's own
    "distance": dict(kw=dict(rounding_strategy="dijkstra", rounding_kwargs={"k": 500})),
    "turning": dict(kw=dict(rounding_strategy="dijkstra-turning", rounding_kwargs={"k": 500})),
    "door_open": dict(door_open=True),  # no key layer
    "door_open_free_arrival": dict(door_open=True, kw=FREE_ARRIVAL),  # ... and no fixed final time
    "static": dict(door_open=True, no_rover=True),  # walls only
    "static_free_arrival": dict(door_open=True, no_rover=True, kw=FREE_ARRIVAL),
    "empty": dict(door_open=True, no_rover=True, no_walls=True),  # empty field: must always work
    # walls only, but time cut into the run's 1 s intervals (tiny dummy box per interval)
    "static_split": dict(door_open=True, no_rover=True, split=True),
    "static_split_free_arrival": dict(door_open=True, no_rover=True, split=True, kw=FREE_ARRIVAL),
}

VARIANTS.update({
    # rover tube pieces -> static xy bounding boxes, near-identical intervals merged; only enlarges the obstacle
    "rover_box": dict(rover_box=True),  # the full problem (key layer as in the run)
    "rover_box_door_open": dict(rover_box=True, door_open=True),
})
BOX_MERGE_TOL = 0.5  # merge consecutive intervals if every box moves by at most this much (field units)


def _box_slabs(snap, s: int, tau: np.ndarray) -> List[SpacetimeSlab]:
    """Rover pieces -> static axis-aligned boxes, consecutive near-identical intervals merged (see `rover_box`)."""
    per_k = []
    for k in sorted(snap.obstacle):
        if k < s:
            continue
        boxes = []
        for poly in snap.obstacle[k]:
            V = pt.vertices(poly)
            if V is not None:
                boxes.append((V[:, :2].min(axis=0), V[:, :2].max(axis=0)))
        # merge boxes that lie inside another one up to BOX_MERGE_TOL
        merged = True
        while merged:
            merged = False
            for i in range(len(boxes)):
                for j in range(len(boxes)):
                    a, b = boxes[i], boxes[j]
                    if i != j and np.all(a[0] <= b[0] + BOX_MERGE_TOL) and np.all(b[1] <= a[1] + BOX_MERGE_TOL):
                        boxes[i] = (np.minimum(a[0], b[0]), np.maximum(a[1], b[1]))
                        del boxes[j]
                        merged = True
                        break
                if merged:
                    break
        boxes.sort(key=lambda b: tuple(0.5 * (b[0] + b[1])))
        per_k.append((k, boxes))
    runs: List[list] = []  # [k_first, k_last, boxes]
    for k, boxes in per_k:
        last = runs[-1] if runs else None
        if (last is not None and last[1] == k - 1 and len(last[2]) == len(boxes)
                and all(np.abs(a[0] - b[0]).max() <= BOX_MERGE_TOL and np.abs(a[1] - b[1]).max() <= BOX_MERGE_TOL
                        for a, b in zip(last[2], boxes))):
            last[1] = k
            last[2] = [(np.minimum(a[0], b[0]), np.maximum(a[1], b[1])) for a, b in zip(last[2], boxes)]
        else:
            runs.append([k, k, boxes])
    c = np.zeros(2)
    out = []
    for k0, k1, boxes in runs:
        t0, t1 = float(tau[k0]), float(tau[k1 + 1])
        out += [SpacetimeSlab(f"box{k0}_{i}", k0, t0, t1, _key_box_rows(lo, hi, 0.0, t0, t1), c, c)
                for i, (lo, hi) in enumerate(boxes)]
    return out


DUMMY_BOX =(np.array([0.2, 19.6]), np.array([0.4, 19.8]))  # top-left corner of the frozen_robot* field, off every path


def _dummy_split_slabs(s: int, tau: np.ndarray) -> List[SpacetimeSlab]:
    """One tiny, static box per interval k >= s: forces the planner's per-interval partition without blocking."""
    c = np.zeros(2)
    return [SpacetimeSlab(f"dummy{k}", k, float(tau[k]), float(tau[k + 1]),
                          _key_box_rows(*DUMMY_BOX, 0.0, float(tau[k]), float(tau[k + 1])), c, c)
            for k in range(s, len(tau) - 1)]


def _slabs_from_snapshot(snap, s: int, tau: np.ndarray):
    """The obstacle and key slabs `run_closed_loop` handed to the planner at step s (same order and content as
    `RunningObstacleCertificate.slabs` / `RunningKeyCertificate.slabs`)."""
    c = np.zeros(2)
    obstacle = [SpacetimeSlab(f"run{k}_{i}", k, float(tau[k]), float(tau[k + 1]), poly, c, c)
                for k in sorted(snap.obstacle) if k >= s for i, poly in enumerate(snap.obstacle[k])]
    keys = [SpacetimeSlab(f"key{step}_{k}", k, float(tau[k]), float(tau[k + 1]), poly, c, c)
            for step, k, poly in snap.key_pieces if k >= s]
    return obstacle, keys


def _key_door(task) -> Dict[int, int]:
    """door index of every key agent (one key per door here, as in the loop)."""
    return {a: r.door for a, r in enumerate(task.agent_roles) if r.kind == "key"}


def _check_plan(task, snap, plan, s: int) -> Dict:
    t = np.linspace(plan.times[0], plan.times[-1], 4000)
    p = np.stack([np.interp(t, plan.times, plan.positions[:, d]) for d in range(2)], axis=1)
    xyt = np.column_stack([p, t])
    hit = np.zeros(len(t), dtype=bool)
    for k, polys in snap.obstacle.items():
        if k >= s:
            for poly in polys:
                hit |= pt.contains(poly, xyt, tol=-1e-6)  # strictly inside
    cert = RunningKeyCertificate(pieces=[x for x in snap.key_pieces if x[1] >= s])
    return dict(
        through_key=bool(detect_unlock(task, cert, plan, float(plan.times[0]), float(plan.times[-1]))),
        inside_obstacle=bool(hit.any()),
        end=[float(v) for v in plan.positions[-1]],
        end_dist_to_goal=float(np.hypot(*(plan.positions[-1] - task.goal))),
        path_length=float(np.sum(np.hypot(*np.diff(plan.positions, axis=0).T))),
    )


def main(argv: List[str] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--example", required=True)
    parser.add_argument("--scene", type=int, required=True)
    parser.add_argument("--step", type=int, required=True)
    parser.add_argument("--variant", choices=sorted(VARIANTS), action="append",
                        help="repeatable; default: all, one after the other (on the cluster prefer one per job)")
    parser.add_argument("--set", action="append", dest="overrides", metavar="NAME=VALUE",
                        help="the same example overrides the run used (if any)")
    parser.add_argument("--goal", type=float, nargs=2, default=None, metavar=("X", "Y"),
                        help="diagnostic: plan to another goal (e.g. one in the start room) instead of the task's")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--list", action="store_true", help="only print the saved problem, no solve")
    args = parser.parse_args(argv)

    ex = get_example(args.example, **parse_overrides(args.overrides))
    task = ex.task
    out_dir = args.out or OUTPUT_ROOT / ex.name
    pkl = out_dir / "scenes" / f"scene_{args.scene:02d}.pkl"
    with open(pkl, "rb") as fh:
        saved = pickle.load(fh)
    res = saved["closed"]
    snaps = {sn.s: sn for sn in res.snapshots}
    if args.step not in snaps:
        raise SystemExit(f"{pkl}: no snapshot for step {args.step} (have {sorted(snaps)})")
    snap, s = snaps[args.step], args.step
    tau = task.tau
    tau_s = float(tau[s])
    obstacle, keys = _slabs_from_snapshot(snap, s, tau)
    n_doors = len(task.door_boxes)
    key_doors = _key_door(task)
    if len(set(key_doors.values())) > 1:
        raise SystemExit("replay of several key/door pairs is not supported (the snapshot merges their key pieces)")
    door = next(iter(key_doors.values()), 0)
    print(f"[replay] {ex.name} scene {args.scene} step {s} (tau={tau_s:g}, horizon {task.T - tau_s:g} s): "
          f"robot at {np.round(snap.robot_pos, 3).tolist()}, classes {snap.classified_modes}, "
          f"status in the run: {snap.status}, doors open {snap.unlocked_doors}", flush=True)
    print(f"[replay] {len(obstacle)} obstacle slab(s), {len(keys)} key slab(s); planner kwargs of the run: "
          f"{ {k: v for k, v in task.planner_kwargs.items() if 'round' in k} }", flush=True)
    if args.list:
        return

    replay_dir = out_dir / "replay"
    replay_dir.mkdir(parents=True, exist_ok=True)
    goal_tag = ""
    if args.goal is not None:
        task = dataclasses.replace(task, goal=np.asarray(args.goal, dtype=float))
        goal_tag = f"_goal_{args.goal[0]:g}_{args.goal[1]:g}"
        print(f"[replay] goal moved to {args.goal}", flush=True)
    for name in args.variant or list(VARIANTS):
        v = VARIANTS[name]
        overrides = v.get("kw", {})
        kwargs = dict(task.planner_kwargs)
        kwargs.update(overrides)
        task_v = dataclasses.replace(task, walls=[]) if v.get("no_walls") else task
        unlocked = [True] * n_doors if v.get("door_open") else list(snap.unlocked_doors)
        obstacle_v = [] if v.get("no_rover") else obstacle
        if v.get("rover_box"):
            obstacle_v = _box_slabs(snap, s, tau)
            print(f"[replay] rover as boxes: {len(obstacle)} pieces -> {len(obstacle_v)} box slab(s), time cut at "
                  f"{sorted({sl.t_start for sl in obstacle_v} | {sl.t_end for sl in obstacle_v})}", flush=True)
        if v.get("split"):
            obstacle_v = obstacle_v + _dummy_split_slabs(s, tau)
        simplified = [w for w, on in (("door open", v.get("door_open")), ("no rover", v.get("no_rover")),
                                      ("no walls", v.get("no_walls")), ("1 s time split", v.get("split")),
                                      ("rover as merged boxes", v.get("rover_box"))) if on]
        print(f"\n[replay] === variant {name}: {overrides or 'planner as in the run'}"
              f"{' + ' + ', '.join(simplified) if simplified else ''}", flush=True)
        t0 = time.time()
        plan = _solve_step(task_v, AugmentedGCSPlanner(**kwargs), tau_s, np.asarray(snap.robot_pos, float),
                           obstacle_v, {door: keys} if n_doors else {}, unlocked)
        secs = time.time() - t0
        row = dict(example=ex.name, scene=args.scene, step=s, variant=name, overrides=repr(overrides),
                   simplified=simplified, goal=[float(g) for g in task.goal], found=plan is not None,
                   seconds=round(secs, 1))
        stem = replay_dir / f"scene_{args.scene:02d}_step_{s}_{name}{goal_tag}"
        if plan is not None:
            row.update(_check_plan(task, snap, plan, s))
            np.savez(stem.with_suffix(".npz"), times=plan.times, positions=plan.positions)
        with open(stem.with_suffix(".json"), "w") as fh:
            json.dump(row, fh, indent=1)
        summary = "FOUND" if plan is not None else "no path"
        if plan is not None:
            summary += (f" (through key: {row['through_key']}, inside obstacle: {row['inside_obstacle']}, "
                        f"ends {row['end_dist_to_goal']:.2f} from goal, length {row['path_length']:.1f})")
        print(f"[replay] RESULT variant={name}: {summary}, {secs:.0f} s", flush=True)


if __name__ == "__main__":
    main()
