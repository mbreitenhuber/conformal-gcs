"""Recursive planning with running certificates (Algorithm 2, Sec. 6.4), with the open loop as the special case.

`run_closed_loop(task, calib, scene, ...)` executes the algorithm in one realised scene; the planner only sees the
history up to the current anchor. The open loop is the same engine with a calibration for `n_replan = 1`.

Agents (`TaskSpec.roles`): an obstacle is avoided via the running outer certificate (intersection over steps), a key
must be passed through via the running inner certificate (union over steps) to open its door. The calibration is one
`ClosedLoopCalibration` per agent with one shared quantile (`JointCalibration`).

The planner starts at t = 0, so replanning at tau_s shifts the clock (`t' = t - tau_s`, horizon `T - tau_s`) and the
returned plan is shifted back. The number of locked doors selects `plan`, `plan_key_door` or `plan_two_key_door`.

Execution is exact (Assumption 6.4.1); after reaching the goal the robot stays there. A solution of `P_s` replaces the
previous plan only if its cost on `[tau_s, T]` is strictly lower. If `P_s` is not solved: (1) keep the previous plan
(feasible by Lemma 6.3.3, so only rounding failed); (2) without a previous plan and with `allow_deferred_start`, wait in
place if that is safe (Sec. 6.5, `_safe_to_wait`); (3) otherwise stop with `status = "infeasible"`.
"""
from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..conformal.key_region import KEY_MARGIN
from ..conformal.spacetime_obstacle import SpacetimeSlab, fixed_box_slab
from ..planning.gcs_backend import AugmentedGCSPlanner, PlannedTrajectory
from . import polytopes as pt
from .calibration_cl import ClosedLoopCalibration
from .certificates import (
    RunningKeyCertificate,
    RunningObstacleCertificate,
    key_step_pieces,
    obstacle_step_tubes,
)


@dataclass
class AgentRole:
    """What one uncontrolled agent means for the mission."""

    kind: str  # "obstacle" | "key"
    rho: float  # obstacle: disk radius; key: L_inf half-width of the pickup zone
    v_max: float  # rate bound L_fwd of the agent
    door: Optional[int] = None  # key: index into `TaskSpec.door_boxes` of the door this key opens
    name: str = ""

    def rho_inner(self, key_margin: float) -> float:
        return self.rho - key_margin if self.kind == "key" else self.rho


@dataclass
class TaskSpec:
    """A mission without the agents' dynamics, built by the examples. One-agent tasks use `kind` "avoid"/"key_door",
    `rho`, `v_max`, `door`; tasks with several agents set `roles`, `doors` and `kind = "multi"`."""

    name: str
    kind: str  # "avoid", "key_door" or "multi"
    field_bounds: Tuple[float, float, float, float]
    robot_start: np.ndarray
    goal: np.ndarray
    dt: float  # coarse spacing; tau_k = k * dt
    n_anchor: int  # N; horizon T = N * dt
    v_max: float  # rate bound L_fwd of the agent (one-agent tasks)
    rho: float  # obstacle radius (avoid) / key footprint half-width in L_inf (key_door) (one-agent tasks)
    planner_kwargs: dict
    walls: List[Tuple[np.ndarray, np.ndarray]] = field(default_factory=list)  # certain boxes, always avoided
    door: Optional[Tuple[np.ndarray, np.ndarray]] = None  # certain box, avoided until the key is certified
    goal_tol: float = 5e-2
    # The planned path grazes the key region within solver tolerance, so the inner certificate is built `key_margin`
    # smaller than the pickup zone and pickups are detected with the slack `unlock_tol` < key_margin.
    key_margin: float = KEY_MARGIN  # shared with the open loop, see key_region.KEY_MARGIN
    roles: List[AgentRole] = field(default_factory=list)
    doors: List[Tuple[np.ndarray, np.ndarray]] = field(default_factory=list)

    @property
    def agent_roles(self) -> List[AgentRole]:
        if self.roles:
            return self.roles
        if self.kind == "avoid":
            return [AgentRole("obstacle", self.rho, self.v_max)]
        return [AgentRole("key", self.rho, self.v_max, door=0)]

    @property
    def door_boxes(self) -> List[Tuple[np.ndarray, np.ndarray]]:
        if self.doors:
            return self.doors
        return [self.door] if self.door is not None else []

    @property
    def rho_inner(self) -> float:
        """Half-width (L_inf) used to build the inner key certificate (one-agent tasks)."""
        return self.rho - self.key_margin if self.kind == "key_door" else self.rho

    @property
    def unlock_tol(self) -> float:
        return 0.75 * self.key_margin

    @property
    def T(self) -> float:
        return self.n_anchor * self.dt

    @property
    def tau(self) -> np.ndarray:
        return self.dt * np.arange(self.n_anchor + 1)


@dataclass
class StepLog:
    s: int
    t: float
    status: str  # replanned | kept_previous (new plan not better) | fallback_previous (P_s unsolved) | waiting | infeasible
    solve_seconds: float
    n_obstacle_polys: int
    obstacle_occupancy: float  # fraction of (field x [0, T]) inside the running outer certificate
    n_key_pieces: int
    classified_mode: int  # first agent's class (all agents' classes: `classified_modes`)
    unlocked: bool  # every door open
    key_occupancy: float = 0.0  # fraction of (field x [0, T]) inside the running inner (key) certificate
    classified_modes: List[int] = field(default_factory=list)


@dataclass
class StepSnapshot:
    """Everything the planner faced at replanning step `s` (for figures and videos; no planning needed to redraw)."""

    s: int
    t: float
    status: str
    unlocked: bool  # layer the planner used at this step (every door open)
    classified_mode: int
    robot_pos: np.ndarray
    obstacle: Dict[int, List[np.ndarray]]  # running outer certificate after the update at s, per interval (all obstacles)
    key_pieces: List[Tuple[int, int, np.ndarray]]  # running inner certificate after the update at s (all keys)
    plan_times: Optional[np.ndarray]  # the plan being followed after this step (absolute time), None if none
    plan_positions: Optional[np.ndarray]
    classified_modes: List[int] = field(default_factory=list)
    unlocked_doors: List[bool] = field(default_factory=list)


@dataclass
class RunResult:
    task: str
    mode: str  # "open" or "closed"
    returned: bool  # P_first_feasible was feasible at some step (the event "planner returns a trajectory")
    first_feasible_step: Optional[int]
    reached_goal: bool
    arrival_time: float
    path_length: float
    collision: bool
    min_clearance: float
    door_violation: bool
    key_time_true: float  # time the robot truly was within rho_key (L_inf) of the (first) key, inf if never
    violation: bool  # returned and not (reached_goal and not collision and not door_violation)
    steps: List[StepLog]
    times: np.ndarray
    positions: np.ndarray
    running_obstacle: Dict[int, List[np.ndarray]] = field(default_factory=dict)  # final running certificate
    first_obstacle: Dict[int, List[np.ndarray]] = field(default_factory=dict)  # step-0 certificate
    key_pieces: List[Tuple[int, int, np.ndarray]] = field(default_factory=list)
    snapshots: List[StepSnapshot] = field(default_factory=list)  # one per replanning step that was reached
    key_times_true: List[float] = field(default_factory=list)  # per AGENT: pickup time (inf: never / not a key)


# ----------------------------------------------------------------------------- planning at one step
def _shift_slab(slab: SpacetimeSlab, shift: float) -> Optional[SpacetimeSlab]:
    if slab.t_end <= shift + 1e-12:
        return None
    return SpacetimeSlab(
        slab.mode, slab.interval_index, max(slab.t_start - shift, 0.0), slab.t_end - shift,
        pt.shift_time(slab.constraints, shift), slab.center_start, slab.center_end,
    )


def _problem_key(
    task: TaskSpec, tau_s: float, start_xy: np.ndarray, obstacle_slabs: Sequence[SpacetimeSlab],
    key_slabs_by_door: Dict[int, Sequence[SpacetimeSlab]], unlocked_doors: Sequence[bool],
) -> str:
    """Content hash of one planning problem (the planner is deterministic, so equal problems have equal answers)."""
    h = hashlib.sha1(repr((task.name, float(tau_s), tuple(bool(u) for u in unlocked_doors), task.T)).encode())
    h.update(np.ascontiguousarray(start_xy, dtype=float).tobytes())
    groups = [(b"o", obstacle_slabs)] + [(f"k{d}".encode(), key_slabs_by_door[d]) for d in sorted(key_slabs_by_door)]
    for tag, slabs in groups:
        h.update(tag)
        for s in slabs:
            h.update(repr((s.interval_index, float(s.t_start), float(s.t_end))).encode())
            h.update(np.ascontiguousarray(s.constraints, dtype=float).tobytes())
    return h.hexdigest()


def plan_step(
    task: TaskSpec, planner: AugmentedGCSPlanner, tau_s: float, start_xy: np.ndarray,
    obstacle_slabs: Sequence[SpacetimeSlab], key_slabs: Sequence[SpacetimeSlab], unlocked: bool,
    cache: Optional[dict] = None,
) -> Optional[PlannedTrajectory]:
    """One-door version of `plan_step_doors` (the single key's regions, its door open or not)."""
    doors = task.door_boxes
    return plan_step_doors(
        task, planner, tau_s, start_xy, obstacle_slabs, {0: list(key_slabs)} if doors else {},
        [bool(unlocked)] * len(doors), cache,
    )


def plan_step_doors(
    task: TaskSpec, planner: AugmentedGCSPlanner, tau_s: float, start_xy: np.ndarray,
    obstacle_slabs: Sequence[SpacetimeSlab], key_slabs_by_door: Dict[int, Sequence[SpacetimeSlab]],
    unlocked_doors: Sequence[bool], cache: Optional[dict] = None,
) -> Optional[PlannedTrajectory]:
    """Solves P_s on the shifted clock; returns the plan in absolute time, or None. With `cache`, identical problems
    (e.g. step 0, which is the same in every scene) are solved once."""
    key = None
    if cache is not None:
        key = _problem_key(task, tau_s, start_xy, obstacle_slabs, key_slabs_by_door, unlocked_doors)
        if key in cache:
            return cache[key]
    plan = _solve_step(task, planner, tau_s, start_xy, obstacle_slabs, key_slabs_by_door, unlocked_doors)
    if cache is not None:
        cache[key] = plan
    return plan


def _solve_step(
    task: TaskSpec, planner: AugmentedGCSPlanner, tau_s: float, start_xy: np.ndarray,
    obstacle_slabs: Sequence[SpacetimeSlab], key_slabs_by_door: Dict[int, Sequence[SpacetimeSlab]],
    unlocked_doors: Sequence[bool],
) -> Optional[PlannedTrajectory]:
    H = task.T - tau_s
    if H <= 1e-9:
        return None
    walls = [fixed_box_slab("wall", lo, hi, H) for lo, hi in task.walls]
    moving = [s2 for s2 in (_shift_slab(s, tau_s) for s in obstacle_slabs) if s2 is not None]
    boxes = task.door_boxes
    locked = [d for d in range(len(boxes)) if not unlocked_doors[d]]

    def keys_of(d: int) -> List[SpacetimeSlab]:
        return [s2 for s2 in (_shift_slab(s, tau_s) for s in key_slabs_by_door.get(d, [])) if s2 is not None]

    try:
        if not locked:
            plan = planner.plan(start_xy, task.goal, task.field_bounds, walls + moving, H)
        elif len(locked) == 1:
            d = locked[0]
            door = fixed_box_slab("door", boxes[d][0], boxes[d][1], H)
            plan = planner.plan_key_door(
                start_xy, task.goal, task.field_bounds, walls + moving, door, t_horizon=H, key_regions=keys_of(d),
            )
        elif len(locked) == 2:
            da, db = locked
            plan = planner.plan_two_key_door(
                start_xy, task.goal, task.field_bounds, walls + moving,
                fixed_box_slab("door_1", boxes[da][0], boxes[da][1], H),
                fixed_box_slab("door_2", boxes[db][0], boxes[db][1], H), keys_of(da), keys_of(db), H,
            )
        else:
            raise NotImplementedError("at most two locked doors are supported")
    except NotImplementedError:
        raise
    except Exception as exc:  # the planner signals "nothing feasible" with RuntimeError; keep others visible
        print(f"      [recursive] P_s unsolved at tau={tau_s:.2f}: {type(exc).__name__}: {str(exc)[:140]}", flush=True)
        return None
    return PlannedTrajectory(times=np.asarray(plan.times) + tau_s, positions=np.asarray(plan.positions))


def _position_on_plan(plan: PlannedTrajectory, times: np.ndarray) -> np.ndarray:
    """Plan positions at `times`; before the plan starts: its first point, after it ends: its last (stay at goal)."""
    return np.stack([np.interp(times, plan.times, plan.positions[:, d]) for d in range(2)], axis=1)


def detect_unlock(
    task: TaskSpec, key_cert: RunningKeyCertificate, plan: PlannedTrajectory, t0: float, t1: float,
    resolution: float = 2e-3,
) -> bool:
    """Did the executed plan pass through the running inner key certificate during `[t0, t1]`? Tested on a dense grid
    (`resolution`), since the path only grazes the key region."""
    if not key_cert.pieces or t1 <= t0:
        return False
    t = np.linspace(t0, t1, int(np.ceil((t1 - t0) / resolution)) + 1)
    p = _position_on_plan(plan, t)
    return bool(np.any(key_cert.contains(np.column_stack([p, t]), tol=task.unlock_tol)))


def plan_cost(task: TaskSpec, plan: PlannedTrajectory, t0: float) -> float:
    """Cost of `plan` on `[t0, T]` as minimised in the fixed-time setting: `path_length_weight * length +
    time_cost_weight * (t_a - t0)`, length on a dense grid. Infinite if the plan never reaches the goal."""
    if getattr(plan, "is_placeholder", False):
        return float("inf")
    t = np.linspace(t0, task.T, max(int(np.ceil((task.T - t0) / EVAL_RESOLUTION)), 1) + 1)
    p = _position_on_plan(plan, t)
    at_goal = np.linalg.norm(p - task.goal[None, :], axis=1) <= task.goal_tol
    if not at_goal.any():
        return float("inf")
    i = int(np.argmax(at_goal))
    length = float(np.sum(np.linalg.norm(np.diff(p[: i + 1], axis=0), axis=1)))
    kw = task.planner_kwargs
    return kw.get("path_length_weight", 1.0) * length + kw.get("time_cost_weight", 1.0) * (float(t[i]) - t0)


def _wait_plan(pos: np.ndarray, t0: float, t1: float) -> PlannedTrajectory:
    return PlannedTrajectory(times=np.array([t0, t1]), positions=np.stack([pos, pos]), is_placeholder=True)


def _merge_intervals(certs: Sequence[RunningObstacleCertificate]) -> Dict[int, List[np.ndarray]]:
    out: Dict[int, List[np.ndarray]] = {}
    for c in certs:
        for k, v in c.intervals.items():
            out.setdefault(k, []).extend(p.copy() for p in v)
    return out


def _union_occupancy(certs: Sequence, grid: np.ndarray) -> float:
    if not certs or not grid.shape[0]:
        return 0.0
    hit = np.zeros(grid.shape[0], dtype=bool)
    for c in certs:
        if getattr(c, "pieces", True) or getattr(c, "intervals", None):
            hit |= c.contains(grid)
    return float(np.mean(hit))


# ----------------------------------------------------------------------------- the algorithm
def run_closed_loop(
    task: TaskSpec, calib, fine: np.ndarray, substeps: int, planner: AugmentedGCSPlanner,
    mode: str = "closed", allow_deferred_start: bool = False, verbose: bool = True,
    plan_cache: Optional[dict] = None,
) -> RunResult:
    """Executes against one scene. `fine` holds the agents' true trajectories, (n_fine + 1, 2) or (n_agents,
    n_fine + 1, 2); `calib` is a `ClosedLoopCalibration` or `JointCalibration`. `plan_cache` is shared across scenes."""
    calibs: List[ClosedLoopCalibration] = list(calib.agents) if hasattr(calib, "agents") else [calib]
    fines = [np.asarray(fine)] if np.ndim(fine) == 2 else [np.asarray(f) for f in fine]
    roles = task.agent_roles
    A = len(roles)
    if not (len(calibs) == len(fines) == A):
        raise ValueError(f"{A} agent role(s), {len(calibs)} calibration(s), {len(fines)} trajectory(ies)")

    tau = task.tau
    dt_f = task.dt / substeps
    t_fine = dt_f * np.arange(fines[0].shape[0])
    coarses = [f[::substeps] for f in fines]
    R = calibs[0].n_replan
    grid = occupancy_grid(task)
    obs_ids = [a for a in range(A) if roles[a].kind == "obstacle"]
    key_ids = [a for a in range(A) if roles[a].kind == "key"]
    n_doors = len(task.door_boxes)
    obstacle_certs = {a: RunningObstacleCertificate() for a in obs_ids}
    key_certs = {a: RunningKeyCertificate() for a in key_ids}
    unlocked_doors = [False] * n_doors
    first_obstacle: Dict[int, List[np.ndarray]] = {}

    exe_t: List[np.ndarray] = []  # executed path on the agents' fine grid (figures, `RunResult.times/positions`)
    exe_p: List[np.ndarray] = []
    dense_t: List[np.ndarray] = []  # the same path on the dense evaluation grid (`EVAL_RESOLUTION`, `_evaluate`)
    dense_p: List[np.ndarray] = []
    steps: List[StepLog] = []
    snapshots: List[StepSnapshot] = []
    current: Optional[PlannedTrajectory] = None
    first_feasible: Optional[int] = None
    pos = np.asarray(task.robot_start, dtype=float)

    for s in range(R):
        t0 = time.time()
        tau_s = float(tau[s])
        classes: List[int] = []
        for a in range(A):
            hist = coarses[a][: s + 1]
            pred = calibs[a].predictor.predict(hist, s)
            classes.append(calibs[a].predictor.classify(hist, s))
            if roles[a].kind == "obstacle":
                obstacle_certs[a].update(
                    obstacle_step_tubes(calibs[a], s, hist[s], pred, tau, roles[a].v_max, roles[a].rho))
            else:
                key_certs[a].update(
                    s, key_step_pieces(calibs[a], s, hist[s], pred, tau, roles[a].v_max, roles[a].rho_inner(task.key_margin)))
        if s == 0:
            first_obstacle = _merge_intervals(list(obstacle_certs.values()))
        obstacle_slabs = [sl for a in obs_ids for sl in obstacle_certs[a].slabs(s, tau)]
        key_slabs_by_door: Dict[int, List[SpacetimeSlab]] = {}
        for a in key_ids:
            key_slabs_by_door.setdefault(roles[a].door, []).extend(key_certs[a].slabs(s, tau))

        new_plan = plan_step_doors(task, planner, tau_s, pos, obstacle_slabs, key_slabs_by_door, unlocked_doors,
                                   cache=plan_cache)
        if new_plan is not None and current is not None and (
                plan_cost(task, new_plan, tau_s) >= plan_cost(task, current, tau_s) - 1e-9):
            # P_s solved, but the rest of the previous plan (feasible, Lemma 6.3.3) is at least as good:
            # keep it, so the cost never increases (Prop. 6.4.3)
            status = "kept_previous"
        elif new_plan is not None:
            current, status = new_plan, "replanned"
            first_feasible = s if first_feasible is None else first_feasible
        elif current is not None:
            status = "fallback_previous"
        elif allow_deferred_start and _safe_to_wait(
                task, list(obstacle_certs.values()), pos, tau_s, float(tau[min(s + 1, task.n_anchor)]),
                unlocked_doors):
            current, status = _wait_plan(pos, tau_s, task.T), "waiting"
        else:
            status = "infeasible"

        merged_obstacle = _merge_intervals(list(obstacle_certs.values()))
        merged_keys = [p for a in key_ids for p in key_certs[a].pieces]
        all_open = bool(n_doors) and all(unlocked_doors)
        steps.append(StepLog(
            s=s, t=tau_s, status=status, solve_seconds=time.time() - t0,
            n_obstacle_polys=sum(len(v) for v in merged_obstacle.values()),
            obstacle_occupancy=_union_occupancy(list(obstacle_certs.values()), grid),
            n_key_pieces=len(merged_keys), classified_mode=classes[0], unlocked=all_open,
            key_occupancy=_union_occupancy(list(key_certs.values()), grid), classified_modes=list(classes),
        ))
        snapshots.append(StepSnapshot(
            s=s, t=tau_s, status=status, unlocked=all_open, classified_mode=classes[0], robot_pos=pos.copy(),
            obstacle=merged_obstacle, key_pieces=list(merged_keys),
            plan_times=None if current is None else np.array(current.times, dtype=float),
            plan_positions=None if current is None else np.array(current.positions, dtype=float),
            classified_modes=list(classes), unlocked_doors=list(unlocked_doors),
        ))
        if verbose:
            print(f"    [{mode}] s={s} tau={tau_s:.2f}: {status} (class {classes}, "
                  f"{steps[-1].n_obstacle_polys} obstacle polys, {steps[-1].n_key_pieces} key pieces, "
                  f"doors open={unlocked_doors}, {steps[-1].solve_seconds:.1f}s)", flush=True)
        if status == "infeasible":
            break

        # execute [tau_s, tau_{s+1}] (the last replanning step executes the rest of the horizon)
        t_end = task.T if s == R - 1 else float(tau[s + 1])
        sel = (t_fine >= tau_s - 1e-9) & (t_fine <= t_end + 1e-9)
        seg_t = t_fine[sel]
        seg_p = _position_on_plan(current, seg_t)
        seg_p[0] = pos  # exact continuity with where the robot actually is
        exe_t.append(seg_t)
        exe_p.append(seg_p)
        d_t, d_p = _dense_segment(current, pos, tau_s, t_end)
        dense_t.append(d_t)
        dense_p.append(d_p)
        pos = seg_p[-1]
        for a in key_ids:
            d = roles[a].door
            if not unlocked_doors[d]:
                unlocked_doors[d] = detect_unlock(task, key_certs[a], current, tau_s, t_end)

    returned = first_feasible is not None
    times, positions = _join_segments(exe_t, exe_p, task.robot_start)
    eval_times, eval_positions = _join_segments(dense_t, dense_p, task.robot_start)

    res = _evaluate(task, mode, eval_times, eval_positions, t_fine, fines, returned, first_feasible, steps)
    res.times, res.positions = times, positions  # figures keep the fine-grid path
    res.running_obstacle = _merge_intervals(list(obstacle_certs.values()))
    res.first_obstacle = first_obstacle
    res.key_pieces = [p for a in key_ids for p in key_certs[a].pieces]
    res.snapshots = snapshots
    return res


def occupancy_grid(task: TaskSpec, n_xy: int = 28, per_second: int = 6) -> np.ndarray:
    """(x, y, t) sample points covering the field over the horizon, for `RunningObstacleCertificate.occupancy`."""
    x0, x1, y0, y1 = task.field_bounds
    gx, gy = np.meshgrid(np.linspace(x0, x1, n_xy), np.linspace(y0, y1, n_xy), indexing="ij")
    gt = np.linspace(0.0, task.T, max(int(task.T * per_second), 2))
    xy = np.column_stack([gx.ravel(), gy.ravel()])
    return np.column_stack([np.repeat(xy, gt.size, axis=0), np.tile(gt, xy.shape[0])])


def _safe_to_wait(
    task: TaskSpec, certs: Sequence[RunningObstacleCertificate], pos: np.ndarray, t0: float, t1: float,
    unlocked_doors: Optional[Sequence[bool]] = None,
) -> bool:
    """Waiting rule (6.15): staying at `pos` on `[t0, t1]` is safe iff at every time `pos` lies outside every running
    outer certificate (exact per polytope), every locked door and every wall. Boxes are open, certificates closed."""
    pos = np.asarray(pos, dtype=float)
    for cert in certs:
        for k, polys in cert.intervals.items():
            if float(task.tau[k + 1]) < t0 or float(task.tau[k]) > t1:
                continue  # interval k does not overlap the waiting interval
            if any(pt.times_at_point(poly, pos, t0, t1) is not None for poly in polys):
                return False
    boxes = list(task.walls)
    unlocked = list(unlocked_doors) if unlocked_doors is not None else [False] * len(task.door_boxes)
    boxes += [box for box, is_open in zip(task.door_boxes, unlocked) if not is_open]
    for lo, hi in boxes:
        if bool(np.all((pos > np.asarray(lo) + 1e-9) & (pos < np.asarray(hi) - 1e-9))):
            return False
    return True


# ----------------------------------------------------------------------------- evaluation against the truth
# Grid step (s) for evaluating the executed path: straight chords on the 0.1 s fine grid cut the corner where the path
# grazes a key region and missed pickups.
EVAL_RESOLUTION = 2e-3


def _dense_segment(plan: PlannedTrajectory, pos: np.ndarray, t0: float, t1: float) -> Tuple[np.ndarray, np.ndarray]:
    """The executed path on `[t0, t1]` on the evaluation grid, starting exactly at the robot's position `pos`."""
    t = np.linspace(t0, t1, max(int(np.ceil((t1 - t0) / EVAL_RESOLUTION)), 1) + 1)
    p = _position_on_plan(plan, t)
    p[0] = pos
    return t, p


def _join_segments(seg_t: Sequence[np.ndarray], seg_p: Sequence[np.ndarray], start: np.ndarray):
    """Concatenate executed segments in time order; a segment boundary appears once (the earlier segment's sample)."""
    if not seg_t:
        return np.array([0.0]), np.asarray(start, dtype=float)[None, :]
    times = np.concatenate(seg_t)
    positions = np.vstack(seg_p)
    order = np.argsort(times, kind="stable")
    times, positions = times[order], positions[order]
    keep = np.concatenate([[True], np.diff(times) > 1e-12])
    return times[keep], positions[keep]


def _evaluate(
    task: TaskSpec, mode: str, times: np.ndarray, positions: np.ndarray, t_fine: np.ndarray,
    agent_fines: Sequence[np.ndarray], returned: bool, first_feasible: Optional[int], steps: List[StepLog],
) -> RunResult:
    """Metrics of the executed path `(times, positions)` -- sampled at `EVAL_RESOLUTION`, see there -- against the
    agents' true motion (fine grid, linearly interpolated)."""
    roles = task.agent_roles
    t_eval = np.linspace(0.0, task.T, int(np.ceil(task.T / EVAL_RESOLUTION)) + 1)
    robot = np.stack([np.interp(t_eval, times, positions[:, d]) for d in range(2)], axis=1)
    reach = np.linalg.norm(robot - task.goal[None, :], axis=1) <= task.goal_tol
    reached = bool(reach.any()) and times[-1] >= 0.0 and returned
    i_arr = int(np.argmax(reach)) if reach.any() else len(t_eval) - 1
    arrival = float(t_eval[i_arr]) if reach.any() else float("inf")
    upto = slice(0, i_arr + 1)
    path_length = float(np.sum(np.linalg.norm(np.diff(robot[upto], axis=0), axis=1)))

    collision, clearance = False, float("inf")
    door_violation = False
    key_times = [float("inf")] * len(roles)
    boxes = task.door_boxes
    for a, (role, af) in enumerate(zip(roles, agent_fines)):
        agent = np.stack([np.interp(t_eval, t_fine, af[:, d]) for d in range(2)], axis=1)
        if role.kind == "obstacle":
            # the WHOLE horizon [0, T], not just up to the first arrival: with the fixed final time the robot stands on
            # the goal until T, and an agent that drives over it during that wait is a collision like any other
            dist = np.linalg.norm(robot - agent, axis=1)
            clr = float(dist.min()) - role.rho
            clearance = min(clearance, clr)
            collision = collision or bool(clr < -1e-9)
        else:
            near = np.max(np.abs(robot - agent), axis=1) <= role.rho
            key_times[a] = float(t_eval[int(np.argmax(near))]) if near.any() else float("inf")
            lo, hi = boxes[role.door]
            in_door = np.all((robot > lo + 1e-9) & (robot < hi - 1e-9), axis=1)
            door_violation = door_violation or bool(np.any(in_door & (t_eval < key_times[a])))
    key_time = next((key_times[a] for a in range(len(roles)) if roles[a].kind == "key"), float("inf"))
    violation = bool(returned and (not reached or collision or door_violation))
    res = RunResult(
        task=task.name, mode=mode, returned=returned, first_feasible_step=first_feasible, reached_goal=reached,
        arrival_time=arrival, path_length=path_length, collision=collision, min_clearance=clearance,
        door_violation=door_violation, key_time_true=key_time, violation=violation, steps=steps,
        times=times, positions=positions,
    )
    res.key_times_true = key_times
    return res
