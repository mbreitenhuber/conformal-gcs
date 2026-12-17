"""Scene simulator for one uncontrolled agent (obstacle or key carrier).

A point with bounded speed: straight along `heading0` until `t_branch`, then one of `modes`. Heading diffuses, speed is
noisy but clipped to `[0, speed_max]`, so the rate bound L_fwd = speed_max (Assumption 6.2.1) holds almost surely.
Fixed start pose; everything is a pure function of `(spec, n, seed)`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

# Waypoint following (see `BranchMode.waypoints`): the heading error of a path-following agent is an Ornstein-Uhlenbeck
# process with the same diffusion `heading_noise_std` as a free agent, pulled back to the path with this time constant.
PATH_TAU = 1.0  # s

Waypoints = Tuple[Tuple[float, float], ...]


@dataclass(frozen=True)
class BranchMode:
    """One branch taken at `t_branch`.

    Without `waypoints` the agent keeps its heading, turned by `heading_offset` (plus `turn_rate`) -- a straight line.
    With `waypoints` (world coordinates) it instead steers towards them one after the other at its own speed (so it can
    follow a corridor around corners; the heading offset and turn rate are then ignored), and after the last one it keeps
    going in the direction it had. `speed_factor` applies in both cases.
    """

    name: str
    heading_offset: float  # rad, applied instantaneously at t_branch
    turn_rate: float = 0.0  # rad/s, applied after t_branch
    speed_factor: float = 1.0  # multiplies the nominal speed (and its noise) after t_branch; 0 = the agent STOPS
    waypoints: Waypoints = ()  # path followed after t_branch instead of a straight line


@dataclass
class AgentSpec:
    start: np.ndarray  # (2,) position at t=0
    heading0: float  # rad
    speed: float  # nominal speed, units/s
    speed_noise_std: float  # per fine step, units/s
    speed_max: float  # hard clip == rate bound L_fwd
    heading_noise_std: float  # rad / sqrt(s): diffusion of the heading
    t_branch: float  # s
    modes: List[BranchMode] = field(default_factory=list)
    approach: Waypoints = ()  # path followed from t=0 until t_branch instead of the straight `heading0` (all branches share it)
    stop_bounds: Optional[Tuple[float, float, float, float]] = None  # (xmin, xmax, ymin, ymax): the agent stops at its last in-bounds position instead of leaving

    def has_paths(self) -> bool:
        return bool(self.approach) or any(m.waypoints for m in self.modes)


@dataclass
class RecordedAgentSpec(AgentSpec):
    """Agent whose scenes are recorded trajectories: `pools[seed]` is (n_pool, n_samples, 2) sampled every
    `sample_dt`; the first `n` rows are returned, interpolated to the fine grid. `speed_max` must bound the recorded
    speed. One mode."""

    pools: Dict[int, np.ndarray] = field(default_factory=dict)
    sample_dt: float = 1.0


@dataclass
class Scenes:
    fine: np.ndarray  # (n, n_fine + 1, 2)
    coarse: np.ndarray  # (n, n_anchor + 1, 2): anchors tau_0 = 0, ..., tau_N
    mode: np.ndarray  # (n,) int index into `modes`
    dt_coarse: float
    substeps: int

    @property
    def n(self) -> int:
        return self.fine.shape[0]

    def subset(self, idx) -> "Scenes":
        return Scenes(self.fine[idx], self.coarse[idx], self.mode[idx], self.dt_coarse, self.substeps)


def simulate_scenes(spec: AgentSpec, n: int, seed: int, n_anchor: int, dt_coarse: float, substeps: int) -> Scenes:
    """`n` independent realizations on `[0, n_anchor * dt_coarse]`, modes drawn uniformly."""
    if isinstance(spec, RecordedAgentSpec):
        return _recorded_scenes(spec, n, seed, n_anchor, dt_coarse, substeps)
    rng = np.random.default_rng(seed)
    n_fine = n_anchor * substeps
    dt = dt_coarse / substeps
    t_mid = (np.arange(n_fine) + 0.5) * dt  # time at which each fine step's heading is evaluated
    mode_idx = rng.integers(0, len(spec.modes), size=n)
    offsets = np.array([m.heading_offset for m in spec.modes])[mode_idx]
    rates = np.array([m.turn_rate for m in spec.modes])[mode_idx]
    after = t_mid[None, :] >= spec.t_branch
    hnoise = rng.normal(0.0, spec.heading_noise_std * np.sqrt(dt), size=(n, n_fine))
    hcum = np.cumsum(hnoise, axis=1)
    heading = (
        spec.heading0
        + np.where(after, offsets[:, None], 0.0)
        + rates[:, None] * np.clip(t_mid[None, :] - spec.t_branch, 0.0, None)
        + hcum
    )
    factor = np.where(after, np.array([m.speed_factor for m in spec.modes])[mode_idx][:, None], 1.0)
    speed = np.clip(
        spec.speed * factor + factor * rng.normal(0.0, spec.speed_noise_std, size=(n, n_fine)), 0.0, spec.speed_max,
    )
    if spec.has_paths():
        fine = _follow_paths(spec, mode_idx, offsets, rates, t_mid, dt, hnoise, hcum, speed)
    else:
        steps = np.stack([speed * np.cos(heading), speed * np.sin(heading)], axis=-1) * dt
        fine = np.concatenate([np.broadcast_to(spec.start, (n, 1, 2)), spec.start + np.cumsum(steps, axis=1)], axis=1)
    if spec.stop_bounds is not None:
        fine = _stop_at_bounds(fine, spec.stop_bounds)
    return Scenes(fine=fine, coarse=fine[:, ::substeps], mode=mode_idx, dt_coarse=dt_coarse, substeps=substeps)


def _recorded_scenes(spec: RecordedAgentSpec, n: int, seed: int, n_anchor: int, dt_coarse: float,
                     substeps: int) -> Scenes:
    if seed not in spec.pools:
        raise KeyError(f"recorded agent: no data pool for seed {seed} (pools: {sorted(spec.pools)})")
    pool = np.asarray(spec.pools[seed], dtype=float)
    if n > pool.shape[0]:
        raise ValueError(f"recorded agent: {n} scenes requested, pool for seed {seed} has {pool.shape[0]}")
    t_rec = spec.sample_dt * np.arange(pool.shape[1])
    t_fine = (dt_coarse / substeps) * np.arange(n_anchor * substeps + 1)
    if t_fine[-1] > t_rec[-1] + 1e-9:
        raise ValueError(f"recorded agent: horizon {t_fine[-1]} s exceeds the recording ({t_rec[-1]} s)")
    rows = pool[:n]
    fine = np.stack([np.stack([np.interp(t_fine, t_rec, r[:, d]) for d in range(2)], axis=1) for r in rows])
    return Scenes(fine=fine, coarse=fine[:, ::substeps], mode=np.zeros(n, dtype=int), dt_coarse=dt_coarse,
                  substeps=substeps)


def _stop_at_bounds(fine: np.ndarray, bounds: Tuple[float, float, float, float]) -> np.ndarray:
    """Freeze every trajectory at its last position inside `bounds` once it would leave them (rows that start outside are
    left alone). Without this a path follower keeps its final heading and drives far out of the field."""
    x0, x1, y0, y1 = bounds
    out = (fine[..., 0] < x0) | (fine[..., 0] > x1) | (fine[..., 1] < y0) | (fine[..., 1] > y1)
    first = np.argmax(out, axis=1)  # first out-of-bounds index (0 if none)
    leaves = out.any(axis=1) & (first > 0)
    if not leaves.any():
        return fine
    frozen = fine[np.arange(len(fine)), np.maximum(first - 1, 0)]  # (n, 2) last in-bounds position
    mask = leaves[:, None] & (np.arange(fine.shape[1])[None, :] >= first[:, None])
    return np.where(mask[..., None], frozen[:, None, :], fine)


def _pursue(pos: np.ndarray, k: np.ndarray, path: np.ndarray, hold: np.ndarray, tol: float):
    """Heading towards waypoint `k` of `path` for every row; `k` advances past waypoints that are within `tol`.
    A row that has passed the last waypoint keeps the heading `hold`. Returns `(heading, k)`."""
    n_wp = len(path)
    for _ in range(n_wp + 1):
        d = path[np.minimum(k, n_wp - 1)] - pos
        reached = (k < n_wp) & (np.hypot(d[:, 0], d[:, 1]) < tol)
        if not reached.any():
            break
        k = k + reached
    return np.where(k >= n_wp, hold, np.arctan2(d[:, 1], d[:, 0])), k


def _follow_paths(spec: AgentSpec, mode_idx, offsets, rates, t_mid, dt, hnoise, hcum, speed) -> np.ndarray:
    """Fine trajectories when the agent follows waypoints before (`approach`) and/or after (`BranchMode.waypoints`) the
    branching time. Same random draws as the straight-line model; scenes whose mode has no waypoints keep the straight-line
    law (from the heading they have at the branching time when there is an approach path)."""
    n, n_fine = speed.shape
    approach = np.asarray(spec.approach, dtype=float).reshape(-1, 2)
    paths = [np.asarray(m.waypoints, dtype=float).reshape(-1, 2) for m in spec.modes]
    tol = spec.speed_max * dt + 1e-9
    pos = np.tile(np.asarray(spec.start, dtype=float), (n, 1))
    fine = np.empty((n, n_fine + 1, 2))
    fine[:, 0] = pos
    desired_prev = np.full(n, float(spec.heading0))  # heading without the OU error, held after the last waypoint
    err = np.zeros(n)
    k = np.zeros(n, dtype=int)
    decay = 1.0 - dt / PATH_TAU
    i_sw, h_branch = None, None
    for i in range(n_fine):
        t = t_mid[i]
        is_after = t >= spec.t_branch
        if is_after and i_sw is None:
            i_sw, h_branch, k = i, desired_prev.copy(), np.zeros(n, dtype=int)
        err = err * decay + hnoise[:, i]
        if not is_after:
            if len(approach):
                desired, k = _pursue(pos, k, approach, desired_prev, tol)
                h = desired + err
            else:
                h = desired = spec.heading0 + hcum[:, i]
        else:
            if len(approach):
                h = desired = h_branch + offsets + rates * (t - spec.t_branch) + (hcum[:, i] - hcum[:, i_sw])
            else:
                h = desired = spec.heading0 + offsets + rates * (t - spec.t_branch) + hcum[:, i]
            for m, path in enumerate(paths):
                if len(path) == 0:
                    continue
                sel = mode_idx == m
                if not sel.any():
                    continue
                d_m, k[sel] = _pursue(pos[sel], k[sel], path, desired_prev[sel], tol)
                desired = np.where(sel, 0.0, desired)
                desired[sel] = d_m
                h = np.where(sel, 0.0, h)
                h[sel] = d_m + err[sel]
        step = speed[:, i] * dt
        pos = pos + np.stack([step * np.cos(h), step * np.sin(h)], axis=-1)
        fine[:, i + 1] = pos
        desired_prev = desired
    return fine
