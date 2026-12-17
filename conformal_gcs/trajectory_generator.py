"""Synthetic obstacle centroid trajectories: noisy unicycle modes, forks and bounded-speed drift.

Calibration trajectories start from a jittered pose and are returned relative to their own start (position 0,
heading 0); `conformal.pipeline.place_interval_shapes_at_instance` places the result in the world. The test trajectory
uses the nominal pose in world coordinates. Trajectories are generated on the fine grid; the coarse grid is a
subsample.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from . import geometry
from .config import Mode, ScenarioConfig


@dataclass
class TrajectoryBatch:
    """Fine- and coarse-grid trajectories of one mode: `fine` (N, n_future_fine + 1, 2) including t = 0, `coarse`
    (N, n_future_coarse, 2) without it."""

    mode: Mode
    fine: np.ndarray
    coarse: np.ndarray


def _draw_speed(rng: np.random.Generator, scenario: ScenarioConfig) -> float:
    """Noisy speed of one fine step, clipped to `[0, scenario.speed_max]` if set (so `L_fwd = speed_max` holds)."""
    speed = scenario.speed + rng.normal(0.0, scenario.speed_noise_std)
    if scenario.speed_max is not None:
        speed = min(max(speed, 0.0), scenario.speed_max)
    return speed


def _simulate_one(
    rng: np.random.Generator, scenario: ScenarioConfig, mode: Mode, start_position: np.ndarray, start_heading: float,
) -> np.ndarray:
    """One fine-grid trajectory from the given start pose, (n_future_fine + 1, 2). Noise enters the turn rate and
    speed, so the spread grows by integration."""
    theta = start_heading
    pos = np.array(start_position, dtype=float)
    positions = [pos.copy()]
    for _ in range(scenario.n_future_fine):
        omega = mode.omega + rng.normal(0.0, scenario.heading_noise_std)
        speed = _draw_speed(rng, scenario)
        theta = theta + omega * scenario.dt_fine
        pos = pos + speed * scenario.dt_fine * np.array([np.cos(theta), np.sin(theta)])
        positions.append(pos.copy())
    return np.array(positions)


def _simulate_switching_with_heading(
    rng: np.random.Generator, scenario: ScenarioConfig, mode_sequence: List[Mode],
    start_position: np.ndarray, start_heading: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """One fine-grid trajectory whose turn rate follows `mode_sequence[k]` on coarse interval k (length
    `n_future_coarse`). Returns `(positions, headings)`, index 0 = t = 0."""
    if len(mode_sequence) != scenario.n_future_coarse:
        raise ValueError(
            f"mode_sequence must have length scenario.n_future_coarse "
            f"({scenario.n_future_coarse}), got {len(mode_sequence)}"
        )
    theta = start_heading
    pos = np.array(start_position, dtype=float)
    positions = [pos.copy()]
    headings = [theta]
    for i in range(scenario.n_future_fine):
        mode = mode_sequence[i // scenario.fine_substeps]
        omega = mode.omega + rng.normal(0.0, scenario.heading_noise_std)
        speed = _draw_speed(rng, scenario)
        theta = theta + omega * scenario.dt_fine
        pos = pos + speed * scenario.dt_fine * np.array([np.cos(theta), np.sin(theta)])
        positions.append(pos.copy())
        headings.append(theta)
    return np.array(positions), np.array(headings)


def _sample_instance_pose(rng: np.random.Generator, scenario: ScenarioConfig) -> Tuple[np.ndarray, float]:
    """Jittered (position, heading) of one calibration trajectory (std 0: the nominal pose)."""
    position = np.asarray(scenario.obstacle_initial_position, dtype=float) + rng.normal(
        0.0, scenario.start_position_jitter_std, size=2
    )
    heading = scenario.obstacle_initial_heading + rng.normal(0.0, scenario.start_heading_jitter_std)
    return position, heading


def generate_calibration_batches(
    scenario: ScenarioConfig, n_trajectories_per_mode: int, seed: int
) -> Dict[str, TrajectoryBatch]:
    """`n_trajectories_per_mode` trajectories per mode, each from a jittered pose, returned relative to its own
    start."""
    rng = np.random.default_rng(seed)
    batches: Dict[str, TrajectoryBatch] = {}
    for mode in scenario.modes:
        trajectories = []
        for _ in range(n_trajectories_per_mode):
            position, heading = _sample_instance_pose(rng, scenario)
            traj_world = _simulate_one(rng, scenario, mode, position, heading)
            trajectories.append(geometry.to_relative_frame(traj_world, heading, position))
        fine = np.array(trajectories)
        coarse = fine[:, scenario.fine_substeps :: scenario.fine_substeps, :]
        batches[mode.name] = TrajectoryBatch(mode=mode, fine=fine, coarse=coarse)
    return batches


def generate_fork_batches_from_start(
    scenario: ScenarioConfig, shared_mode: Mode, branch_modes: Dict[str, Mode],
    n_trajectories_per_branch: int, seed: int,
) -> Dict[str, TrajectoryBatch]:
    """Fork batches: `shared_mode` on the first coarse interval, then `branch_modes[name]`; relative to the start at
    t = 0, over the full horizon."""
    rng = np.random.default_rng(seed)
    batches: Dict[str, TrajectoryBatch] = {}
    for name, branch_mode in branch_modes.items():
        mode_sequence = [shared_mode] + [branch_mode] * (scenario.n_future_coarse - 1)
        trajectories = []
        for _ in range(n_trajectories_per_branch):
            position, heading = _sample_instance_pose(rng, scenario)
            positions_full, _headings_full = _simulate_switching_with_heading(
                rng, scenario, mode_sequence, position, heading,
            )
            trajectories.append(geometry.to_relative_frame(positions_full, heading, position))
        fine = np.array(trajectories)
        coarse = fine[:, scenario.fine_substeps :: scenario.fine_substeps, :]
        batches[name] = TrajectoryBatch(mode=branch_mode, fine=fine, coarse=coarse)
    return batches


def generate_test_trajectory(scenario: ScenarioConfig, mode_name: str, seed: int) -> TrajectoryBatch:
    """One held-out trajectory from the nominal pose, in world coordinates."""
    rng = np.random.default_rng(seed)
    mode = next(m for m in scenario.modes if m.name == mode_name)
    fine = _simulate_one(
        rng, scenario, mode, scenario.obstacle_initial_position, scenario.obstacle_initial_heading,
    )[None, ...]
    coarse = fine[:, scenario.fine_substeps :: scenario.fine_substeps, :]
    return TrajectoryBatch(mode=mode, fine=fine, coarse=coarse)


def generate_drifting_batches(
    scenario: ScenarioConfig,
    n_trajectories: int,
    max_drift_speed: float,
    seed: int,
) -> Dict[str, TrajectoryBatch]:
    """Trajectories that drift from a fixed position at a bounded speed: one constant velocity per trajectory,
    uniform on the disk of radius `max_drift_speed`, so `L_fwd = max_drift_speed` is an a-priori rate bound (5.16).
    Per-axis std `max_drift_speed / 2 * t`. One population (`scenario.modes[0]`), in the relative frame."""
    mode = scenario.modes[0]
    rng = np.random.default_rng(seed)

    angle = rng.uniform(0.0, 2.0 * np.pi, size=n_trajectories)
    # sqrt(u): uniform over the disk's area
    radius = max_drift_speed * np.sqrt(rng.uniform(0.0, 1.0, size=n_trajectories))
    velocity = np.stack([radius * np.cos(angle), radius * np.sin(angle)], axis=1)  # (N, 2)

    fine_times = scenario.dt_fine * np.arange(scenario.n_future_fine + 1)  # (n_future_fine + 1,)
    fine = velocity[:, None, :] * fine_times[None, :, None]
    coarse = fine[:, scenario.fine_substeps :: scenario.fine_substeps, :]
    return {mode.name: TrajectoryBatch(mode=mode, fine=fine, coarse=coarse)}


def split_calibration_sets(
    batches: Dict[str, TrajectoryBatch], cal_split_fraction: float, seed: int
) -> List[Dict[str, TrajectoryBatch]]:
    """Split each mode's batch into (Dcal,1, Dcal,2), shuffled, stratified by mode.

    Returns [dcal1_batches, dcal2_batches] with the same dict-of-TrajectoryBatch shape.
    """
    rng = np.random.default_rng(seed)
    dcal1: Dict[str, TrajectoryBatch] = {}
    dcal2: Dict[str, TrajectoryBatch] = {}
    for name, batch in batches.items():
        n = batch.fine.shape[0]
        idx = rng.permutation(n)
        n1 = int(round(n * cal_split_fraction))
        i1, i2 = idx[:n1], idx[n1:]
        dcal1[name] = TrajectoryBatch(batch.mode, batch.fine[i1], batch.coarse[i1])
        dcal2[name] = TrajectoryBatch(batch.mode, batch.fine[i2], batch.coarse[i2])
    return [dcal1, dcal2]


def stack_modes(batches: Dict[str, TrajectoryBatch]):
    """Concatenate all modes' coarse trajectories into one (N, T, 2) array plus
    a parallel array of mode-name labels, shape (N,)."""
    coarses = [b.coarse for b in batches.values()]
    labels = np.concatenate([[name] * b.coarse.shape[0] for name, b in batches.items()])
    return np.concatenate(coarses, axis=0), labels
