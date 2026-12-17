"""Exact waiting rule of the deferred start (`loop._safe_to_wait`, `polytopes.times_at_point`)."""
import numpy as np

from conformal_gcs.recursive import polytopes as pt
from conformal_gcs.recursive.certificates import RunningObstacleCertificate
from conformal_gcs.recursive.loop import TaskSpec, _safe_to_wait


def _box_xyt(lo, hi, t0, t1):
    return np.array([
        [1.0, 0.0, 0.0, hi[0]], [-1.0, 0.0, 0.0, -lo[0]], [0.0, 1.0, 0.0, hi[1]], [0.0, -1.0, 0.0, -lo[1]],
        [0.0, 0.0, -1.0, -t0], [0.0, 0.0, 1.0, t1],
    ])


def _moving_box(x_at_0, speed, half, t0, t1):
    """A box of half-width `half` whose centre moves along x: x_c(t) = x_at_0 + speed * t (y in [-half, half])."""
    return np.array([
        [1.0, 0.0, -speed, x_at_0 + half], [-1.0, 0.0, speed, -(x_at_0 - half)],
        [0.0, 1.0, 0.0, half], [0.0, -1.0, 0.0, half],
        [0.0, 0.0, -1.0, -t0], [0.0, 0.0, 1.0, t1],
    ])


def _task(door=None):
    return TaskSpec(name="t", kind="avoid", field_bounds=(-20.0, 20.0, -20.0, 20.0), robot_start=np.zeros(2),
                    goal=np.array([10.0, 0.0]), dt=1.0, n_anchor=4, v_max=1.0, rho=0.5, planner_kwargs={}, door=door)


def test_times_at_point_static_and_moving():
    assert pt.times_at_point(_box_xyt((-1, -1), (1, 1), 0.0, 1.0), np.zeros(2), 0.0, 1.0) == (0.0, 1.0)
    assert pt.times_at_point(_box_xyt((2, 2), (3, 3), 0.0, 1.0), np.zeros(2), 0.0, 1.0) is None
    # centre passes x = 0 at t = 0.5: the point is covered for |0.5 - t| * 40 <= 0.05, i.e. t in [0.49875, 0.50125]
    lo, hi = pt.times_at_point(_moving_box(-20.0, 40.0, 0.05, 0.0, 1.0), np.zeros(2), 0.0, 1.0)
    assert np.isclose(lo, 0.49875) and np.isclose(hi, 0.50125)


def test_fast_obstacle_between_old_samples_blocks_waiting():
    """The old rule sampled 9 times (0, 1/8, ..., 1); this obstacle covers the spot only around t = 0.5 + 1/16."""
    cert = RunningObstacleCertificate()
    cert.intervals[0] = [_moving_box(-20.0 - 40.0 / 16.0, 40.0, 0.05, 0.0, 1.0)]
    ts = np.linspace(0.0, 1.0, 9)
    assert not np.any(cert.contains(np.column_stack([np.zeros((9, 2)), ts])))  # the sampled check misses it
    assert not _safe_to_wait(_task(), [cert], np.zeros(2), 0.0, 1.0)


def test_obstacle_elsewhere_or_later_is_safe():
    cert = RunningObstacleCertificate()
    cert.intervals[0] = [_box_xyt((5, 5), (6, 6), 0.0, 1.0)]
    cert.intervals[2] = [_box_xyt((-1, -1), (1, 1), 2.0, 3.0)]  # covers the spot, but only after the waiting interval
    assert _safe_to_wait(_task(), [cert], np.zeros(2), 0.0, 1.0)


def test_locked_door_blocks_waiting_unlocked_door_does_not():
    task = _task(door=(np.array([-1.0, -1.0]), np.array([1.0, 1.0])))
    assert not _safe_to_wait(task, [], np.zeros(2), 0.0, 1.0, unlocked_doors=[False])
    assert _safe_to_wait(task, [], np.zeros(2), 0.0, 1.0, unlocked_doors=[True])
    assert _safe_to_wait(task, [], np.array([1.0, 0.0]), 0.0, 1.0, unlocked_doors=[False])  # on the boundary: allowed
