"""The two-sided `[0, tau_1]` slab (`spacetime_obstacle.build_bridging_slab`) must contain the obstacle body for
every heading it can turn to, not only the known start heading: its forward rows grow from the known start
POSITION at the speed bound and are dilated by the circumradius, like the forward-only slab."""
from __future__ import annotations

import numpy as np

from conformal_gcs.conformal.calibration import CalibratedShape
from conformal_gcs.conformal.spacetime_obstacle import build_bridging_slab, build_slab_forward_only, point_anchor_shape

# A long, thin body (circumradius 2): its footprint at the start heading is far smaller than the disc it sweeps
# when it turns, so a slab built from the start-heading footprint would miss a turned body.
BODY = np.array([[2.0, 0.0], [-2.0, 0.0], [-2.0, 0.2], [2.0, 0.2]])
RHO = float(np.max(np.linalg.norm(BODY, axis=1)))
DIRS = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]])


def _inside(constraints: np.ndarray, x: np.ndarray, t: float, tol: float = 1e-9) -> bool:
    return bool(np.all(constraints[:, :2] @ x + constraints[:, 2] * t <= constraints[:, 3] + tol))


def _slab(L: float = 1.0, t_end: float = 1.0):
    x0 = np.array([5.0, 5.0])
    # A wide calibrated shape at tau_1, so the backward rows are slack and only the forward rows are tested.
    shape0 = CalibratedShape(timestep_index=0, A=DIRS, b=np.full(4, 50.0), interior_point=np.zeros(2))
    L_vec = np.full(4, L)
    return build_bridging_slab("m", shape0, x0, x0, t_end, L_vec, L_vec, RHO), x0, L, t_end


def test_bridging_slab_contains_the_body_at_every_heading():
    slab, x0, L, t_end = _slab()
    rng = np.random.default_rng(0)
    for t in np.linspace(0.0, t_end, 6):
        for _ in range(200):
            heading = rng.uniform(-np.pi, np.pi)
            c, s = np.cos(heading), np.sin(heading)
            step = rng.normal(size=2)
            centroid = x0 + L * t * rng.uniform() * step / np.linalg.norm(step)
            for v in BODY:
                corner = centroid + np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])
                assert _inside(slab.constraints, corner, t), (t, heading, corner)


def test_bridging_slab_forward_rows_match_the_forward_only_first_interval():
    slab, x0, L, t_end = _slab()
    fwd = build_slab_forward_only("m", -1, point_anchor_shape(DIRS), x0, x0, 0.0, t_end, np.full(4, L), RHO)
    # build_slab emits (forward, backward) per direction; the forward ones are the even rows.
    np.testing.assert_allclose(slab.constraints[0:8:2], fwd.constraints[:4])
