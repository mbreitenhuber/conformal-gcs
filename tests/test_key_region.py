"""Tests of the key erosion (`conformal_gcs.conformal.key_region`, (5.28)-(5.29)). Need the full environment
(`conformal_region_designer`)."""
from __future__ import annotations

import numpy as np

from conformal_gcs import geometry
from conformal_gcs.config import Mode, ScenarioConfig
from conformal_gcs.conformal.calibration import CalibratedShape
from conformal_gcs.conformal.key_region import eroded_box, erode_key_union_forward_only

_UNIT_SQUARE_VERTICES = np.array([[1.0, 1.0], [1.0, -1.0], [-1.0, 1.0], [-1.0, -1.0]])


def test_eroded_box_collapses_to_a_point_at_the_circumradius():
    # at rho = the square's L-infinity half-width, D collapses to the square's center
    lower, upper = eroded_box(_UNIT_SQUARE_VERTICES, rho=1.0)
    np.testing.assert_allclose(lower, [0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(upper, [0.0, 0.0], atol=1e-12)


def test_eroded_box_grows_outward_past_the_circumradius():
    lower, upper = eroded_box(_UNIT_SQUARE_VERTICES, rho=2.0)
    np.testing.assert_allclose(lower, [-1.0, -1.0])
    np.testing.assert_allclose(upper, [1.0, 1.0])


def test_eroded_box_is_empty_below_the_circumradius():
    lower, upper = eroded_box(_UNIT_SQUARE_VERTICES, rho=0.5)
    assert np.all(lower > upper)  # rho too small: no x guarantees a hit anywhere


def _residual_square_shape(half_width: float) -> CalibratedShape:
    """Axis-aligned residual-space square, like `calibration.simplify_shape` with `n_facets=4`."""
    A = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
    b = np.full(4, half_width)
    return CalibratedShape(timestep_index=0, A=A, b=b, interior_point=np.zeros(2))


def _key_scenario(n_future_coarse: int) -> ScenarioConfig:
    return ScenarioConfig(
        field_bounds=(0.0, 20.0, 0.0, 20.0), start=np.zeros(2), goal=np.zeros(2),
        obstacle_vertices_local=np.zeros((1, 2)), obstacle_initial_position=np.array([5.0, 5.0]),
        obstacle_initial_heading=0.0, modes=[Mode("static", 0.0)],
        speed=0.0, heading_noise_std=0.0, speed_noise_std=0.0,
        dt_coarse=5.0, n_future_coarse=n_future_coarse, fine_substeps=1,
    )


def _box_at(slab, t):
    A2, b2 = geometry.slice_hrep_at_t(slab.constraints, t)
    verts = geometry.polytope_vertices(A2, b2, 0.5 * (slab.center_start + slab.center_end))
    return verts.min(axis=0), verts.max(axis=0)


def test_erode_key_union_forward_only_shrinks_at_the_speed_bound():
    # Calibrated square of half-width 1 at tau_1 = 5 around (5, 5); rho = 3, L = 0.2: the eroded box starts with
    # half-width 2 and loses L per second on every side, until tau_2 = 10 (half-width 1 there).
    scenario = _key_scenario(n_future_coarse=2)
    mean = np.array([[5.0, 5.0], [5.0, 5.0]])
    slabs = erode_key_union_forward_only(
        scenario, mean, {0: {"static": _residual_square_shape(1.0)}}, rho=3.0, L=0.2, include_bridging=False,
    )
    assert len(slabs) == 1
    slab = slabs[0]
    assert slab.t_start == 5.0 and slab.t_end == 10.0
    for t, half in ((5.0, 2.0), (7.5, 1.5), (10.0, 1.0)):
        lower, upper = _box_at(slab, t)
        np.testing.assert_allclose(lower, [5.0 - half] * 2, atol=1e-9)
        np.testing.assert_allclose(upper, [5.0 + half] * 2, atol=1e-9)


def test_erode_key_union_forward_only_bridging_and_cut_off_where_empty():
    # Bridging on [0, 5]: known start (5, 5), rho = 1, L = 0.4 -> half-width 1 - 0.4 t, empty after t = 2.5, so the
    # slab is cut off there. The calibrated interval (half-width 1 = rho) is empty at once and is dropped.
    scenario = _key_scenario(n_future_coarse=2)
    mean = np.array([[5.0, 5.0], [5.0, 5.0]])
    slabs = erode_key_union_forward_only(
        scenario, mean, {0: {"static": _residual_square_shape(1.0)}}, rho=1.0, L=0.4, include_bridging=True,
    )
    assert len(slabs) == 1
    bridge = slabs[0]
    assert bridge.interval_index == -1 and bridge.t_start == 0.0
    np.testing.assert_allclose(bridge.t_end, 2.5)
    lower, upper = _box_at(bridge, 1.0)
    np.testing.assert_allclose(lower, [4.4, 4.4], atol=1e-9)
    np.testing.assert_allclose(upper, [5.6, 5.6], atol=1e-9)
