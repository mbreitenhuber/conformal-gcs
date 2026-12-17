import numpy as np
import pytest

from conformal_gcs import geometry


def test_rotate_translate_identity():
    verts = np.array([[1.0, 0.0], [0.0, 1.0]])
    out = geometry.rotate_translate(verts, heading=0.0, position=np.array([2.0, 3.0]))
    np.testing.assert_allclose(out, verts + np.array([2.0, 3.0]))


def test_rotate_translate_90deg():
    verts = np.array([[1.0, 0.0]])
    out = geometry.rotate_translate(verts, heading=np.pi / 2, position=np.zeros(2))
    np.testing.assert_allclose(out, [[0.0, 1.0]], atol=1e-9)


def test_polytope_vertices_unit_square():
    A = np.array([[1, 0], [-1, 0], [0, 1], [0, -1]], dtype=float)
    b = np.array([1, 1, 1, 1], dtype=float)
    verts = geometry.polytope_vertices(A, b, interior_point=np.zeros(2))
    assert verts.shape[0] == 4
    for v in verts:
        assert abs(abs(v[0]) - 1) < 1e-6 or abs(abs(v[1]) - 1) < 1e-6


def test_minkowski_dilate_grows_spatial_offsets_only():
    # row 0: a real spatial face; row 1: a time-bound row (zero spatial part)
    constraints = np.array([[1.0, 0.0, 0.0, 1.0], [0.0, 0.0, 1.0, 5.0]])
    out = geometry.minkowski_dilate(constraints, rho=0.5)
    assert out[0, 3] == pytest.approx(1.5)
    assert out[1, 3] == pytest.approx(5.0)


def test_cross_section_2d_recovers_square():
    rows = [[1, 0, 0.0, 1], [-1, 0, 0.0, 1], [0, 1, 0.0, 1], [0, -1, 0.0, 1]]
    constraints = np.array(rows, dtype=float)
    verts = geometry.cross_section_2d(constraints, t=0.5, interior_point_xy=np.zeros(2))
    assert verts is not None
    assert verts.shape[0] == 4


def test_convex_hull_mesh3d_cube():
    pts = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], dtype=float)
    x, y, z, tri = geometry.convex_hull_mesh3d(pts)
    assert tri.shape[1] == 3
    assert tri.shape[0] >= 12


def test_obstacle_circumradius():
    """Circumradius is the largest vertex norm from the local origin (here 4.0), not the footprint's diameter; this is
    the radius the dilation (5.24) needs."""
    verts = np.array([[3.0, 0.0], [0.0, 4.0], [-1.0, -1.0]])
    assert geometry.obstacle_circumradius(verts) == pytest.approx(4.0)
