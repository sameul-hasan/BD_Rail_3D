import numpy as np

from sosdar24 import geometry as g


def test_euler_identity_and_yaw():
    np.testing.assert_allclose(g.euler_to_R(0, 0, 0), np.eye(3))
    R = g.euler_to_R(0, 0, np.pi / 2)
    np.testing.assert_allclose(R @ [1, 0, 0], [0, 1, 0], atol=1e-12)


def test_invert_and_transform():
    T = np.eye(4)
    T[:3, :3] = g.euler_to_R(0.1, -0.2, 0.7)
    T[:3, 3] = [1, 2, 3]
    pts = np.random.default_rng(0).normal(size=(20, 3))
    back = g.transform_points(g.invert(T), g.transform_points(T, pts))
    np.testing.assert_allclose(back, pts, atol=1e-12)


def test_cuboid_corners_axis_aligned():
    c = g.cuboid_corners([10, 0, 1, 0, 0, 0, 4, 2, 2])
    assert c.shape == (8, 3)
    np.testing.assert_allclose(c.min(0), [8, -1, 0])
    np.testing.assert_allclose(c.max(0), [12, 1, 2])


def test_cuboid_corners_rotated():
    c = g.cuboid_corners([0, 0, 0, 0, 0, np.pi / 2, 4, 2, 2])
    np.testing.assert_allclose(c.max(0), [1, 2, 1], atol=1e-12)


def test_points_in_cuboid():
    val = [5, 5, 0, 0, 0, np.pi / 4, 2, 2, 2]
    # box rotated 45°: (5+1.5, 5) -> local (1.06, -1.06) is outside; (5+0.6, 5+0.6) -> local (0.85, 0) inside
    pts = np.array([[5, 5, 0], [5 + 1.5, 5, 0], [5 + 0.6, 5 + 0.6, 0], [5, 5, 1.5]])
    np.testing.assert_array_equal(g.points_in_cuboid(pts, val), [True, False, True, False])
    assert g.points_in_cuboid(pts[3:], val, margin=0.6)[0]


def test_projection_principal_point():
    K = np.array([[700, 0, 600, 0], [0, 700, 500, 0], [0, 0, 1, 0]], float)
    uv, valid = g.project_points(np.array([[0, 0, 10], [1, 0, 10], [0, 0, -1]]), K)
    np.testing.assert_allclose(uv[0], [600, 500])
    np.testing.assert_allclose(uv[1], [670, 500])
    assert valid.tolist() == [True, True, False]


def test_densify():
    d = g.densify_polyline(np.array([[0, 0, 0], [4, 0, 0]]), 1.0)
    assert len(d) == 5
    assert np.all(np.diff(d[:, 0]) <= 1.0 + 1e-9)
