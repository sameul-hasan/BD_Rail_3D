"""Rigid transforms, OpenLABEL cuboids and pinhole projection."""

from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np

# Corner ordering: bottom face (z-) counter-clockwise starting at (+x,+y), then top face.
_CORNER_SIGNS = np.array([
    [+1, +1, -1], [-1, +1, -1], [-1, -1, -1], [+1, -1, -1],
    [+1, +1, +1], [-1, +1, +1], [-1, -1, +1], [+1, -1, +1],
], dtype=np.float64)

CUBOID_EDGES: Tuple[Tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
)


def matrix4x4(vals: Sequence[float]) -> np.ndarray:
    """OpenLABEL row-major 16-vector -> 4x4 matrix."""
    return np.asarray(vals, dtype=np.float64).reshape(4, 4)


def invert(T: np.ndarray) -> np.ndarray:
    R, t = T[:3, :3], T[:3, 3]
    Ti = np.eye(4)
    Ti[:3, :3] = R.T
    Ti[:3, 3] = -R.T @ t
    return Ti


def transform_points(T: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Apply a 4x4 rigid transform to (N, 3) points."""
    pts = np.asarray(pts, dtype=np.float64)
    return pts @ T[:3, :3].T + T[:3, 3]


def euler_to_R(rx: float, ry: float, rz: float) -> np.ndarray:
    """Rotation matrix R = Rz(rz) @ Ry(ry) @ Rx(rx) (OpenLABEL/VCD ZYX convention)."""
    cx, sx = np.cos(rx), np.sin(rx)
    cy, sy = np.cos(ry), np.sin(ry)
    cz, sz = np.cos(rz), np.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def cuboid_pose(val: Sequence[float]) -> np.ndarray:
    """4x4 pose (box -> parent CS) of an OpenLABEL cuboid ``[x,y,z,rx,ry,rz,sx,sy,sz]``."""
    v = np.asarray(val, dtype=np.float64)
    T = np.eye(4)
    T[:3, :3] = euler_to_R(*v[3:6])
    T[:3, 3] = v[:3]
    return T


def cuboid_corners(val: Sequence[float]) -> np.ndarray:
    """(8, 3) corners of an OpenLABEL 9-DoF cuboid (center + Euler + size)."""
    v = np.asarray(val, dtype=np.float64)
    local = _CORNER_SIGNS * (v[6:9] / 2.0)
    return transform_points(cuboid_pose(v), local)


def points_in_cuboid(pts: np.ndarray, val: Sequence[float], margin: float = 0.0) -> np.ndarray:
    """Boolean mask of points (N, 3) inside the cuboid (optionally enlarged by ``margin``)."""
    v = np.asarray(val, dtype=np.float64)
    R = euler_to_R(*v[3:6])
    local = (np.asarray(pts, dtype=np.float64) - v[:3]) @ R
    return np.all(np.abs(local) <= v[6:9] / 2.0 + margin, axis=1)


def project_points(pts_cam: np.ndarray, K: np.ndarray, min_depth: float = 0.1) -> Tuple[np.ndarray, np.ndarray]:
    """Project (N, 3) camera-frame points (z forward) with a 3x3 or 3x4 camera matrix.

    Returns ``(uv, valid)`` where ``valid`` marks points in front of the camera.
    """
    pts_cam = np.asarray(pts_cam, dtype=np.float64)
    K3 = np.asarray(K, dtype=np.float64)[:3, :3]
    z = pts_cam[:, 2]
    valid = z > min_depth
    proj = pts_cam @ K3.T
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = proj[:, :2] / z[:, None]
    uv[~valid] = np.nan
    return uv, valid


def densify_polyline(poly: np.ndarray, step: float = 1.0) -> np.ndarray:
    """Resample a polyline so consecutive points are at most ``step`` apart."""
    poly = np.asarray(poly, dtype=np.float64)
    if len(poly) < 2:
        return poly
    out = [poly[0]]
    for a, b in zip(poly[:-1], poly[1:]):
        n = max(1, int(np.ceil(np.linalg.norm(b - a) / step)))
        t = np.linspace(0, 1, n + 1)[1:, None]
        out.extend(a + (b - a) * t)
    return np.asarray(out)


def yaw_from_matrix(T: np.ndarray) -> float:
    return float(np.arctan2(T[1, 0], T[0, 0]))

