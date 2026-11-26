"""3D PBR mesh builders for BD-Rail24 v3.0 corridors, tracks, props, and obstacles.

All corridor meshes are built in ``odom`` coordinates (where ego sensor height
is ``z_odom = 1.70 m``) with per-tile unshared UVs strictly inside ``[0.01, 0.99]``
so Open3D Filament's ``CLAMP_TO_EDGE`` texture sampler tiles cleanly without
smearing.

All obstacle meshes are built in local obstacle coordinates fitting strictly
within ``[-sx/2..+sx/2, -sy/2..+sy/2, -sz/2..+sz/2]``.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import open3d as o3d

from .bd_catalog import track_center_world

EGO_Z = 1.70

# Semantic tag constants (matching SOSDaR24 & tags.py)
TAG_UNLABELED = 0
TAG_SIDEWALK = 2
TAG_BUILDING = 3
TAG_FENCE = 5
TAG_POLE = 6
TAG_SIGN = 8
TAG_VEGETATION = 9
TAG_WATER = 23
TAG_BRIDGE = 26
TAG_GUARD_RAIL = 28
TAG_BALLAST = 30
TAG_FASTENING = 31
TAG_RAIL = 32
TAG_SLEEPER = 33


def _merge_meshes(meshes: Sequence[o3d.geometry.TriangleMesh]) -> o3d.geometry.TriangleMesh:
    """Fast vectorized mesh merge preserving vertices, triangles, vertex_colors, and triangle_uvs."""
    valid = [m for m in meshes if len(m.triangles) > 0]
    if not valid:
        return o3d.geometry.TriangleMesh()
    if len(valid) == 1:
        return valid[0]

    verts_list, tris_list, cols_list, uvs_list = [], [], [], []
    has_colors = all(m.has_vertex_colors() for m in valid)
    has_uvs = all(m.has_triangle_uvs() for m in valid)
    v_offset = 0
    for m in valid:
        v = np.asarray(m.vertices)
        t = np.asarray(m.triangles) + v_offset
        verts_list.append(v)
        tris_list.append(t)
        if has_colors:
            cols_list.append(np.asarray(m.vertex_colors))
        if has_uvs:
            uvs_list.append(np.asarray(m.triangle_uvs))
        v_offset += len(v)

    out = o3d.geometry.TriangleMesh()
    out.vertices = o3d.utility.Vector3dVector(np.vstack(verts_list))
    out.triangles = o3d.utility.Vector3iVector(np.vstack(tris_list))
    if has_colors:
        out.vertex_colors = o3d.utility.Vector3dVector(np.vstack(cols_list))
    if has_uvs:
        out.triangle_uvs = o3d.utility.Vector2dVector(np.vstack(uvs_list))
    out.compute_vertex_normals()
    return out


def _box_part(
    sx: float,
    sy: float,
    sz: float,
    center: Tuple[float, float, float],
    color: Tuple[float, float, float],
    rot_xyz: Tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> o3d.geometry.TriangleMesh:
    m = o3d.geometry.TriangleMesh.create_box(max(1e-3, sx), max(1e-3, sy), max(1e-3, sz))
    m.translate([-sx / 2.0, -sy / 2.0, -sz / 2.0])
    if any(abs(a) > 1e-6 for a in rot_xyz):
        R = m.get_rotation_matrix_from_xyz(rot_xyz)
        m.rotate(R, center=(0.0, 0.0, 0.0))
    m.translate(center)
    m.paint_uniform_color(color)
    return m


def _cyl_part(
    radius: float,
    height: float,
    center: Tuple[float, float, float],
    color: Tuple[float, float, float],
    rot_xyz: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    resolution: int = 12,
) -> o3d.geometry.TriangleMesh:
    m = o3d.geometry.TriangleMesh.create_cylinder(radius=max(1e-3, radius), height=max(1e-3, height), resolution=resolution)
    if any(abs(a) > 1e-6 for a in rot_xyz):
        R = m.get_rotation_matrix_from_xyz(rot_xyz)
        m.rotate(R, center=(0.0, 0.0, 0.0))
    m.translate(center)
    m.paint_uniform_color(color)
    return m


def _sphere_part(
    radius: float,
    center: Tuple[float, float, float],
    color: Tuple[float, float, float],
    scale_xyz: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    resolution: int = 10,
) -> o3d.geometry.TriangleMesh:
    m = o3d.geometry.TriangleMesh.create_sphere(radius=max(1e-3, radius), resolution=resolution)
    v = np.asarray(m.vertices) * np.asarray(scale_xyz)
    m.vertices = o3d.utility.Vector3dVector(v)
    m.translate(center)
    m.paint_uniform_color(color)
    return m


def _uv_box(
    sx: float,
    sy: float,
    sz: float,
    center: Tuple[float, float, float],
    yaw: float = 0.0,
) -> o3d.geometry.TriangleMesh:
    """Create a 24-vertex box with per-face [0.02, 0.98] UVs (immune to CLAMP_TO_EDGE)."""
    hx, hy, hz = sx / 2.0, sy / 2.0, sz / 2.0
    # 6 faces x 4 vertices (outward CCW)
    faces = [
        # +Z top
        [[-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz]],
        # -Z bottom
        [[-hx, hy, -hz], [hx, hy, -hz], [hx, -hy, -hz], [-hx, -hy, -hz]],
        # -X front
        [[-hx, hy, -hz], [-hx, -hy, -hz], [-hx, -hy, hz], [-hx, hy, hz]],
        # +X back
        [[hx, -hy, -hz], [hx, hy, -hz], [hx, hy, hz], [hx, -hy, hz]],
        # +Y left
        [[hx, hy, -hz], [-hx, hy, -hz], [-hx, hy, hz], [hx, hy, hz]],
        # -Y right
        [[-hx, -hy, -hz], [hx, -hy, -hz], [hx, -hy, hz], [-hx, -hy, hz]],
    ]
    verts = np.asarray(faces, dtype=np.float64).reshape(-1, 3)
    if abs(yaw) > 1e-6:
        c, s = np.cos(yaw), np.sin(yaw)
        x_rot = verts[:, 0] * c - verts[:, 1] * s
        y_rot = verts[:, 0] * s + verts[:, 1] * c
        verts[:, 0], verts[:, 1] = x_rot, y_rot
    verts += np.asarray(center, dtype=np.float64)

    tris = []
    uvs = []
    # Wall faces: bottom vertices get v=0.02 (image bottom), top vertices get v=0.98 (image top)
    face_uv_top = np.array([[0.02, 0.98], [0.98, 0.98], [0.98, 0.02], [0.02, 0.02]], dtype=np.float64)
    face_uv_wall = np.array([[0.02, 0.02], [0.98, 0.02], [0.98, 0.98], [0.02, 0.98]], dtype=np.float64)
    for fi in range(6):
        b = fi * 4
        tris.append([b, b + 1, b + 2])
        tris.append([b, b + 2, b + 3])
        f_uv = face_uv_top if fi < 2 else face_uv_wall
        uvs.extend([f_uv[0], f_uv[1], f_uv[2], f_uv[0], f_uv[2], f_uv[3]])

    m = o3d.geometry.TriangleMesh()
    m.vertices = o3d.utility.Vector3dVector(verts)
    m.triangles = o3d.utility.Vector3iVector(np.asarray(tris, dtype=np.int32))
    m.triangle_uvs = o3d.utility.Vector2dVector(np.asarray(uvs, dtype=np.float64))
    m.compute_vertex_normals()
    return m


def build_tiled_ribbon(
    s_vals: np.ndarray,
    curvature: float,
    profile: Sequence[Tuple[float, float, float]],
    z_base: float = EGO_Z,
    color: Optional[Tuple[float, float, float]] = None,
) -> o3d.geometry.TriangleMesh:
    """Extrude a cross-section [(lat, z_ego, v_norm), ...] along ``s_vals`` with per-quad UVs in [0.01, 0.99]."""
    n_s = len(s_vals)
    n_p = len(profile)
    if n_s < 2 or n_p < 2:
        return o3d.geometry.TriangleMesh()

    wx, wy, wyaw = track_center_world(s_vals, curvature)
    nx, ny = -np.sin(wyaw), np.cos(wyaw)

    lats = np.array([p[0] for p in profile], dtype=np.float64)
    zs = np.array([z_base + p[1] for p in profile], dtype=np.float64)
    vs = np.array([np.clip(p[2], 0.01, 0.99) for p in profile], dtype=np.float64)

    # Grid of points: (n_s, n_p, 3)
    px = wx[:, None] + nx[:, None] * lats[None, :]
    py = wy[:, None] + ny[:, None] * lats[None, :]
    pz = np.broadcast_to(zs[None, :], (n_s, n_p))
    grid = np.stack([px, py, pz], axis=-1)

    # Unshared quads so each longitudinal tile maps u in [0.01, 0.99] cleanly without CLAMP_TO_EDGE
    p00 = grid[:-1, :-1]  # (n_s-1, n_p-1, 3)
    p10 = grid[1:, :-1]
    p11 = grid[1:, 1:]
    p01 = grid[:-1, 1:]
    n_q = (n_s - 1) * (n_p - 1)

    verts = np.stack([p00, p01, p11, p10], axis=2).reshape(n_q * 4, 3)
    base = np.arange(n_q, dtype=np.int32) * 4
    t1 = np.stack([base, base + 1, base + 2], axis=1)
    t2 = np.stack([base, base + 2, base + 3], axis=1)
    tris = np.vstack([t1, t2])  # (2*n_q, 3)

    v0 = np.broadcast_to(vs[:-1][None, :], (n_s - 1, n_p - 1)).ravel()
    v1 = np.broadcast_to(vs[1:][None, :], (n_s - 1, n_p - 1)).ravel()
    uv_t1 = np.stack([
        np.column_stack([np.full(n_q, 0.01), v0]),
        np.column_stack([np.full(n_q, 0.01), v1]),
        np.column_stack([np.full(n_q, 0.99), v1]),
    ], axis=1).reshape(-1, 2)
    uv_t2 = np.stack([
        np.column_stack([np.full(n_q, 0.01), v0]),
        np.column_stack([np.full(n_q, 0.99), v1]),
        np.column_stack([np.full(n_q, 0.99), v0]),
    ], axis=1).reshape(-1, 2)
    uvs = np.vstack([uv_t1, uv_t2])

    m = o3d.geometry.TriangleMesh()
    m.vertices = o3d.utility.Vector3dVector(verts)
    m.triangles = o3d.utility.Vector3iVector(tris)
    m.triangle_uvs = o3d.utility.Vector2dVector(uvs)
    if color is not None:
        m.paint_uniform_color(color)
    m.compute_vertex_normals()
    return m


def build_skydome(weather: str = "clear_day", center_xy: Tuple[float, float] = (90.0, 0.0), radius: float = 420.0) -> o3d.geometry.TriangleMesh:
    """Inverted sky hemisphere with equirectangular UVs (v=0 zenith, v=1 horizon)."""
    n_az, n_el = 48, 18
    az = np.linspace(0.0, 2.0 * np.pi, n_az + 1)
    el = np.linspace(np.pi / 2.0, -0.05, n_el + 1)
    aa, ee = np.meshgrid(az, el, indexing="xy")  # (n_el+1, n_az+1)
    xs = center_xy[0] + radius * np.cos(ee) * np.cos(aa)
    ys = center_xy[1] + radius * np.cos(ee) * np.sin(aa)
    zs = EGO_Z + radius * np.sin(ee)

    verts = np.stack([xs, ys, zs], axis=-1).reshape(-1, 3)
    uu = (aa / (2.0 * np.pi)).ravel()
    # Open3D UV convention: v=1 is row 0 (zenith), v=0 is row H-1 (horizon)
    vv = np.clip(ee / (np.pi / 2.0), 0.01, 0.99).ravel()

    tris, uvs = [], []
    cols = n_az + 1
    for r in range(n_el):
        for c in range(n_az):
            i00 = r * cols + c
            i01 = i00 + 1
            i10 = i00 + cols
            i11 = i10 + 1
            # Inward facing triangles
            tris.append([i00, i01, i11])
            uvs.extend([[uu[i00], vv[i00]], [uu[i01], vv[i01]], [uu[i11], vv[i11]]])
            tris.append([i00, i11, i10])
            uvs.extend([[uu[i00], vv[i00]], [uu[i11], vv[i11]], [uu[i10], vv[i10]]])

    m = o3d.geometry.TriangleMesh()
    m.vertices = o3d.utility.Vector3dVector(verts)
    m.triangles = o3d.utility.Vector3iVector(np.asarray(tris, dtype=np.int32))
    m.triangle_uvs = o3d.utility.Vector2dVector(np.asarray(uvs, dtype=np.float64))
    return m


def _make_tree_mesh(center: Tuple[float, float, float], height: float, seed: int) -> o3d.geometry.TriangleMesh:
    """Multi-branch 3D tree with irregular organic foliage clusters matching SOSDaR24."""
    rng = np.random.default_rng(seed)
    parts: List[o3d.geometry.TriangleMesh] = []
    trunk_h = height * 0.56
    parts.append(_cyl_part(0.11, trunk_h, (0, 0, trunk_h / 2.0), (0.30, 0.21, 0.14), resolution=7))
    # 8 varied organic foliage puffs (olive/forest/moss greens) instead of smooth spheres
    for k in range(8):
        ang = k * (2.0 * np.pi / 8.0) + rng.uniform(-0.35, 0.35)
        rad = rng.uniform(0.35, 1.05) * (height / 3.4)
        bx = rad * np.cos(ang)
        by = rad * np.sin(ang)
        bz = trunk_h + rng.uniform(0.05, height * 0.42)
        g = rng.uniform(0.30, 0.44)
        col = (g * rng.uniform(0.55, 0.72), g, g * rng.uniform(0.34, 0.48))
        parts.append(_sphere_part(rng.uniform(0.45, 0.78), (bx, by, bz), col, scale_xyz=(1.15, 0.95, 0.80), resolution=5))
    parts.append(_sphere_part(0.76 * (height / 3.4), (0.0, 0.0, height * 0.86), (0.20, 0.36, 0.16), scale_xyz=(1.05, 1.0, 0.85), resolution=5))
    tree = _merge_meshes(parts)
    tree.translate(center)
    return tree


def _build_terrain_mesh(
    curvature: float,
    env: str,
    s_min: float = -12.0,
    s_max: float = 250.0,
) -> o3d.geometry.TriangleMesh:
    """Continuous 3D rolling grassy terrain & hills carved well below track, walkways & siding."""
    s_vals = np.linspace(s_min, s_max, 56)
    lat_vals = np.array([-90, -60, -38, -22, -11.5, -8.8, -4.2, 4.2, 8.8, 11.5, 22, 38, 60, 90], dtype=np.float64)
    wx, wy, wyaw = track_center_world(s_vals, curvature)
    nx, ny = -np.sin(wyaw), np.cos(wyaw)

    n_s, n_l = len(s_vals), len(lat_vals)
    px = wx[:, None] + nx[:, None] * lat_vals[None, :]
    py = wy[:, None] + ny[:, None] * lat_vals[None, :]

    # Height profile: carved well below walkways/siding (|lat| <= 9.0 m -> -1.92 m), hills outside |lat| > 11.5 m
    abs_l = np.abs(lat_vals)[None, :]
    ss = s_vals[:, None]
    hills = (
        np.maximum(0.0, (abs_l - 11.0) / 28.0) ** 1.25
        * (3.4 + 2.5 * np.sin(ss * 0.045 + np.sign(lat_vals)[None, :] * 1.1) + 1.8 * np.cos(ss * 0.085))
    )
    far_peaks = np.maximum(0.0, (abs_l - 34.0) / 42.0) * (11.0 + 6.5 * np.sin(ss * 0.032 + 0.7))
    if env == "floodplain":
        z_local = np.where(abs_l <= 9.2, -1.92, -2.42) + 0.16 * hills
    else:
        z_local = np.where(abs_l <= 9.2, -1.92, -1.72 + hills + far_peaks)

    grid = np.stack([px, py, EGO_Z + z_local], axis=-1)
    p00 = grid[:-1, :-1]
    p10 = grid[1:, :-1]
    p11 = grid[1:, 1:]
    p01 = grid[:-1, 1:]
    n_q = (n_s - 1) * (n_l - 1)
    verts = np.stack([p00, p01, p11, p10], axis=2).reshape(n_q * 4, 3)
    base = np.arange(n_q, dtype=np.int32) * 4
    tris = np.vstack([
        np.stack([base, base + 1, base + 2], axis=1),
        np.stack([base, base + 2, base + 3], axis=1),
    ])
    uvs = np.tile(np.array([[0.01, 0.01], [0.01, 0.99], [0.99, 0.99],
                            [0.01, 0.01], [0.99, 0.99], [0.99, 0.01]]), (n_q, 1))
    m = o3d.geometry.TriangleMesh()
    m.vertices = o3d.utility.Vector3dVector(verts)
    m.triangles = o3d.utility.Vector3iVector(tris)
    m.triangle_uvs = o3d.utility.Vector2dVector(uvs)
    m.compute_vertex_normals()
    return m


def build_corridor_scene_meshes(
    env: str,
    curvature: float,
    gauge: float,
    gauge_type: str,
    has_siding: bool,
    bridge_style: str,
    seed: int = 42,
) -> Dict[str, Tuple[o3d.geometry.TriangleMesh, int]]:
    """Build all static 3D corridor meshes in ``odom`` frame mapped to ``(mesh, semantic_tag)``."""
    out: Dict[str, Tuple[o3d.geometry.TriangleMesh, int]] = {}
    half_g = gauge / 2.0
    s_rib = np.arange(-4.0, 236.0, 2.0)

    # 1. Crowned ballast bed(s) (tag 30)
    ballast_parts = [
        build_tiled_ribbon(
            s_rib, curvature,
            [(2.05, -1.68, 0.01), (1.45, -1.56, 0.25), (0.0, -1.55, 0.50), (-1.45, -1.56, 0.75), (-2.05, -1.68, 0.99)],
        )
    ]
    if has_siding:
        ballast_parts.append(
            build_tiled_ribbon(
                s_rib, curvature,
                [(4.5 + 2.05, -1.68, 0.01), (4.5 + 1.45, -1.56, 0.25), (4.5 - 1.45, -1.56, 0.75), (1.85, -1.68, 0.99)],
            )
        )
    out["ballast"] = (_merge_meshes(ballast_parts), TAG_BALLAST)

    # 2. 3D Steel Rails: oxidized web + bright steel running top (tag 32)
    rail_offsets = [half_g, -half_g]
    if gauge_type == "dual":
        rail_offsets.append(-half_g + 1.000)
    if has_siding:
        rail_offsets.extend([4.5 + half_g, 4.5 - half_g])

    rail_web_parts, rail_top_parts = [], []
    for off in rail_offsets:
        rail_web_parts.append(
            build_tiled_ribbon(
                s_rib, curvature,
                [
                    (off + 0.075, -1.48, 0.1), (off + 0.04, -1.42, 0.3),
                    (off + 0.04, -1.33, 0.45), (off - 0.04, -1.33, 0.55),
                    (off - 0.04, -1.42, 0.7), (off - 0.075, -1.48, 0.9),
                ],
                color=(0.36, 0.23, 0.18),
            )
        )
        rail_top_parts.append(
            build_tiled_ribbon(
                s_rib, curvature,
                [(off + 0.036, -1.328, 0.1), (off - 0.036, -1.328, 0.9)],
                color=(0.64, 0.65, 0.68),
            )
        )
    out["rails_web"] = (_merge_meshes(rail_web_parts), TAG_RAIL)
    out["rails_top"] = (_merge_meshes(rail_top_parts), TAG_RAIL)

    # 3. 3D Sleepers (tag 33) & Rail Fastenings (tag 31)
    s_sl = np.arange(-3.0, 175.0, 0.64)
    wx_sl, wy_sl, wyaw_sl = track_center_world(s_sl, curvature)
    sl_w = 2.55 if gauge > 1.3 else 2.00
    sleeper_meshes, fast_meshes = [], []
    for x0, y0, yaw0 in zip(wx_sl, wy_sl, wyaw_sl):
        sleeper_meshes.append(_uv_box(0.24, sl_w, 0.14, (float(x0), float(y0), EGO_Z - 1.54), yaw=float(yaw0)))
        nx, ny = -np.sin(yaw0), np.cos(yaw0)
        for off in rail_offsets[: (3 if gauge_type == "dual" else 2)]:
            fx, fy = float(x0 + nx * off), float(y0 + ny * off)
            fast_meshes.append(_box_part(0.26, 0.22, 0.035, (fx, fy, EGO_Z - 1.465), (0.28, 0.20, 0.18), (0, 0, float(yaw0))))
    if has_siding:
        for x0, y0, yaw0 in zip(wx_sl[::2], wy_sl[::2], wyaw_sl[::2]):
            nx, ny = -np.sin(yaw0), np.cos(yaw0)
            sleeper_meshes.append(_uv_box(0.24, sl_w, 0.14, (float(x0 + nx * 4.5), float(y0 + ny * 4.5), EGO_Z - 1.54), yaw=float(yaw0)))
    out["sleepers"] = (_merge_meshes(sleeper_meshes), TAG_SLEEPER)
    out["fastenings"] = (_merge_meshes(fast_meshes), TAG_FASTENING)

    # 4. Concrete Walkways, Retaining Curb Walls & Pipe Handrails (SOSDaR24 signature look)
    walkway_parts, curb_parts, pipe_parts = [], [], []
    if env in ("dhaka", "crossing", "junction", "monsoon", "station"):
        # Left & right concrete walkways (skip +side if has_siding occupies +4.5m -> put outer walkway at +6.55..8.3m)
        sides = [-1.0] if has_siding else [-1.0, 1.0]
        for sd_sign in sides:
            walkway_parts.append(
                build_tiled_ribbon(
                    s_rib, curvature,
                    [(sd_sign * 4.10, -1.68, 0.01), (sd_sign * 2.05, -1.68, 0.99)] if sd_sign > 0
                    else [(sd_sign * 2.05, -1.68, 0.01), (sd_sign * 4.10, -1.68, 0.99)],
                )
            )
            if env != "station":
                curb_spans = (
                    [np.arange(-4.0, 38.0, 2.0), np.arange(66.0, 236.0, 2.0)]
                    if env == "crossing"
                    else [s_rib]
                )
                for s_seg in curb_spans:
                    curb_parts.append(
                        build_tiled_ribbon(
                            s_seg, curvature,
                            [(sd_sign * 4.45, -1.06, 0.01), (sd_sign * 4.10, -1.06, 0.35), (sd_sign * 4.10, -1.68, 0.99)] if sd_sign > 0
                            else [(sd_sign * 4.10, -1.68, 0.01), (sd_sign * 4.10, -1.06, 0.65), (sd_sign * 4.45, -1.06, 0.99)],
                            color=(0.48, 0.45, 0.41),
                        )
                    )
                    pipe_parts.append(
                        build_tiled_ribbon(
                            s_seg, curvature,
                            [(sd_sign * 4.30, -0.88, 0.1), (sd_sign * 4.22, -0.88, 0.9)],
                            color=(0.24, 0.25, 0.27),
                        )
                    )
        if has_siding:
            walkway_parts.append(build_tiled_ribbon(s_rib, curvature, [(8.30, -1.68, 0.01), (6.55, -1.68, 0.99)]))
            curb_parts.append(build_tiled_ribbon(s_rib, curvature, [(8.60, -1.06, 0.01), (8.30, -1.06, 0.35), (8.30, -1.68, 0.99)], color=(0.48, 0.45, 0.41)))

    if walkway_parts:
        out["walkways"] = (_merge_meshes(walkway_parts), TAG_SIDEWALK)
    if curb_parts:
        out["curbs"] = (_merge_meshes(curb_parts), TAG_GUARD_RAIL)
    if pipe_parts:
        out["handrails"] = (_merge_meshes(pipe_parts), TAG_GUARD_RAIL)

    # 5. Station Platforms, Yellow Safety Lines & Canopies (continuous from behind ego to s=155 m)
    if env == "station":
        s_plat = np.arange(-4.0, 156.0, 2.0)
        plat_parts, yellow_parts, canopy_parts = [], [], []
        plat_sides = [-1.0] if has_siding else [-1.0, 1.0]
        for sd_sign in plat_sides:
            if sd_sign > 0:
                prof = [(6.20, -0.52, 0.01), (2.25, -0.52, 0.78), (2.25, -1.68, 0.99)]
                y_prof = [(2.42, -0.515, 0.1), (2.25, -0.515, 0.9)]
                can_top = [(5.8, 3.65, 0.1), (2.5, 3.25, 0.9)]
                can_bot = [(2.5, 3.16, 0.1), (5.8, 3.56, 0.9)]
            else:
                prof = [(-2.25, -1.68, 0.01), (-2.25, -0.52, 0.22), (-6.20, -0.52, 0.99)]
                y_prof = [(-2.25, -0.515, 0.1), (-2.42, -0.515, 0.9)]
                can_top = [(-2.5, 3.25, 0.1), (-5.8, 3.65, 0.9)]
                can_bot = [(-5.8, 3.56, 0.1), (-2.5, 3.16, 0.9)]
            plat_parts.append(build_tiled_ribbon(s_plat, curvature, prof))
            yellow_parts.append(build_tiled_ribbon(s_plat, curvature, y_prof, color=(0.95, 0.78, 0.08)))
            # Double-sided bright galvanized canopy roof + fascia beam so underside never renders black
            canopy_parts.append(build_tiled_ribbon(s_plat, curvature, can_top, color=(0.56, 0.62, 0.68)))
            canopy_parts.append(build_tiled_ribbon(s_plat, curvature, can_bot, color=(0.72, 0.74, 0.76)))
            canopy_parts.append(build_tiled_ribbon(s_plat, curvature, [(sd_sign * 2.52, 3.25, 0.1), (sd_sign * 2.52, 3.12, 0.9)], color=(0.24, 0.36, 0.56)))
            # Platform steel columns & cross rafters every 12 m
            for s_col in np.arange(4.0, 152.0, 12.0):
                wx, wy, wyaw = track_center_world(np.array([s_col]), curvature)
                nx, ny = -np.sin(wyaw[0]), np.cos(wyaw[0])
                canopy_parts.append(_cyl_part(0.11, 3.9, (float(wx[0] + nx * sd_sign * 4.2), float(wy[0] + ny * sd_sign * 4.2), EGO_Z + 1.45), (0.76, 0.78, 0.80), resolution=8))
                canopy_parts.append(_box_part(0.16, 3.4, 0.14, (float(wx[0] + nx * sd_sign * 4.15), float(wy[0] + ny * sd_sign * 4.15), EGO_Z + 3.28), (0.68, 0.70, 0.74), (0, 0, float(wyaw[0]))))
        out["platforms"] = (_merge_meshes(plat_parts), TAG_SIDEWALK)
        out["platform_lines"] = (_merge_meshes(yellow_parts), TAG_SIDEWALK)
        out["canopies"] = (_merge_meshes(canopy_parts), TAG_BUILDING)

    # 6. Crossing Asphalt Road & Barrier Gates
    if env == "crossing":
        wx, wy, wyaw = track_center_world(np.array([52.0]), curvature)
        road_mesh = _uv_box(24.0, 64.0, 0.12, (float(wx[0]), float(wy[0]), EGO_Z - 1.56), yaw=float(wyaw[0]))
        out["crossing_road"] = (road_mesh, TAG_UNLABELED)
        wx_g, wy_g, wyaw_g = track_center_world(np.array([39.5]), curvature)
        gate_parts = []
        nx, ny = -np.sin(wyaw_g[0]), np.cos(wyaw_g[0])
        for sd_sign in (-1.0, 1.0):
            gx, gy = float(wx_g[0] + nx * sd_sign * 3.6), float(wy_g[0] + ny * sd_sign * 3.6)
            gate_parts.append(_box_part(0.28, 0.28, 1.4, (gx, gy, EGO_Z - 0.95), (0.85, 0.75, 0.10), (0, 0, float(wyaw_g[0]))))
            # Raised red/white barrier arm
            gate_parts.append(_box_part(0.08, 3.4, 0.10, (gx, gy + sd_sign * 1.2, EGO_Z + 0.65), (0.88, 0.16, 0.14), (0.55 * sd_sign, 0, float(wyaw_g[0]))))
        out["crossing_gates"] = (_merge_meshes(gate_parts), TAG_FENCE)

    # 7. Bridge Deck, River Water, Jamuna Steel Truss & Padma Parapets
    if env == "bridge":
        water_mesh = _uv_box(260.0, 180.0, 0.2, (115.0, 0.0, EGO_Z - 5.6))
        out["water"] = (water_mesh, TAG_WATER)
        deck_parts = [build_tiled_ribbon(s_rib, curvature, [(3.3, -1.69, 0.01), (-3.3, -1.69, 0.99)])]
        out["walkways"] = (_merge_meshes(deck_parts), TAG_SIDEWALK)

        if bridge_style == "truss":
            truss_parts = []
            s_tr = np.arange(4.0, 160.0, 12.0)
            wxt, wyt, wyawt = track_center_world(s_tr, curvature)
            for idx_t in range(len(s_tr)):
                x0, y0, yaw0 = float(wxt[idx_t]), float(wyt[idx_t]), float(wyawt[idx_t])
                nx, ny = -np.sin(yaw0), np.cos(yaw0)
                for sd_sign in (-1.0, 1.0):
                    px, py = x0 + nx * sd_sign * 3.1, y0 + ny * sd_sign * 3.1
                    truss_parts.append(_box_part(0.38, 0.38, 6.8, (px, py, EGO_Z + 1.7), (0.48, 0.50, 0.54), (0, 0, yaw0)))
                    if idx_t + 1 < len(s_tr):
                        # Top longitudinal chord & diagonal Warren bracing
                        x1, y1 = float(wxt[idx_t + 1] + (-np.sin(wyawt[idx_t + 1])) * sd_sign * 3.1), float(wyt[idx_t + 1] + np.cos(wyawt[idx_t + 1]) * sd_sign * 3.1)
                        mx, my = 0.5 * (px + x1), 0.5 * (py + y1)
                        truss_parts.append(_box_part(12.2, 0.36, 0.36, (mx, my, EGO_Z + 4.95), (0.46, 0.48, 0.52), (0, 0, yaw0)))
                        truss_parts.append(_box_part(13.6, 0.24, 0.24, (mx, my, EGO_Z + 1.7), (0.44, 0.46, 0.50), (0, 0.52 if idx_t % 2 == 0 else -0.52, yaw0)))
                # Overhead portal crossbeam
                truss_parts.append(_box_part(0.36, 6.4, 0.42, (x0, y0, EGO_Z + 4.95), (0.50, 0.52, 0.56), (0, 0, yaw0)))
            out["bridge_truss"] = (_merge_meshes(truss_parts), TAG_BRIDGE)
        else:
            par_parts = []
            for sd_sign in (-1.0, 1.0):
                par_parts.append(
                    build_tiled_ribbon(
                        s_rib, curvature,
                        [(sd_sign * 3.25, -0.55, 0.01), (sd_sign * 2.95, -0.55, 0.3), (sd_sign * 2.95, -1.69, 0.99)] if sd_sign > 0
                        else [(-2.95, -1.69, 0.01), (-2.95, -0.55, 0.7), (-3.25, -0.55, 0.99)],
                        color=(0.66, 0.65, 0.63),
                    )
                )
            out["bridge_parapet"] = (_merge_meshes(par_parts), TAG_GUARD_RAIL)
    else:
        # 8. Continuous 3D Rolling Terrain & Hills (SOSDaR24 look)
        out["terrain"] = (_build_terrain_mesh(curvature, env), TAG_UNLABELED)
        if env == "floodplain":
            out["water"] = (_uv_box(260.0, 180.0, 0.15, (115.0, 0.0, EGO_Z - 2.25)), TAG_WATER)

    # 9. 3D Overhead Catenary Masts, Cantilevers & Contact/Messenger Wires (tag 6)
    if not (env == "bridge" and bridge_style == "truss"):
        mast_parts = []
        s_masts = np.arange(8.0, 210.0, 34.0)
        for s_m in s_masts:
            wx, wy, wyaw = track_center_world(np.array([s_m]), curvature)
            nx, ny = -np.sin(wyaw[0]), np.cos(wyaw[0])
            sd_sign = -1.0 if env == "junction" else 1.0
            lat_m = sd_sign * 4.55
            mx, my = float(wx[0] + nx * lat_m), float(wy[0] + ny * lat_m)
            # Tall white/light-grey steel pole + cantilever arms (matching SOSDaR24)
            mast_parts.append(_cyl_part(0.12, 7.2, (mx, my, EGO_Z + 1.92), (0.88, 0.89, 0.90), resolution=8))
            arm_mid_x = float(wx[0] + nx * sd_sign * 2.0)
            arm_mid_y = float(wy[0] + ny * sd_sign * 2.0)
            mast_parts.append(_box_part(0.08, 4.9, 0.08, (arm_mid_x, arm_mid_y, EGO_Z + 4.25), (0.84, 0.85, 0.86), (0, 0, float(wyaw[0]))))
            mast_parts.append(_box_part(0.07, 5.2, 0.07, (arm_mid_x, arm_mid_y, EGO_Z + 4.85), (0.84, 0.85, 0.86), (0.24 * sd_sign, 0, float(wyaw[0]))))
        # Continuous overhead contact wire + messenger wire
        mast_parts.append(build_tiled_ribbon(s_rib, curvature, [(0.02, 4.18, 0.1), (-0.02, 4.18, 0.9)], color=(0.20, 0.21, 0.23)))
        mast_parts.append(build_tiled_ribbon(s_rib, curvature, [(0.02, 4.95, 0.1), (-0.02, 4.95, 0.9)], color=(0.24, 0.25, 0.27)))
        out["masts"] = (_merge_meshes(mast_parts), TAG_POLE)

    # 10. UV-Textured Architectural Buildings with varied Dhaka/SOSDaR24 palettes (tag 3) & Overbridge (tag 26)
    if env in ("dhaka", "crossing", "junction", "station"):
        bld_parts = []
        bld_tints = [
            (0.96, 0.95, 0.92),  # off-white concrete plaster
            (0.88, 0.66, 0.56),  # Dhaka brick red-terracotta
            (0.74, 0.84, 0.96),  # SOSDaR24 modern sky-blue block
            (0.95, 0.88, 0.72),  # warm mustard/sandstone stucco
            (0.82, 0.84, 0.86),  # neutral grey commercial block
        ]
        for idx_b, s_b in enumerate(np.arange(18.0, 180.0, 22.0)):
            wx, wy, wyaw = track_center_world(np.array([s_b]), curvature)
            nx, ny = -np.sin(wyaw[0]), np.cos(wyaw[0])
            for sd_sign in (-1.0, 1.0):
                if env == "junction" and sd_sign > 0:
                    continue
                if env == "station" and abs(s_b) < 130.0 and sd_sign > 0:
                    continue
                lat_b = sd_sign * (12.8 + ((idx_b * 3 + int(sd_sign > 0) * 2) % 6))
                w_b = 9.0 + (idx_b % 3) * 3.0
                d_b = 7.2
                h_b = 7.5 + ((idx_b + int(sd_sign > 0) * 2) % 4) * 3.4
                bx, by = float(wx[0] + nx * lat_b), float(wy[0] + ny * lat_b)
                tint = bld_tints[(idx_b + int(sd_sign > 0) * 2) % len(bld_tints)]
                b_mesh = _uv_box(w_b, d_b, h_b, (bx, by, EGO_Z - 1.65 + h_b / 2.0), yaw=float(wyaw[0]))
                b_mesh.paint_uniform_color(tint)
                bld_parts.append(b_mesh)
                # Rooftop parapet slab / water-tank penthouse
                pent = _uv_box(2.6, 2.2, 1.6, (bx, by, EGO_Z - 1.65 + h_b + 0.8), yaw=float(wyaw[0]))
                pent.paint_uniform_color((tint[0] * 0.85, tint[1] * 0.85, tint[2] * 0.85))
                bld_parts.append(pent)
        if bld_parts:
            out["buildings"] = (_merge_meshes(bld_parts), TAG_BUILDING)

    if env in ("dhaka", "crossing", "station"):
        wx, wy, wyaw = track_center_world(np.array([72.0]), curvature)
        nx, ny = -np.sin(wyaw[0]), np.cos(wyaw[0])
        ov_parts = [
            _box_part(3.2, 24.0, 1.15, (float(wx[0]), float(wy[0]), EGO_Z + 5.1), (0.64, 0.63, 0.61), (0, 0, float(wyaw[0]))),
            _box_part(3.2, 24.0, 1.10, (float(wx[0]), float(wy[0]), EGO_Z + 6.2), (0.50, 0.51, 0.53), (0, 0, float(wyaw[0]))),
        ]
        for sd_sign in (-1.0, 1.0):
            ov_parts.append(_box_part(1.4, 1.4, 6.8, (float(wx[0] + nx * sd_sign * 9.5), float(wy[0] + ny * sd_sign * 9.5), EGO_Z + 1.7), (0.58, 0.57, 0.55), (0, 0, float(wyaw[0]))))
        out["overbridges"] = (_merge_meshes(ov_parts), TAG_BRIDGE)

    # 11. 3D Multi-Branch Trees (tag 9) & Railway Warning Signs (tag 8)
    if env != "bridge":
        tree_parts = []
        step_t = 16.0 if env in ("floodplain", "monsoon") else 28.0
        for idx_t, s_t in enumerate(np.arange(14.0, 180.0, step_t)):
            wx, wy, wyaw = track_center_world(np.array([s_t]), curvature)
            nx, ny = -np.sin(wyaw[0]), np.cos(wyaw[0])
            for sd_sign in (-1.0, 1.0):
                if env == "dhaka" and (idx_t + int(sd_sign > 0)) % 2 == 0:
                    continue
                lat_t = sd_sign * (8.5 + ((idx_t * 5 + int(sd_sign > 0) * 3) % 9))
                h_t = 3.2 + (idx_t % 3) * 0.9
                tx, ty = float(wx[0] + nx * lat_t), float(wy[0] + ny * lat_t)
                z_base_t = -1.85 if env == "floodplain" else -1.55
                tree_parts.append(_make_tree_mesh((tx, ty, EGO_Z + z_base_t), h_t, seed=seed + idx_t * 7 + int(sd_sign > 0)))
        if tree_parts:
            out["trees"] = (_merge_meshes(tree_parts), TAG_VEGETATION)

    sign_parts = []
    for idx_s, s_sg in enumerate(np.arange(28.0, 160.0, 45.0)):
        wx, wy, wyaw = track_center_world(np.array([s_sg]), curvature)
        nx, ny = -np.sin(wyaw[0]), np.cos(wyaw[0])
        sd_sign = -1.0 if (env == "junction" or idx_s % 2 == 1) else 1.0
        sx, sy = float(wx[0] + nx * sd_sign * 3.15), float(wy[0] + ny * sd_sign * 3.15)
        sign_parts.append(_cyl_part(0.055, 2.35, (sx, sy, EGO_Z - 0.45), (0.72, 0.74, 0.76), resolution=8))
        sign_parts.append(_box_part(0.06, 0.72, 0.72, (sx, sy, EGO_Z + 0.85), (0.96, 0.78, 0.08), (0.785, 0, float(wyaw[0]))))
        sign_parts.append(_box_part(0.04, 0.80, 0.80, (sx + 0.015, sy, EGO_Z + 0.85), (0.85, 0.12, 0.10), (0.785, 0, float(wyaw[0]))))
    if sign_parts:
        out["signs"] = (_merge_meshes(sign_parts), TAG_SIGN)

    return out


def build_obstacle_mesh(cls: str, size: Sequence[float], frame_idx: int = 0) -> o3d.geometry.TriangleMesh:
    """Build a sculpted multi-part 3D obstacle mesh centered at (0,0,0) inside [-s/2..s/2]."""
    sx, sy, sz = float(size[0]), float(size[1]), float(size[2])
    parts: List[o3d.geometry.TriangleMesh] = []
    stride = float(np.sin(frame_idx * 0.42))

    if cls in ("car", "bus", "truck"):
        wr = min(0.38, sz * 0.22)
        if cls == "car":
            body_c = (0.20, 0.23, 0.26)  # realistic dark metallic sedan matching SOSDaR24 093
            parts.append(_box_part(sx * 0.96, sy * 0.92, sz * 0.44, (0, 0, -sz * 0.10), body_c))
            parts.append(_box_part(sx * 0.54, sy * 0.80, sz * 0.36, (sx * 0.04, 0, sz * 0.26), body_c))
            # Tinted windshield & rear glass
            parts.append(_box_part(sx * 0.58, sy * 0.74, sz * 0.28, (sx * 0.04, 0, sz * 0.25), (0.14, 0.18, 0.22)))
            # Grille & headlights
            parts.append(_box_part(0.06, sy * 0.36, sz * 0.14, (-sx * 0.48, 0, -sz * 0.10), (0.85, 0.86, 0.88)))
            for hy in (-sy * 0.32, sy * 0.32):
                parts.append(_box_part(0.06, sy * 0.18, sz * 0.10, (-sx * 0.48, hy, -sz * 0.06), (0.95, 0.96, 0.88)))
        elif cls == "bus":
            parts.append(_box_part(sx * 0.96, sy * 0.94, sz * 0.82, (0, 0, sz * 0.05), (0.76, 0.16, 0.14)))
            parts.append(_box_part(sx * 0.97, sy * 0.86, sz * 0.34, (0, 0, sz * 0.14), (0.14, 0.18, 0.22)))
            parts.append(_box_part(0.06, sy * 0.82, sz * 0.34, (-sx * 0.48, 0, sz * 0.14), (0.16, 0.20, 0.24)))
            for hy in (-sy * 0.35, sy * 0.35):
                parts.append(_box_part(0.06, sy * 0.14, sz * 0.10, (-sx * 0.48, hy, -sz * 0.22), (0.98, 0.95, 0.82)))
        else:  # truck
            parts.append(_box_part(sx * 0.28, sy * 0.90, sz * 0.68, (-sx * 0.34, 0, -sz * 0.02), (0.24, 0.38, 0.56)))
            parts.append(_box_part(sx * 0.68, sy * 0.94, sz * 0.82, (sx * 0.15, 0, sz * 0.05), (0.68, 0.66, 0.62)))
            parts.append(_box_part(0.06, sy * 0.78, sz * 0.28, (-sx * 0.48, 0, sz * 0.12), (0.15, 0.19, 0.23)))
        # 4 wheels
        for wx in (-sx * 0.32, sx * 0.32):
            for wy in (-sy * 0.44, sy * 0.44):
                parts.append(_cyl_part(wr, sy * 0.12, (wx, wy, -sz / 2.0 + wr), (0.10, 0.10, 0.11), (np.pi / 2, 0, 0)))
                parts.append(_cyl_part(wr * 0.55, sy * 0.13, (wx, wy, -sz / 2.0 + wr), (0.72, 0.74, 0.76), (np.pi / 2, 0, 0)))

    elif cls in ("cng", "easybike", "rickshaw"):
        wr = sz * 0.16
        if cls == "cng":
            body_c, hood_c = (0.16, 0.56, 0.24), (0.12, 0.36, 0.16)
        elif cls == "easybike":
            body_c, hood_c = (0.86, 0.72, 0.16), (0.18, 0.36, 0.64)
        else:
            body_c, hood_c = (0.18, 0.32, 0.74), (0.78, 0.14, 0.14)
        parts.append(_box_part(sx * 0.88, sy * 0.90, sz * 0.40, (0, 0, -sz * 0.10), body_c))
        parts.append(_box_part(sx * 0.76, sy * 0.86, sz * 0.38, (sx * 0.06, 0, sz * 0.26), hood_c))
        parts.append(_box_part(0.05, sy * 0.68, sz * 0.26, (-sx * 0.36, 0, sz * 0.20), (0.18, 0.22, 0.26)))
        for wx, wy in [(-sx * 0.34, 0.0), (sx * 0.32, -sy * 0.42), (sx * 0.32, sy * 0.42)]:
            parts.append(_cyl_part(wr, sy * 0.10, (wx, wy, -sz / 2.0 + wr), (0.12, 0.12, 0.13), (np.pi / 2, 0, 0)))

    elif cls == "motorcycle":
        wr = sz * 0.22
        parts.append(_cyl_part(wr, 0.10, (-sx * 0.34, 0, -sz / 2.0 + wr), (0.10, 0.10, 0.12), (np.pi / 2, 0, 0)))
        parts.append(_cyl_part(wr, 0.10, (sx * 0.34, 0, -sz / 2.0 + wr), (0.10, 0.10, 0.12), (np.pi / 2, 0, 0)))
        parts.append(_box_part(sx * 0.62, sy * 0.36, sz * 0.24, (0, 0, -sz * 0.14), (0.75, 0.18, 0.16)))
        # Rider torso & helmet
        parts.append(_box_part(sx * 0.22, sy * 0.48, sz * 0.36, (0.05, 0, sz * 0.16), (0.20, 0.26, 0.36)))
        parts.append(_sphere_part(sz * 0.10, (0.02, 0, sz * 0.40), (0.16, 0.16, 0.18)))

    elif cls in ("pedestrian", "track_worker"):
        vest_c = (0.96, 0.46, 0.06) if cls == "track_worker" else (0.22, 0.38, 0.68)
        pants_c = (0.18, 0.20, 0.24)
        skin_c = (0.68, 0.50, 0.38)
        head_c = (0.98, 0.84, 0.08) if cls == "track_worker" else (0.14, 0.12, 0.11)
        leg_h = sz * 0.46
        torso_h = sz * 0.34
        # Legs with walking stride
        parts.append(_cyl_part(sy * 0.15, leg_h, (stride * 0.10, -sy * 0.18, -sz / 2.0 + leg_h / 2.0), pants_c, (0, stride * 0.25, 0), 8))
        parts.append(_cyl_part(sy * 0.15, leg_h, (-stride * 0.10, sy * 0.18, -sz / 2.0 + leg_h / 2.0), pants_c, (0, -stride * 0.25, 0), 8))
        # Torso + arms
        parts.append(_box_part(sx * 0.52, sy * 0.72, torso_h, (0, 0, -sz / 2.0 + leg_h + torso_h / 2.0), vest_c))
        if cls == "track_worker":
            parts.append(_box_part(sx * 0.54, sy * 0.74, sz * 0.05, (0, 0, -sz / 2.0 + leg_h + torso_h * 0.5), (0.90, 0.92, 0.94)))
        parts.append(_cyl_part(sy * 0.11, torso_h * 0.9, (-stride * 0.06, -sy * 0.42, -sz / 2.0 + leg_h + torso_h * 0.45), skin_c, (0, -stride * 0.2, 0), 8))
        parts.append(_cyl_part(sy * 0.11, torso_h * 0.9, (stride * 0.06, sy * 0.42, -sz / 2.0 + leg_h + torso_h * 0.45), skin_c, (0, stride * 0.2, 0), 8))
        # Head + cap/helmet
        parts.append(_sphere_part(sz * 0.085, (0, 0, sz * 0.39), skin_c, resolution=8))
        parts.append(_sphere_part(sz * 0.092, (0, 0, sz * 0.42), head_c, (1.0, 1.0, 0.65), resolution=8))

    elif cls in ("cow", "goat"):
        coat = (0.58, 0.40, 0.26) if cls == "cow" else (0.72, 0.68, 0.60)
        parts.append(_sphere_part(1.0, (0.05, 0, 0.04 * sz), coat, (sx * 0.36, sy * 0.42, sz * 0.28), resolution=10))
        parts.append(_box_part(sx * 0.22, sy * 0.45, sz * 0.26, (-sx * 0.34, 0, sz * 0.16), coat, (0, -0.35, 0)))
        parts.append(_sphere_part(1.0, (-sx * 0.42, 0, sz * 0.22), coat, (sx * 0.10, sy * 0.24, sz * 0.14), resolution=8))
        # Horns
        for hy in (-sy * 0.16, sy * 0.16):
            parts.append(_cyl_part(0.02, sz * 0.14, (-sx * 0.40, hy, sz * 0.35), (0.86, 0.84, 0.78), (0.4 * np.sign(hy), 0, 0), 6))
        # 4 legs
        leg_h = sz * 0.48
        for lx in (-sx * 0.22, sx * 0.24):
            for ly in (-sy * 0.24, sy * 0.24):
                parts.append(_cyl_part(sy * 0.08, leg_h, (lx, ly, -sz / 2.0 + leg_h / 2.0), coat, (0, stride * 0.18 * np.sign(lx), 0), 7))

    elif cls == "vendor_stall":
        parts.append(_box_part(sx * 0.92, sy * 0.88, sz * 0.38, (0, 0, -sz * 0.28), (0.48, 0.34, 0.22)))
        parts.append(_box_part(sx * 0.98, sy * 0.96, sz * 0.12, (0, 0, sz * 0.40), (0.16, 0.42, 0.78), (0.12, 0, 0)))
        for px_c in (-sx * 0.42, sx * 0.42):
            for py_c in (-sy * 0.40, sy * 0.40):
                parts.append(_cyl_part(0.04, sz * 0.92, (px_c, py_c, 0), (0.58, 0.46, 0.32), resolution=6))
        # Colorful crates on counter
        parts.append(_box_part(sx * 0.25, sy * 0.35, sz * 0.18, (-sx * 0.2, 0, -sz * 0.02), (0.85, 0.35, 0.15)))
        parts.append(_box_part(sx * 0.25, sy * 0.35, sz * 0.18, (sx * 0.15, 0, -sz * 0.02), (0.25, 0.68, 0.30)))

    elif cls == "handcart":
        wr = sz * 0.24
        parts.append(_box_part(sx * 0.88, sy * 0.90, sz * 0.26, (0, 0, -sz * 0.05), (0.48, 0.34, 0.20)))
        parts.append(_box_part(sx * 0.60, sy * 0.72, sz * 0.34, (0, 0, sz * 0.24), (0.72, 0.62, 0.46)))
        for wy in (-sy * 0.45, sy * 0.45):
            parts.append(_cyl_part(wr, 0.07, (0, wy, -sz / 2.0 + wr), (0.15, 0.15, 0.16), (np.pi / 2, 0, 0)))

    elif cls == "fallen_tree":
        parts.append(_cyl_part(sz * 0.26, sx * 0.92, (0, 0, -sz * 0.18), (0.36, 0.25, 0.16), (0, np.pi / 2, 0), 8))
        for k, lx in enumerate((-sx * 0.28, 0.0, sx * 0.24)):
            parts.append(_sphere_part(1.0, (lx, (k - 1) * sy * 0.12, sz * 0.08), (0.24, 0.44, 0.18), (sx * 0.22, sy * 0.36, sz * 0.34), resolution=8))

    elif cls == "parked_wagon":
        parts.append(_box_part(sx * 0.96, sy * 0.94, sz * 0.76, (0, 0, sz * 0.08), (0.58, 0.18, 0.18)))
        parts.append(_box_part(sx * 0.97, sy * 0.96, sz * 0.14, (0, 0, sz * 0.42), (0.42, 0.44, 0.48)))
        parts.append(_box_part(sx * 0.98, sy * 0.95, sz * 0.20, (0, 0, sz * 0.14), (0.86, 0.82, 0.72)))
        for wx in (-sx * 0.38, -sx * 0.26, sx * 0.26, sx * 0.38):
            for wy in (-sy * 0.42, sy * 0.42):
                parts.append(_cyl_part(sz * 0.12, 0.14, (wx, wy, -sz / 2.0 + sz * 0.12), (0.14, 0.14, 0.15), (np.pi / 2, 0, 0)))

    else:
        parts.append(_box_part(sx, sy, sz, (0, 0, 0), (0.72, 0.56, 0.36)))

    return _merge_meshes(parts)
