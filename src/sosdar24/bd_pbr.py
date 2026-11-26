"""Vulkan 3D PBR offscreen renderer and true 3D occlusion-aware raycast LiDAR for BD-Rail24 v3.0."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np
import open3d as o3d

from . import geometry as geo
from .bd_meshes import build_skydome
from .bd_textures import (
    asphalt_pbr,
    ballast_pbr,
    building_facade_pbr,
    skydome_texture,
    sleeper_pbr,
    terrain_grass_pbr,
    walkway_concrete_pbr,
    water_pbr,
)

CAMERA_W, CAMERA_H = 1232, 1028
CAMERA_K = np.array([
    [747.90462424, 0.0, 623.79287665, 0.0],
    [0.0, 794.63662007, 498.12602172, 0.0],
    [0.0, 0.0, 1.0, 0.0],
], dtype=np.float64)

CAM_POSE_WRT_EGO = np.array([
    [0.0, 0.0, 1.0, 0.0],
    [-1.0, 0.0, 0.0, 0.0],
    [0.0, -1.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
], dtype=np.float64)

PCD_DTYPE = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("object_id", "<u4"), ("object_tag", "<u4")])

# Precomputed unit ray directions in ego/sensor frame (x forward, y left, z up)
def _build_pandar64_dirs() -> np.ndarray:
    # 64 channels concentrated near the track horizon (-18..+6 deg) + upper beams (+6..+15 deg)
    elev_deg = np.concatenate([
        np.linspace(-24.0, -12.0, 12, endpoint=False),
        np.linspace(-12.0, 2.5, 40, endpoint=False),
        np.linspace(2.5, 15.0, 12),
    ])
    az_rad = np.linspace(-np.pi, np.pi, 800, endpoint=False)
    ee, aa = np.meshgrid(np.deg2rad(elev_deg), az_rad, indexing="ij")
    dx = np.cos(ee) * np.cos(aa)
    dy = np.cos(ee) * np.sin(aa)
    dz = np.sin(ee)
    return np.stack([dx, dy, dz], axis=-1).reshape(-1, 3).astype(np.float32)


def _build_tele15_dirs(n_rays: int = 18000) -> np.ndarray:
    # Risley-prism forward circular 15-deg FoV cone around +X
    rng = np.random.default_rng(777)
    r_max = np.deg2rad(14.5)
    u = rng.random(n_rays)
    theta = np.sqrt(u) * r_max
    phi = rng.uniform(0.0, 2.0 * np.pi, n_rays)
    dy = np.sin(theta) * np.cos(phi)
    dz = np.sin(theta) * np.sin(phi)
    dx = np.cos(theta)
    return np.stack([dx, dy, dz], axis=-1).astype(np.float32)


_PANDAR64_DIRS = _build_pandar64_dirs()
_TELE15_DIRS = _build_tele15_dirs()


def _make_mat(
    albedo: Optional[np.ndarray] = None,
    normal: Optional[np.ndarray] = None,
    roughness: float = 0.78,
    metallic: float = 0.0,
    unlit: bool = False,
    base_color: Optional[Sequence[float]] = None,
) -> o3d.visualization.rendering.MaterialRecord:
    mat = o3d.visualization.rendering.MaterialRecord()
    mat.shader = "defaultUnlit" if unlit else "defaultLit"
    mat.base_roughness = float(roughness)
    mat.base_metallic = float(metallic)
    if base_color is not None:
        mat.base_color = list(base_color)
    if albedo is not None:
        mat.albedo_img = o3d.geometry.Image(np.ascontiguousarray(albedo))
    if normal is not None and not unlit:
        mat.normal_img = o3d.geometry.Image(np.ascontiguousarray(normal))
    return mat


class PBRSceneRenderer:
    """Worker-singleton Vulkan PBR renderer using Open3D Filament."""

    _instance: Optional["PBRSceneRenderer"] = None

    @classmethod
    def get(cls) -> "PBRSceneRenderer":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def __init__(self) -> None:
        self.renderer = o3d.visualization.rendering.OffscreenRenderer(CAMERA_W, CAMERA_H)
        v = self.renderer.scene.view
        v.set_post_processing(True)
        v.set_ambient_occlusion(True, True)
        v.set_shadowing(True, o3d.visualization.rendering.View.ShadowType.PCF)
        v.set_sample_count(4)
        self._active_dyn_names: List[str] = []
        self._has_headlights = False

    def setup_scene(
        self,
        corridor_meshes: Dict[str, Tuple[o3d.geometry.TriangleMesh, int]],
        env: str,
        weather: str,
        bridge_style: str = "truss",
        sky_center_xy: Tuple[float, float] = (90.0, 0.0),
    ) -> None:
        sc = self.renderer.scene
        sc.clear_geometry()
        self._active_dyn_names.clear()
        if self._has_headlights:
            for lname in ("hl_left", "hl_right"):
                try:
                    sc.scene.remove_light(lname)
                except Exception:
                    pass
            self._has_headlights = False

        # Background + 3D Sky Dome
        sky_tex = skydome_texture(weather)
        hor_col = (sky_tex[-1, 0].astype(np.float32) / 255.0).tolist()
        sc.set_background([hor_col[0], hor_col[1], hor_col[2], 1.0])
        sky_mesh = build_skydome(weather, center_xy=sky_center_xy)
        sky_gain = 1.0 if weather == "night" else (1.55 if weather == "monsoon_rain" else 2.35)
        sky_mat = _make_mat(albedo=sky_tex, unlit=True, base_color=[sky_gain, sky_gain, sky_gain, 1.0])
        sc.add_geometry("skydome", sky_mesh, sky_mat)

        wet = weather == "monsoon_rain"
        is_night = weather == "night"

        bal_a, bal_n = ballast_pbr()
        sl_a, sl_n = sleeper_pbr(concrete=(env in ("station", "bridge")))
        wk_a, wk_n = walkway_concrete_pbr()
        gr_a, gr_n = terrain_grass_pbr(env)
        bl_a, bl_n = building_facade_pbr(variant=1 if env == "dhaka" else 0, night=is_night)
        as_a, as_n = asphalt_pbr()
        wt_a, wt_n = water_pbr()

        mat_map: Dict[str, o3d.visualization.rendering.MaterialRecord] = {
            "ballast": _make_mat(bal_a, bal_n, roughness=0.22 if wet else 0.88),
            "sleepers": _make_mat(sl_a, sl_n, roughness=0.28 if wet else 0.84),
            "rails_web": _make_mat(roughness=0.45 if wet else 0.68, metallic=0.35),
            "rails_top": _make_mat(roughness=0.14 if wet else 0.24, metallic=0.88),
            "fastenings": _make_mat(roughness=0.42, metallic=0.65),
            "walkways": _make_mat(wk_a, wk_n, roughness=0.18 if wet else 0.78),
            "platforms": _make_mat(wk_a, wk_n, roughness=0.20 if wet else 0.78),
            "platform_lines": _make_mat(roughness=0.60),
            "terrain": _make_mat(gr_a, gr_n, roughness=0.55 if wet else 0.92),
            "buildings": _make_mat(bl_a, bl_n, roughness=0.76),
            "crossing_road": _make_mat(as_a, as_n, roughness=0.20 if wet else 0.84),
            "water": _make_mat(wt_a, wt_n, roughness=0.10, metallic=0.18),
            "curbs": _make_mat(roughness=0.30 if wet else 0.80),
            "handrails": _make_mat(roughness=0.35, metallic=0.75),
            "masts": _make_mat(roughness=0.42, metallic=0.55),
            "bridge_truss": _make_mat(roughness=0.48, metallic=0.70),
            "bridge_parapet": _make_mat(roughness=0.80),
            "overbridges": _make_mat(roughness=0.80),
            "canopies": _make_mat(roughness=0.45, metallic=0.50),
            "trees": _make_mat(roughness=0.88),
            "signs": _make_mat(roughness=0.35, metallic=0.25),
            "crossing_gates": _make_mat(roughness=0.45),
        }

        for name, (mesh, _) in corridor_meshes.items():
            if len(mesh.triangles) == 0:
                continue
            mat = mat_map.get(name, _make_mat(roughness=0.75))
            sc.add_geometry(name, mesh, mat)

        # Configure lighting by weather regime
        if is_night:
            sc.scene.enable_sun_light(False)
            sc.scene.enable_indirect_light(True)
            sc.scene.set_indirect_light_intensity(6800)
            for lname in ("hl_left", "hl_right"):
                sc.scene.add_spot_light(
                    lname,
                    [1.0, 0.96, 0.86],
                    [0.0, 0.0, 2.2],
                    [1.0, 0.0, -0.04],
                    48000000.0,
                    240.0,
                    0.18,
                    0.50,
                    True,
                )
            self._has_headlights = True
        elif weather == "monsoon_rain":
            sc.scene.enable_sun_light(True)
            sc.scene.set_sun_light([-0.40, -0.60, -0.69], [0.88, 0.92, 0.98], 72000)
            sc.scene.enable_indirect_light(True)
            sc.scene.set_indirect_light_intensity(38000)
        elif weather == "winter_fog":
            sc.scene.enable_sun_light(True)
            sc.scene.set_sun_light([-0.40, -0.60, -0.69], [0.96, 0.96, 0.96], 82000)
            sc.scene.enable_indirect_light(True)
            sc.scene.set_indirect_light_intensity(44000)
        elif weather == "overcast_haze":
            sc.scene.enable_sun_light(True)
            sc.scene.set_sun_light([-0.40, -0.60, -0.69], [0.98, 0.96, 0.94], 105000)
            sc.scene.enable_indirect_light(True)
            sc.scene.set_indirect_light_intensity(46000)
        else:  # clear_day (bright SOSDaR24 sunlit contrast + long diagonal shadows)
            sc.scene.enable_sun_light(True)
            sc.scene.set_sun_light([-0.36, -0.74, -0.57], [1.0, 0.96, 0.90], 185000)
            sc.scene.enable_indirect_light(True)
            sc.scene.set_indirect_light_intensity(56000)

    def render_frame(
        self,
        T_ego_to_odom: np.ndarray,
        dyn_meshes_odom: Sequence[Tuple[str, o3d.geometry.TriangleMesh]],
        weather: str,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Render one 1232x1028 BGR image from the ego train's pinhole camera."""
        sc = self.renderer.scene
        for old_name in self._active_dyn_names:
            sc.remove_geometry(old_name)
        self._active_dyn_names.clear()

        obs_mat = _make_mat(roughness=0.45, metallic=0.12)
        for name, mesh in dyn_meshes_odom:
            if len(mesh.triangles) > 0:
                sc.add_geometry(name, mesh, obs_mat)
                self._active_dyn_names.append(name)

        if self._has_headlights:
            pos = T_ego_to_odom[:3, 3]
            fwd = T_ego_to_odom[:3, 0]
            left_v = T_ego_to_odom[:3, 1]
            dir_v = (fwd + np.array([0.0, 0.0, -0.055])).astype(np.float32)
            dir_v /= np.linalg.norm(dir_v)
            for lname, off in (("hl_left", 0.55), ("hl_right", -0.55)):
                lp = (pos + left_v * off + np.array([0.8, 0.0, 0.45])).astype(np.float32)
                sc.scene.update_light_position(lname, lp)
                sc.scene.update_light_direction(lname, dir_v)

        T_odom_to_ego = geo.invert(T_ego_to_odom)
        T_odom_to_cam = geo.invert(CAM_POSE_WRT_EGO) @ T_odom_to_ego
        self.renderer.setup_camera(CAMERA_K[:3, :3], T_odom_to_cam, CAMERA_W, CAMERA_H)

        rgb = np.asarray(self.renderer.render_to_image())

        if weather == "winter_fog":
            depth = np.asarray(self.renderer.render_to_depth_image(z_in_view_space=True))
            depth = np.where(np.isfinite(depth), depth, 250.0)
            alpha = np.clip(1.0 - np.exp(-0.024 * np.maximum(0.0, depth - 3.5)), 0.0, 0.94)[:, :, None].astype(np.float32)
            fog_rgb = np.array([214.0, 218.0, 220.0], dtype=np.float32)
            rgb = np.clip(rgb.astype(np.float32) * (1.0 - alpha) + fog_rgb * alpha, 0, 255).astype(np.uint8)

        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

        if weather == "monsoon_rain":
            rain_layer = bgr.copy()
            x0 = rng.integers(0, CAMERA_W, size=200)
            y0 = rng.integers(0, CAMERA_H - 28, size=200)
            for xi, yi in zip(x0, y0):
                cv2.line(rain_layer, (int(xi), int(yi)), (int(xi) - 5, int(yi) + 24), (210, 218, 226), 1, cv2.LINE_AA)
            bgr = cv2.addWeighted(rain_layer, 0.35, bgr, 0.65, 0.0)

        return bgr


class StaticRaycastScene:
    """Builds and holds static Open3D RaycastingScene for fast per-frame LiDAR casting."""

    def __init__(self, corridor_meshes: Dict[str, Tuple[o3d.geometry.TriangleMesh, int]]) -> None:
        self.rc = o3d.t.geometry.RaycastingScene()
        self.gid_to_tag: Dict[int, int] = {}
        for _, (mesh, sem_tag) in corridor_meshes.items():
            if len(mesh.triangles) == 0:
                continue
            tmesh = o3d.t.geometry.TriangleMesh.from_legacy(mesh)
            gid = int(self.rc.add_triangles(tmesh))
            self.gid_to_tag[gid] = sem_tag


def _cast_one_lidar(
    static_rc: StaticRaycastScene,
    dyn_rc: Optional[o3d.t.geometry.RaycastingScene],
    dyn_gid_map: Dict[int, Tuple[int, int]],
    T_ego_to_odom: np.ndarray,
    base_dirs_sensor: np.ndarray,
    extra_dirs_sensor: Optional[np.ndarray],
    max_range: float,
    weather: str,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, Set[int]]:
    """Cast rays with true 3D occlusion across static + dynamic meshes."""
    dirs = np.vstack([base_dirs_sensor, extra_dirs_sensor]) if (extra_dirs_sensor is not None and len(extra_dirs_sensor)) else base_dirs_sensor
    R_e2o = T_ego_to_odom[:3, :3].astype(np.float32)
    origin = T_ego_to_odom[:3, 3].astype(np.float32)
    dirs_odom = dirs @ R_e2o.T
    origins = np.broadcast_to(origin[None, :], dirs_odom.shape)
    rays = o3d.core.Tensor(np.hstack([origins, dirs_odom]), dtype=o3d.core.Dtype.Float32)

    ans_s = static_rc.rc.cast_rays(rays)
    t_s = ans_s["t_hit"].numpy()
    gid_s = ans_s["geometry_ids"].numpy()

    if dyn_rc is not None and dyn_gid_map:
        ans_d = dyn_rc.cast_rays(rays)
        t_d = ans_d["t_hit"].numpy()
        gid_d = ans_d["geometry_ids"].numpy()
        hit_dyn = np.isfinite(t_d) & (t_d >= 0.5) & (t_d <= max_range) & ((~np.isfinite(t_s)) | (t_d <= t_s + 1e-3))
        t_best = np.where(hit_dyn, t_d, t_s)
    else:
        hit_dyn = np.zeros(len(t_s), dtype=bool)
        gid_d = None
        t_best = t_s

    valid = np.isfinite(t_best) & (t_best >= 0.5) & (t_best <= max_range)
    if weather == "winter_fog":
        p_keep = 1.0 / (1.0 + np.exp((t_best - 68.0) / 7.0))
        valid &= rng.random(len(t_best)) < p_keep
    elif weather == "monsoon_rain":
        valid &= (rng.random(len(t_best)) > 0.10) & (rng.random(len(t_best)) < np.exp(-0.0035 * t_best))

    idx_v = np.where(valid)[0]
    if len(idx_v) == 0:
        return np.empty(0, dtype=PCD_DTYPE), set()

    t_v = t_best[idx_v] + rng.normal(0.0, 0.012, len(idx_v)).astype(np.float32)
    pts_sensor = dirs[idx_v] * t_v[:, None]

    obj_ids = np.zeros(len(idx_v), dtype=np.uint32)
    obj_tags = np.zeros(len(idx_v), dtype=np.uint32)

    is_d = hit_dyn[idx_v]
    if is_d.any() and gid_d is not None:
        d_gids = gid_d[idx_v[is_d]]
        d_ids = np.array([dyn_gid_map[int(g)][0] for g in d_gids], dtype=np.uint32)
        d_tags = np.array([dyn_gid_map[int(g)][1] for g in d_gids], dtype=np.uint32)
        obj_ids[is_d] = d_ids
        obj_tags[is_d] = d_tags

    is_s = ~is_d
    if is_s.any():
        s_gids = gid_s[idx_v[is_s]]
        lut = static_rc.gid_to_tag
        obj_tags[is_s] = np.array([lut.get(int(g), 0) for g in s_gids], dtype=np.uint32)

    visible_uids = set(int(u) for u in np.unique(obj_ids[obj_ids > 0]))

    # Add weather backscatter / rain clutter
    if weather == "monsoon_rain":
        n_cl = 220
        cl_pts = np.column_stack([
            rng.uniform(3.5, 45.0, n_cl),
            rng.uniform(-10.0, 10.0, n_cl),
            rng.uniform(-1.0, 3.0, n_cl),
        ]).astype(np.float32)
        pts_sensor = np.vstack([pts_sensor, cl_pts])
        obj_ids = np.concatenate([obj_ids, np.zeros(n_cl, dtype=np.uint32)])
        obj_tags = np.concatenate([obj_tags, np.zeros(n_cl, dtype=np.uint32)])
    elif weather == "winter_fog":
        n_fg = 200
        fg_pts = np.column_stack([
            rng.uniform(2.5, 16.0, n_fg),
            rng.uniform(-4.5, 4.5, n_fg),
            rng.uniform(-1.4, 2.0, n_fg),
        ]).astype(np.float32)
        pts_sensor = np.vstack([pts_sensor, fg_pts])
        obj_ids = np.concatenate([obj_ids, np.zeros(n_fg, dtype=np.uint32)])
        obj_tags = np.concatenate([obj_tags, np.zeros(n_fg, dtype=np.uint32)])

    arr = np.empty(len(pts_sensor), dtype=PCD_DTYPE)
    arr["x"], arr["y"], arr["z"] = pts_sensor[:, 0], pts_sensor[:, 1], pts_sensor[:, 2]
    arr["object_id"], arr["object_tag"] = obj_ids, obj_tags
    return arr, visible_uids


def raycast_frame_lidars(
    static_rc: StaticRaycastScene,
    dyn_entries: Sequence[Tuple[int, int, o3d.geometry.TriangleMesh, np.ndarray]],
    T_ego_to_odom: np.ndarray,
    weather: str,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, Set[int], Set[int]]:
    """Cast Pandar64 and Tele15 rays against static + dynamic meshes.

    ``dyn_entries`` is a list of ``(uid_int, sem_tag, mesh_odom, c_ego)``.
    Returns ``(pcd_p64, pcd_t15, visible_uids_p64, visible_uids_t15)``.
    """
    dyn_rc: Optional[o3d.t.geometry.RaycastingScene] = None
    dyn_gid_map: Dict[int, Tuple[int, int]] = {}
    extra_p64: List[np.ndarray] = []
    extra_t15: List[np.ndarray] = []

    if dyn_entries:
        dyn_rc = o3d.t.geometry.RaycastingScene()
        for uid_int, sem_tag, mesh_odom, c_ego in dyn_entries:
            if len(mesh_odom.triangles) == 0:
                continue
            tmesh = o3d.t.geometry.TriangleMesh.from_legacy(mesh_odom)
            gid = int(dyn_rc.add_triangles(tmesh))
            dyn_gid_map[gid] = (uid_int, sem_tag)
            # Targeted jittered rays toward obstacle center so distant/thin objects get deterministic hits when unoccluded
            r_c = float(np.linalg.norm(c_ego))
            if r_c > 1.0:
                d_base = (c_ego / r_c).astype(np.float32)
                jit = rng.normal(0.0, 0.014, (18, 3)).astype(np.float32)
                t_dirs = d_base[None, :] + jit
                t_dirs /= np.linalg.norm(t_dirs, axis=1, keepdims=True)
                extra_p64.append(t_dirs)
                if abs(c_ego[1]) <= 15.0 and c_ego[0] >= 8.0 and np.arctan2(np.hypot(c_ego[1], c_ego[2]), c_ego[0]) <= np.deg2rad(15.0):
                    extra_t15.append(t_dirs)

    ep64 = np.vstack(extra_p64) if extra_p64 else None
    et15 = np.vstack(extra_t15) if extra_t15 else None

    pcd_p64, vis_p64 = _cast_one_lidar(
        static_rc, dyn_rc, dyn_gid_map, T_ego_to_odom, _PANDAR64_DIRS, ep64, 160.0, weather, rng
    )
    pcd_t15, vis_t15 = _cast_one_lidar(
        static_rc, dyn_rc, dyn_gid_map, T_ego_to_odom, _TELE15_DIRS, et15, 150.0, weather, rng
    )
    return pcd_p64, pcd_t15, vis_p64, vis_t15
