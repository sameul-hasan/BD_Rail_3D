"""Procedural generator for BD-Rail24 v3.0: Bangladesh-specific 3D PBR railway dataset.

Generates OpenLABEL 1.0.0 scenes with synchronized occlusion-aware 3D raycast
binary PCDs (``pandar64`` and ``tele15``) and Vulkan PBR 1232x1028 pinhole
camera PNGs, matching SOSDaR24 directory and schema conventions.

Supports both the 100-scene benchmark (``full100`` across ``BD_Rail24_part_01..05``
with 6 Bangladesh corridors, 3 gauges, 5 weather/lighting regimes, and 15
obstacle classes) and the compact 12-scene prototype (``prototype12``).
"""

from __future__ import annotations

import copy
import json
import multiprocessing
import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from . import geometry as geo
from .bd_catalog import (
    BDSceneSpec,
    build_bd100_catalog,
    track_center_world as _track_center_world,
    write_bd_info,
)
from .bd_meshes import EGO_Z, build_corridor_scene_meshes, build_obstacle_mesh
from .bd_pbr import (
    CAMERA_H,
    CAMERA_K,
    CAMERA_W,
    CAM_POSE_WRT_EGO,
    PCD_DTYPE,
    PBRSceneRenderer,
    StaticRaycastScene,
    raycast_frame_lidars,
)
from .pcd import write_pcd

__all__ = [
    "BDSceneSpec",
    "CAMERA_H",
    "CAMERA_K",
    "CAMERA_W",
    "CAM_POSE_WRT_EGO",
    "GAUGE_WIDTHS",
    "OBSTACLE_SPECS",
    "PCD_DTYPE",
    "build_bd100_catalog",
    "default_bd_specs",
    "generate_bd_scene",
    "generate_bd_dataset",
    "write_bd_info",
]

GAUGE_WIDTHS = {
    "broad": 1.676,
    "meter": 1.000,
    "dual": 1.676,  # outer gauge is 1.676 m; inner 3rd rail sits at +1.000 m from right rail
}

# Representative obstacle dimensions (sx, sy, sz), CARLA-compatible tag, RGB color
OBSTACLE_SPECS: Dict[str, Tuple[Tuple[float, float, float], int, Tuple[int, int, int]]] = {
    "pedestrian":   ((0.48, 0.48, 1.68), 12, (220, 60, 60)),
    "track_worker": ((0.52, 0.52, 1.72), 12, (255, 130, 20)),
    "rickshaw":     ((2.15, 1.08, 1.68), 19, (40, 180, 90)),
    "cng":          ((2.65, 1.32, 1.75), 14, (30, 160, 60)),
    "easybike":     ((2.85, 1.38, 1.82), 14, (220, 190, 40)),
    "motorcycle":   ((1.95, 0.72, 1.45), 18, (60, 100, 220)),
    "car":          ((4.40, 1.80, 1.50), 14, (80, 110, 190)),
    "bus":          ((8.80, 2.48, 3.10), 16, (200, 50, 50)),
    "truck":        ((7.60, 2.45, 2.95), 15, (140, 90, 60)),
    "cow":          ((1.85, 0.75, 1.35), 21, (160, 120, 80)),
    "goat":         ((0.95, 0.42, 0.75), 21, (190, 175, 150)),
    "vendor_stall": ((2.40, 1.65, 2.15), 20, (50, 120, 200)),
    "handcart":     ((2.20, 1.15, 1.05), 20, (170, 130, 70)),
    "fallen_tree":  ((3.80, 1.30, 1.05),  9, (60, 110, 40)),
    "parked_wagon": ((13.50, 2.85, 3.85), 17, (110, 80, 75)),
}

_ANIMATED_CLASSES = frozenset({"pedestrian", "track_worker", "cow", "goat"})


def default_bd_specs(n_frames: int = 60) -> List[BDSceneSpec]:
    """12 diverse Bangladesh railway scenes (prototype12 preset)."""
    return [
        BDSceneSpec(1, "dhaka", 1, "dual", 0.0015, n_frames, 101,
                    static_obs=[("vendor_stall", 42.0, 2.4), ("vendor_stall", 78.0, -2.5)],
                    dynamic_obs=[("pedestrian", 55.0, 0.3, -0.4, -0.15), ("rickshaw", 92.0, -3.5, 0.0, 1.6)]),
        BDSceneSpec(2, "dhaka", 1, "broad", -0.0020, n_frames, 102,
                    static_obs=[("vendor_stall", 35.0, -2.2)],
                    dynamic_obs=[("pedestrian", 48.0, -1.2, -0.2, 0.45), ("pedestrian", 74.0, 0.2, -0.5, 0.0)]),
        BDSceneSpec(3, "dhaka", 2, "meter", 0.0025, n_frames, 103,
                    static_obs=[("vendor_stall", 60.0, 1.9), ("fallen_tree", 95.0, 0.1)],
                    dynamic_obs=[("cng", 82.0, 4.0, 0.0, -1.5)]),
        BDSceneSpec(4, "crossing", 3, "broad", 0.0005, n_frames, 104,
                    static_obs=[],
                    dynamic_obs=[("cng", 65.0, -5.0, 0.0, 2.2), ("rickshaw", 68.0, 4.5, 0.0, -1.8), ("pedestrian", 62.0, 0.6, 0.0, -0.3)]),
        BDSceneSpec(5, "crossing", 3, "dual", -0.0010, n_frames, 105,
                    static_obs=[("vendor_stall", 50.0, -3.1)],
                    dynamic_obs=[("bus", 78.0, 7.0, 0.0, -2.5), ("pedestrian", 72.0, -1.0, 0.1, 0.5)]),
        BDSceneSpec(6, "crossing", 4, "meter", 0.0018, n_frames, 106,
                    static_obs=[],
                    dynamic_obs=[("rickshaw", 54.0, -3.8, 0.0, 1.6), ("cng", 90.0, 3.5, 0.0, -1.4)]),
        BDSceneSpec(7, "floodplain", 5, "broad", -0.0012, n_frames, 107,
                    static_obs=[("fallen_tree", 85.0, -0.4)],
                    dynamic_obs=[("cow", 46.0, 0.2, -0.1, -0.2), ("goat", 62.0, -1.1, 0.2, 0.3)]),
        BDSceneSpec(8, "floodplain", 5, "meter", 0.0022, n_frames, 108,
                    static_obs=[],
                    dynamic_obs=[("cow", 58.0, -0.5, 0.0, 0.25), ("cow", 61.0, 0.8, 0.0, -0.1), ("pedestrian", 80.0, 1.8, -0.3, -0.2)]),
        BDSceneSpec(9, "floodplain", 6, "dual", 0.0000, n_frames, 109,
                    static_obs=[("vendor_stall", 70.0, 2.8)],
                    dynamic_obs=[("goat", 44.0, 0.0, 0.1, 0.2), ("pedestrian", 88.0, -2.0, 0.0, 0.6)]),
        BDSceneSpec(10, "monsoon", 7, "broad", 0.0020, n_frames, 110,
                    static_obs=[("fallen_tree", 52.0, 0.1), ("fallen_tree", 96.0, -0.8)],
                    dynamic_obs=[("pedestrian", 70.0, 0.4, -0.3, 0.0)],
                    weather="monsoon_rain"),
        BDSceneSpec(11, "monsoon", 7, "meter", -0.0025, n_frames, 111,
                    static_obs=[("fallen_tree", 64.0, -0.2)],
                    dynamic_obs=[("cow", 49.0, 0.5, 0.0, -0.25), ("rickshaw", 88.0, -4.0, 0.0, 1.4)],
                    weather="monsoon_rain"),
        BDSceneSpec(12, "monsoon", 8, "dual", 0.0010, n_frames, 112,
                    static_obs=[("fallen_tree", 45.0, 0.3), ("vendor_stall", 82.0, 2.6)],
                    dynamic_obs=[("cng", 68.0, 3.2, 0.0, -1.2)],
                    weather="monsoon_rain"),
    ]


def _resolve_weather(spec: BDSceneSpec) -> str:
    if spec.env == "monsoon" and spec.weather == "clear_day":
        return "monsoon_rain"
    return spec.weather


def _contiguous_intervals(indices: Sequence[int]) -> List[dict]:
    if not indices:
        return []
    ivs = []
    start = prev = indices[0]
    for x in indices[1:]:
        if x == prev + 1:
            prev = x
        else:
            ivs.append({"frame_start": start, "frame_end": prev})
            start = prev = x
    ivs.append({"frame_start": start, "frame_end": prev})
    return ivs


def generate_bd_scene(spec: BDSceneSpec, out_root: Path) -> Path:
    """Generate one complete Bangladesh-specific 3D PBR scene in OpenLABEL + PCD + PNG format."""
    rng = np.random.default_rng(spec.seed)
    weather = _resolve_weather(spec)
    n_stat = len(spec.static_obs)
    n_dyn = len(spec.dynamic_obs)
    folder_name = f"{spec.scene_id:03d}_{spec.env}_{spec.path_id:02d}_{n_stat:02d}_{n_dyn:02d}"
    base_dir = (out_root / f"BD_Rail24_part_{spec.part:02d}") if spec.part is not None else out_root
    scene_dir = base_dir / folder_name
    for s in ("tele15", "pandar64", "camera"):
        (scene_dir / "streams" / s).mkdir(parents=True, exist_ok=True)

    gauge = GAUGE_WIDTHS[spec.gauge_type]
    half_g = gauge / 2.0
    ego_speed_mps = spec.ego_speed_mps
    dt_s = 0.05  # 20 Hz
    base_ts = 1731560000000 + spec.scene_id * 100000

    # Build 3D corridor meshes once per scene and load into Vulkan renderer + RaycastingScene
    corridor_meshes = build_corridor_scene_meshes(
        spec.env,
        spec.curvature,
        gauge,
        spec.gauge_type,
        spec.has_siding,
        spec.bridge_style,
        seed=spec.seed,
    )
    renderer = PBRSceneRenderer.get()
    renderer.setup_scene(corridor_meshes, spec.env, weather, bridge_style=spec.bridge_style)
    static_rc = StaticRaycastScene(corridor_meshes)

    objects_meta: Dict[str, dict] = {
        "0": {"name": "ego_train", "type": "train"},
        "1": {
            "name": "left_rail", "type": "rail",
            "frame_intervals": [{"frame_start": 0, "frame_end": spec.n_frames - 1}],
            "object_data_pointers": {"rail_poly3d": {"type": "poly3d", "frame_intervals": [{"frame_start": 0, "frame_end": spec.n_frames - 1}]}},
        },
        "2": {
            "name": "right_rail", "type": "rail",
            "frame_intervals": [{"frame_start": 0, "frame_end": spec.n_frames - 1}],
            "object_data_pointers": {"rail_poly3d": {"type": "poly3d", "frame_intervals": [{"frame_start": 0, "frame_end": spec.n_frames - 1}]}},
        },
    }
    if spec.gauge_type == "dual":
        objects_meta["3"] = {
            "name": "middle_rail", "type": "rail",
            "frame_intervals": [{"frame_start": 0, "frame_end": spec.n_frames - 1}],
            "object_data_pointers": {"rail_poly3d": {"type": "poly3d", "frame_intervals": [{"frame_start": 0, "frame_end": spec.n_frames - 1}]}},
        }

    obs_list = []
    uid_counter = 100
    for cls, s0, lat0 in spec.static_obs:
        uid = str(uid_counter)
        uid_counter += 1
        obs_list.append((uid, cls, s0, lat0, 0.0, 0.0, False))
    for cls, s0, lat0, vs, vlat in spec.dynamic_obs:
        uid = str(uid_counter)
        uid_counter += 1
        obs_list.append((uid, cls, s0, lat0, vs, vlat, True))

    # Cache rigid obstacle meshes once per scene
    rigid_meshes: Dict[str, object] = {}
    for uid, cls, *_ in obs_list:
        if cls not in _ANIMATED_CLASSES:
            size_tup, _, _ = OBSTACLE_SPECS[cls]
            rigid_meshes[uid] = build_obstacle_mesh(cls, size_tup, frame_idx=0)

    uid_frames: Dict[str, List[int]] = {o[0]: [] for o in obs_list}
    uid_meta_info: Dict[str, Tuple[str, str]] = {o[0]: (f"{o[1]}_{o[0]}", o[1]) for o in obs_list}
    frames_dict: Dict[str, dict] = {}
    max_vis_r = 85.0 if weather == "winter_fog" else (140.0 if weather == "monsoon_rain" else 160.0)

    for fi in range(spec.n_frames):
        t_s = fi * dt_s
        ts_ms = base_ts + fi * int(dt_s * 1000)
        s_ego = ego_speed_mps * t_s
        ex, ey, eyaw = _track_center_world(np.array([s_ego]), spec.curvature)
        ex, ey, eyaw = float(ex[0]), float(ey[0]), float(eyaw[0])

        T_ego_to_odom = np.eye(4)
        T_ego_to_odom[:3, :3] = geo.euler_to_R(0.0, 0.0, eyaw)
        T_ego_to_odom[:3, 3] = [ex, ey, EGO_Z]
        T_odom_to_ego = geo.invert(T_ego_to_odom)

        s_pts = s_ego + np.arange(0.0, 164.0, 4.0)
        wx, wy, wyaw = _track_center_world(s_pts, spec.curvature)
        nx, ny = -np.sin(wyaw), np.cos(wyaw)
        l_w = np.column_stack([wx + half_g * nx, wy + half_g * ny, np.full_like(wx, EGO_Z - 1.33)])
        r_w = np.column_stack([wx - half_g * nx, wy - half_g * ny, np.full_like(wx, EGO_Z - 1.33)])

        rails_ego = {
            "left_rail": geo.transform_points(T_odom_to_ego, l_w),
            "right_rail": geo.transform_points(T_odom_to_ego, r_w),
        }
        if spec.gauge_type == "dual":
            m_off = -half_g + 1.000
            m_w = np.column_stack([wx + m_off * nx, wy + m_off * ny, np.full_like(wx, EGO_Z - 1.33)])
            rails_ego["middle_rail"] = geo.transform_points(T_odom_to_ego, m_w)

        frame_objs: Dict[str, dict] = {
            "1": {"object_data": {"poly3d": [{"name": "rail_poly3d", "coordinate_system": "tele15",
                                              "val": rails_ego["left_rail"].ravel().tolist()}]}},
            "2": {"object_data": {"poly3d": [{"name": "rail_poly3d", "coordinate_system": "tele15",
                                              "val": rails_ego["right_rail"].ravel().tolist()}]}},
        }
        if "middle_rail" in rails_ego:
            frame_objs["3"] = {"object_data": {"poly3d": [{"name": "rail_poly3d", "coordinate_system": "tele15",
                                                           "val": rails_ego["middle_rail"].ravel().tolist()}]}}

        dyn_entries = []
        dyn_render = []
        active_meta: Dict[str, Tuple[str, np.ndarray, bool, bool]] = {}

        for uid, cls, s0, lat0, vs, vlat, is_dyn in obs_list:
            s_cur = s0 + vs * t_s
            lat_cur = lat0 + vlat * t_s
            ox, oy, oyaw = _track_center_world(np.array([s_cur]), spec.curvature)
            ox, oy, oyaw = float(ox[0] - lat_cur * np.sin(oyaw[0])), float(oy[0] + lat_cur * np.cos(oyaw[0])), float(oyaw[0])
            size_tup, sem_tag, _ = OBSTACLE_SPECS[cls]
            size = np.array(size_tup, dtype=np.float64)

            on_platform = (
                spec.env == "station"
                and -4.0 <= s_cur <= 156.0
                and (lat_cur <= -2.15 or (not spec.has_siding and lat_cur >= 2.15))
            )
            z_base = -0.52 if on_platform else -1.55
            c_world = np.array([ox, oy, EGO_Z + z_base + size[2] / 2.0], dtype=np.float64)
            c_ego = geo.transform_points(T_odom_to_ego, c_world[None, :])[0]
            r_ego = float(np.hypot(c_ego[0], c_ego[1]))
            if not (2.5 <= c_ego[0] <= 155.0 and abs(c_ego[1]) <= 26.0 and r_ego <= max_vis_r):
                continue

            rel_yaw = oyaw - eyaw
            val = np.array([c_ego[0], c_ego[1], c_ego[2], 0.0, 0.0, rel_yaw, size[0], size[1], size[2]], dtype=np.float64)
            dangerous = bool(abs(lat_cur) - size[1] / 2.0 <= half_g + 1.2)

            if uid in rigid_meshes:
                mesh_local = copy.deepcopy(rigid_meshes[uid])
            else:
                mesh_local = build_obstacle_mesh(cls, size_tup, frame_idx=fi)

            # Orient lateral-moving actors smoothly toward their travel direction if crossing
            actor_yaw = oyaw
            if cls in _ANIMATED_CLASSES and abs(vlat) > 0.12:
                actor_yaw = oyaw + float(np.arctan2(vlat, max(0.05, vs) if vs >= 0 else vs))

            T_obs_to_odom = np.eye(4)
            T_obs_to_odom[:3, :3] = geo.euler_to_R(0.0, 0.0, actor_yaw)
            T_obs_to_odom[:3, 3] = c_world
            mesh_odom = mesh_local.transform(T_obs_to_odom)

            dyn_entries.append((int(uid), sem_tag, mesh_odom, c_ego))
            dyn_render.append((f"obs_{uid}", mesh_odom))
            active_meta[uid] = (cls, val, is_dyn, dangerous)

        pcd_p64, pcd_t15, vis_p64, vis_t15 = raycast_frame_lidars(
            static_rc, dyn_entries, T_ego_to_odom, weather, rng
        )
        write_pcd(scene_dir / "streams" / "pandar64" / f"{ts_ms}.pcd", pcd_p64, binary=True)
        write_pcd(scene_dir / "streams" / "tele15" / f"{ts_ms}.pcd", pcd_t15, binary=True)

        for uid, (cls, val, is_dyn, dangerous) in active_meta.items():
            uid_int = int(uid)
            cuboids_entry = []
            if uid_int in vis_p64:
                cuboids_entry.append({"name": "cuboid_3d_pandar64", "coordinate_system": "pandar64", "val": val.tolist()})
            if uid_int in vis_t15:
                cuboids_entry.append({"name": "cuboid_3d_tele15", "coordinate_system": "tele15", "val": val.tolist()})
            if cuboids_entry:
                uid_frames[uid].append(fi)
                frame_objs[uid] = {
                    "object_data": {
                        "text": [{"name": "class", "val": cls}],
                        "cuboid": cuboids_entry,
                        "boolean": [{"name": "dynamic", "val": is_dyn}, {"name": "dangerous", "val": dangerous}],
                    }
                }

        img_bgr = renderer.render_frame(T_ego_to_odom, dyn_render, weather, rng)
        cv2.imwrite(str(scene_dir / "streams" / "camera" / f"{ts_ms}.png"), img_bgr)

        frames_dict[str(fi)] = {
            "frame_properties": {
                "transforms": {"ego_train_to_odom": {
                    "src": "ego_train", "dst": "odom",
                    "transform_src_to_dst": {"matrix4x4": T_ego_to_odom.ravel().tolist()},
                    "odometry_xyzypr": [ex, ey, EGO_Z, eyaw, 0.0, 0.0],
                }},
                "streams": {
                    "tele15": {"stream_properties": {"uri": f"streams/tele15/{ts_ms}.pcd", "sync": {}}},
                    "pandar64": {"stream_properties": {"uri": f"streams/pandar64/{ts_ms}.pcd", "sync": {}}},
                    "camera": {"stream_properties": {"uri": f"streams/camera/{ts_ms}.png", "sync": {}}},
                },
            },
            "objects": frame_objs,
        }

    for uid, f_list in uid_frames.items():
        if f_list:
            name, cls_type = uid_meta_info[uid]
            objects_meta[uid] = {
                "name": name,
                "type": cls_type,
                "frame_intervals": _contiguous_intervals(f_list),
            }

    I4 = np.eye(4).ravel().tolist()
    ol = {
        "openlabel": {
            "metadata": {
                "schema_version": "1.0.0",
                "dataset": "BD-Rail24",
                "version": "3.0-pbr",
                "gauge_type": spec.gauge_type,
                "gauge_m": gauge,
                "corridor": spec.env,
                "weather": weather,
                "split": spec.split,
                "has_siding": spec.has_siding,
                "bridge_style": spec.bridge_style if spec.env == "bridge" else None,
            },
            "coordinate_systems": {
                "odom": {"type": "scene_cs", "parent": "", "children": ["ego_train"]},
                "ego_train": {"type": "local_cs", "parent": "odom", "children": ["tele15", "pandar64", "camera"],
                              "pose_wrt_parent": {"matrix4x4": I4}},
                "tele15": {"type": "sensor_cs", "parent": "ego_train", "children": [], "pose_wrt_parent": {"matrix4x4": I4}},
                "pandar64": {"type": "sensor_cs", "parent": "ego_train", "children": [], "pose_wrt_parent": {"matrix4x4": I4}},
                "camera": {"type": "sensor_cs", "parent": "ego_train", "children": [],
                           "pose_wrt_parent": {"matrix4x4": CAM_POSE_WRT_EGO.ravel().tolist()}},
            },
            "objects": objects_meta,
            "streams": {
                "tele15": {"description": "lidar", "uri": "", "type": "lidar",
                           "stream_properties": {"intrinsics_custom": {"lidar_type": "Risley_prism", "name": "tele"}}},
                "pandar64": {"description": "lidar", "uri": "", "type": "lidar",
                             "stream_properties": {"intrinsics_custom": {"lidar_type": "Surround", "name": "pandar64"}}},
                "camera": {"description": "pinhole_camera", "uri": "", "type": "camera",
                           "stream_properties": {"intrinsics_pinhole": {
                               "width_px": CAMERA_W, "height_px": CAMERA_H,
                               "camera_matrix_3x4": CAMERA_K.ravel().tolist(),
                               "distortion_coeffs_1xN": [],
                           }}},
            },
            "frames": frames_dict,
            "frame_intervals": [{"frame_start": 0, "frame_end": spec.n_frames - 1}],
        }
    }
    (scene_dir / f"{folder_name}.json").write_text(json.dumps(ol))
    return scene_dir


def _init_worker() -> None:
    cv2.setNumThreads(1)


def _scene_worker(args: Tuple[BDSceneSpec, Path]) -> Path:
    spec, out_root = args
    return generate_bd_scene(spec, out_root)


def generate_bd_dataset(
    out_root: Path,
    n_frames: Optional[int] = None,
    preset: str = "full100",
    jobs: int = 8,
    progress: bool = True,
) -> List[Path]:
    """Generate the BD-Rail24 v3.0 dataset under ``out_root`` using spawned Vulkan workers."""
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    if preset == "prototype12":
        specs = default_bd_specs(n_frames=n_frames if n_frames is not None else 60)
    elif preset == "full100":
        specs = build_bd100_catalog(n_frames_override=n_frames)
    else:
        raise ValueError(f"Unknown BD-Rail24 preset {preset!r}; expected 'full100' or 'prototype12'")

    if jobs <= 1 or len(specs) <= 2:
        it = specs
        if progress:
            from tqdm import tqdm
            it = tqdm(specs, desc=f"generate BD-Rail24 ({preset})")
        dirs = [generate_bd_scene(s, out_root) for s in it]
    else:
        max_workers = min(jobs, 8, len(specs), os.cpu_count() or 4)
        mp_ctx = multiprocessing.get_context("spawn")
        with mp_ctx.Pool(processes=max_workers, initializer=_init_worker) as pool:
            it = pool.imap(_scene_worker, [(s, out_root) for s in specs])
            if progress:
                from tqdm import tqdm
                it = tqdm(it, total=len(specs), desc=f"generate BD-Rail24 ({preset})")
            dirs = list(it)

    write_bd_info(specs, out_root)
    return dirs
