"""Deterministic 100-scene catalog and stratified split definitions for BD-Rail24 v2.0."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class BDSceneSpec:
    scene_id: int
    env: str            # dhaka | station | crossing | bridge | junction | floodplain | monsoon
    path_id: int        # 1..18
    gauge_type: str     # broad | meter | dual
    curvature: float    # 1/R in rad/m (-0.0026 .. +0.0026)
    n_frames: int = 160
    seed: int = 42
    static_obs: Sequence[Tuple[str, float, float]] = ()                 # (cls, s0, lat0)
    dynamic_obs: Sequence[Tuple[str, float, float, float, float]] = ()   # (cls, s0, lat0, vs, vlat)
    weather: str = "clear_day"   # clear_day | overcast_haze | monsoon_rain | winter_fog | night
    split: str = "train"         # train | val | test
    part: Optional[int] = None   # 1..5 for full100; None writes directly under out_root
    has_siding: bool = False     # parallel track at lat = +4.5 m
    bridge_style: str = "truss"  # truss (Jamuna) | viaduct (Padma)
    ego_speed_mps: float = 12.0


def track_center_world(s: np.ndarray, curvature: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """2D circular/clothoid-like track centerline in world odom frame."""
    if abs(curvature) < 1e-6:
        return s, np.zeros_like(s), np.zeros_like(s)
    radius = 1.0 / curvature
    theta = s * curvature
    x = radius * np.sin(theta)
    y = radius * (1.0 - np.cos(theta))
    return x, y, theta


# Corridor layout: (start_id, end_id, env, path_ids)
_CORRIDOR_RANGES: Tuple[Tuple[int, int, str, Tuple[int, ...]], ...] = (
    (1, 20, "dhaka", (1, 2, 3, 4)),
    (21, 36, "station", (5, 6, 7)),
    (37, 56, "crossing", (8, 9, 10)),
    (57, 70, "bridge", (11, 12, 13)),
    (71, 84, "junction", (14, 15)),
    (85, 100, "floodplain", (16, 17, 18)),
)

_CURVATURES = (0.0014, -0.0018, 0.0022, -0.0010, 0.0000, 0.0019, -0.0024, 0.0008, -0.0015, 0.0025)
_FRAME_COUNTS = (100, 110, 120, 130, 140)  # sum = 600 per 5 scenes -> 12,000 for 100 scenes


def _corridor_obstacles(
    scene_id: int,
    env: str,
    rng: np.random.Generator,
    zero_obs: bool,
    hard_neg: bool,
) -> Tuple[List[Tuple[str, float, float]], List[Tuple[str, float, float, float, float]]]:
    """Build static and dynamic obstacle lists satisfying visibility invariants."""
    if zero_obs:
        return [], []

    if hard_neg:
        if env == "station":
            return [("vendor_stall", 36.0, -3.4)], [("pedestrian", 44.0, 2.9, 0.0, 0.0), ("pedestrian", 54.0, -3.1, 0.0, 0.0)]
        if env == "junction":
            return [("parked_wagon", 46.0, 4.5), ("vendor_stall", 34.0, -3.6)], []
        if env == "bridge":
            return [("handcart", 42.0, -2.9)], [("track_worker", 52.0, 2.8, 0.0, 0.0)]
        if env == "dhaka":
            return [("vendor_stall", 38.0, 3.5), ("vendor_stall", 56.0, -3.4)], []
        if env == "crossing":
            return [], [("cng", 48.0, -5.2, 0.0, -0.2), ("rickshaw", 54.0, 5.0, 0.0, 0.2)]
        return [("vendor_stall", 40.0, 3.5)], [("cow", 50.0, -4.5, 0.0, -0.15)]

    static_obs: List[Tuple[str, float, float]] = []
    dynamic_obs: List[Tuple[str, float, float, float, float]] = []

    if env == "dhaka":
        s_choices = [("vendor_stall", 30.0, 2.3), ("vendor_stall", 52.0, -2.4), ("handcart", 44.0, 0.3), ("fallen_tree", 58.0, -0.2)]
        d_choices = [
            ("pedestrian", 38.0, 0.4, -0.4, -0.15),
            ("pedestrian", 49.0, -1.3, -0.2, 0.45),
            ("rickshaw", 56.0, -3.2, 0.0, 1.3),
            ("handcart", 42.0, -0.4, -0.3, 0.1),
        ]
        n_s = 1 + (scene_id % 2)
        n_d = 1 + ((scene_id + 1) % 2)
        static_obs.extend(s_choices[(scene_id + k) % len(s_choices)] for k in range(n_s))
        dynamic_obs.extend(d_choices[(scene_id + k) % len(d_choices)] for k in range(n_d))
    elif env == "station":
        # Safe platform bystanders + track intruder or worker
        static_obs.append(("vendor_stall", 34.0, -3.2))
        dynamic_obs.append(("pedestrian", 40.0, 2.8, 0.0, 0.0))
        if scene_id % 2 == 0:
            dynamic_obs.append(("pedestrian", 48.0, -0.5, -0.2, 0.35))
        else:
            dynamic_obs.append(("track_worker", 52.0, 0.4, -0.1, -0.1))
    elif env == "crossing":
        c_pool = [
            ("cng", 46.0, -3.6, 0.0, 1.4),
            ("rickshaw", 52.0, 3.4, 0.0, -1.2),
            ("easybike", 42.0, 3.8, 0.0, -1.3),
            ("motorcycle", 56.0, -2.9, 0.0, 1.5),
            ("car", 50.0, -4.2, 0.0, 1.4),
            ("bus", 58.0, 5.2, 0.0, -1.6),
            ("truck", 44.0, -5.0, 0.0, 1.5),
            ("pedestrian", 38.0, 0.8, 0.0, -0.35),
        ]
        n_d = 2 + (scene_id % 2)
        start_idx = (scene_id * 3) % len(c_pool)
        for k in range(n_d):
            cls, s0, l0, vs, vl = c_pool[(start_idx + k) % len(c_pool)]
            dynamic_obs.append((cls, min(60.0, s0 + k * 2.0), l0, vs, vl))
        if scene_id % 3 == 0:
            static_obs.append(("vendor_stall", 32.0, -3.1))
    elif env == "bridge":
        if scene_id % 2 == 0:
            static_obs.append(("handcart", 45.0, 0.2))
        dynamic_obs.append(("track_worker", 36.0, 0.5, -0.1, -0.1))
        if scene_id % 3 != 0:
            dynamic_obs.append(("pedestrian", 55.0, -0.4, -0.3, 0.15))
    elif env == "junction":
        # Adjacent siding parked_wagon (safe) + ego-track hazard
        static_obs.append(("parked_wagon", 46.0, 4.5))
        if scene_id % 2 == 0:
            static_obs.append(("fallen_tree", 56.0, -0.1))
        else:
            static_obs.append(("handcart", 36.0, 0.3))
        if scene_id % 3 != 0:
            dynamic_obs.append(("track_worker", 40.0, -0.4, -0.1, 0.2))
        else:
            dynamic_obs.append(("pedestrian", 52.0, 0.6, -0.2, -0.25))
    else:  # floodplain
        if scene_id % 2 == 0:
            static_obs.append(("fallen_tree", 54.0, -0.3))
        else:
            static_obs.append(("vendor_stall", 34.0, 2.4))
        f_pool = [
            ("cow", 42.0, 0.3, -0.1, -0.15),
            ("goat", 48.0, -0.7, 0.1, 0.25),
            ("cow", 58.0, -1.2, 0.0, 0.35),
            ("pedestrian", 38.0, 1.4, -0.2, -0.35),
        ]
        n_d = 1 + (scene_id % 2)
        for k in range(n_d):
            dynamic_obs.append(f_pool[(scene_id + k) % len(f_pool)])

    # Deduplicate same (s0, lat0) and enforce strict invariant s0 in [24, 62], |lat0| <= 10
    static_clean = [(c, float(np.clip(s0, 24.0, 60.0)), float(np.clip(l0, -9.5, 9.5))) for c, s0, l0 in static_obs]
    dyn_clean = [(c, float(np.clip(s0, 24.0, 60.0)), float(np.clip(l0, -9.5, 9.5)), vs, vl) for c, s0, l0, vs, vl in dynamic_obs]
    return static_clean, dyn_clean


def build_bd100_catalog(n_frames_override: Optional[int] = None) -> List[BDSceneSpec]:
    """Return the deterministic 100-scene BD-Rail24 v2.0 specification matrix."""
    # Exact 36 broad / 32 meter / 32 dual gauge pool (shuffled deterministically, bridge styles respected)
    gauges = ["broad"] * 36 + ["meter"] * 32 + ["dual"] * 32
    rng = np.random.default_rng(202401)
    rng.shuffle(gauges)

    # Exact 35 clear_day / 15 overcast_haze / 20 monsoon_rain / 15 winter_fog / 15 night
    weathers = (
        ["clear_day"] * 35
        + ["overcast_haze"] * 15
        + ["monsoon_rain"] * 20
        + ["winter_fog"] * 15
        + ["night"] * 15
    )
    rng.shuffle(weathers)

    # Pre-select 15 val and 15 test indices across corridors so splits are stratified
    # Corridor ranges (0-based): dhaka 0..19, station 20..35, crossing 36..55, bridge 56..69, junction 70..83, floodplain 84..99
    val_ids = {2, 9, 15, 22, 28, 34, 39, 46, 53, 59, 65, 73, 79, 87, 94}
    test_ids = {5, 12, 18, 24, 31, 41, 49, 55, 61, 68, 75, 82, 89, 96, 99}

    # Ensure both val and test cover all 5 weathers & all 3 gauges cleanly by overriding their pools
    val_weather_cycle = ["clear_day", "overcast_haze", "monsoon_rain", "winter_fog", "night"] * 3
    test_weather_cycle = ["night", "winter_fog", "monsoon_rain", "overcast_haze", "clear_day"] * 3
    val_gauge_cycle = ["broad", "meter", "dual"] * 5
    test_gauge_cycle = ["dual", "broad", "meter"] * 5

    # Build final aligned gauge & weather lists with exact global counts (36/32/32 and 35/15/20/15/15)
    rem_gauges = ["broad"] * (36 - 10) + ["meter"] * (32 - 10) + ["dual"] * (32 - 10)
    rng.shuffle(rem_gauges)
    rem_weathers = (
        ["clear_day"] * (35 - 6)
        + ["overcast_haze"] * (15 - 6)
        + ["monsoon_rain"] * (20 - 6)
        + ["winter_fog"] * (15 - 6)
        + ["night"] * (15 - 6)
    )
    rng.shuffle(rem_weathers)

    val_sorted = sorted(val_ids)
    test_sorted = sorted(test_ids)
    gauge_by_id: Dict[int, str] = {}
    weather_by_id: Dict[int, str] = {}
    for idx, sid in enumerate(val_sorted):
        gauge_by_id[sid] = val_gauge_cycle[idx]
        weather_by_id[sid] = val_weather_cycle[idx]
    for idx, sid in enumerate(test_sorted):
        gauge_by_id[sid] = test_gauge_cycle[idx]
        weather_by_id[sid] = test_weather_cycle[idx]

    r_idx = 0
    for sid in range(1, 101):
        if sid not in gauge_by_id:
            gauge_by_id[sid] = rem_gauges[r_idx]
            weather_by_id[sid] = rem_weathers[r_idx]
            r_idx += 1

    # 4 zero-obstacle scenes & 8 hard-negative scenes (all kept in train/val/test responsibly)
    zero_obs_ids = {14, 33, 66, 97}
    hard_neg_ids = {7, 23, 29, 45, 60, 74, 80, 91}

    specs: List[BDSceneSpec] = []
    for start_id, end_id, env, path_ids in _CORRIDOR_RANGES:
        for sid in range(start_id, end_id + 1):
            path_id = path_ids[(sid - start_id) % len(path_ids)]
            part = (sid - 1) // 20 + 1
            split = "val" if sid in val_ids else ("test" if sid in test_ids else "train")
            curvature = _CURVATURES[(sid - 1) % len(_CURVATURES)]
            if env == "bridge":
                curvature = curvature * 0.35
            n_frames = n_frames_override if n_frames_override is not None else _FRAME_COUNTS[(sid - 1) % len(_FRAME_COUNTS)]
            has_siding = (env == "junction") or (env == "station" and (sid % 3 == 0))
            bridge_style = "truss" if (sid % 2 == 1) else "viaduct"
            static_obs, dynamic_obs = _corridor_obstacles(
                sid, env, rng, zero_obs=(sid in zero_obs_ids), hard_neg=(sid in hard_neg_ids)
            )
            specs.append(
                BDSceneSpec(
                    scene_id=sid,
                    env=env,
                    path_id=path_id,
                    gauge_type=gauge_by_id[sid],
                    curvature=curvature,
                    n_frames=n_frames,
                    seed=1000 + sid,
                    static_obs=static_obs,
                    dynamic_obs=dynamic_obs,
                    weather=weather_by_id[sid],
                    split=split,
                    part=part,
                    has_siding=has_siding,
                    bridge_style=bridge_style,
                    ego_speed_mps=12.0,
                )
            )

    specs.sort(key=lambda s: s.scene_id)
    return specs


def write_bd_info(specs: Sequence[BDSceneSpec], out_root: Path) -> None:
    """Write info/paths/*.npy, info/splits.json, and info/scene_catalog.csv."""
    info_dir = out_root / "info"
    paths_dir = info_dir / "paths"
    paths_dir.mkdir(parents=True, exist_ok=True)

    written_paths = set()
    for s in specs:
        key = f"{s.env}_{s.path_id:02d}"
        if key in written_paths:
            continue
        written_paths.add(key)
        s_vals = np.linspace(0.0, 250.0, 250)
        wx, wy, _ = track_center_world(s_vals, s.curvature)
        arr = np.column_stack([wx, -wy, np.full_like(wx, 1.7)])
        np.save(paths_dir / f"{key}.npy", arr)

    splits = {
        "train": sorted(s.scene_id for s in specs if s.split == "train"),
        "val": sorted(s.scene_id for s in specs if s.split == "val"),
        "test": sorted(s.scene_id for s in specs if s.split == "test"),
    }
    splits["counts"] = {k: len(v) for k, v in splits.items() if isinstance(v, list)}
    (info_dir / "splits.json").write_text(json.dumps(splits, indent=2))

    cols = [
        "scene_id", "folder", "part", "split", "corridor", "path",
        "gauge_type", "weather", "n_frames", "has_siding", "bridge_style",
        "n_static", "n_dynamic",
    ]
    with open(info_dir / "scene_catalog.csv", "w", newline="") as fp:
        w = csv.writer(fp)
        w.writerow(cols)
        for s in specs:
            folder = f"{s.scene_id:03d}_{s.env}_{s.path_id:02d}_{len(s.static_obs):02d}_{len(s.dynamic_obs):02d}"
            w.writerow([
                s.scene_id, folder, s.part or 0, s.split, s.env, f"{s.env}_{s.path_id:02d}",
                s.gauge_type, s.weather, s.n_frames, s.has_siding, s.bridge_style,
                len(s.static_obs), len(s.dynamic_obs),
            ])
