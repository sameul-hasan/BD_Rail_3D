"""Bridge exporting SOSDaR24 scenes to Remotion JSON manifests and synchronized video streams."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np

from . import geometry as geo
from . import viz
from .openlabel import Annotation, Frame, Scene

# Set MPLCONFIGDIR early for headless environments
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

PathLike = Union[str, os.PathLike]


def probe_browser_executable(preferred: Optional[str] = None) -> Optional[str]:
    """Probe for an existing, executable Chrome/Chromium binary on disk.

    If preferred path does not exist on disk, probes alternatives in standard locations and PATH:
    /usr/bin/google-chrome, /usr/bin/google-chrome-stable, /usr/bin/chromium-browser,
    /usr/bin/chromium, shutil.which('google-chrome'), and shutil.which('chromium').
    """
    if preferred:
        p = Path(preferred)
        try:
            if p.is_file() and os.access(p, os.X_OK):
                return str(p.resolve())
        except (OSError, ValueError):
            pass

    env_browser = os.environ.get("REMOTION_BROWSER_EXECUTABLE")
    if env_browser:
        p = Path(env_browser)
        try:
            if p.is_file() and os.access(p, os.X_OK):
                return str(p.resolve())
        except (OSError, ValueError):
            pass

    candidates = [
        "/usr/bin/google-chrome",
        "/usr/bin/google-chrome-stable",
        "/usr/bin/chromium-browser",
        "/usr/bin/chromium",
        shutil.which("google-chrome"),
        shutil.which("chromium"),
    ]

    for cand in candidates:
        if cand:
            p = Path(cand)
            try:
                if p.is_file() and os.access(p, os.X_OK):
                    return str(p.resolve())
            except (OSError, ValueError):
                continue

    return None


def default_remotion_dir() -> Path:
    """Find the remotion React project directory."""
    cwd_dir = Path.cwd() / "remotion"
    if (cwd_dir / "package.json").exists():
        return cwd_dir.resolve()
    repo_dir = Path(__file__).resolve().parent.parent.parent / "remotion"
    if (repo_dir / "package.json").exists():
        return repo_dir.resolve()
    return cwd_dir.resolve()


def default_export_dir(scene: Scene, remotion_dir: Optional[Path] = None) -> Path:
    """Default export directory under remotion/public/scenes/<scene_id>."""
    rdir = remotion_dir or default_remotion_dir()
    if hasattr(scene, "info") and scene.info and isinstance(getattr(scene.info, "id", None), int):
        scene_id = f"{scene.info.id:03d}"
    elif hasattr(scene, "name") and isinstance(getattr(scene, "name", None), str):
        scene_id = str(scene.name)[:3]
    else:
        scene_id = "000"
    return rdir / "public" / "scenes" / scene_id


# Normalization mapping for environment objects, road elements, and obstacles
ENVIRONMENT_CLASS_MAPPING: Dict[str, str] = {
    # Road signs / signals
    "road_sign": "road_sign",
    "traffic_sign": "road_sign",
    "sign": "road_sign",
    "signals": "road_sign",
    "signal": "road_sign",
    "traffic_light": "road_sign",
    # Buildings & structures
    "building": "building",
    "structure": "building",
    "station": "building",
    "platform": "building",
    "house": "building",
    "vendor_stall": "building",
    # Overbridges
    "overbridge": "overbridge",
    "bridge": "overbridge",
    "flyover": "overbridge",
    "footbridge": "overbridge",
    # Humans / pedestrians
    "pedestrian": "pedestrian",
    "human": "pedestrian",
    "person": "pedestrian",
    "worker": "pedestrian",
    "track_worker": "pedestrian",
    # Cattle / animals
    "cattle": "cattle",
    "animal": "cattle",
    "cow": "cattle",
    "goat": "cattle",
    "livestock": "cattle",
    "horse": "cattle",
    "dog": "cattle",
    # Trees & vegetation
    "tree": "tree",
    "vegetation": "tree",
    "bush": "tree",
    "forest": "tree",
    "fallen_tree": "tree",
    # Infrastructure poles
    "pole": "pole",
    "catenary_pole": "pole",
    # Vehicles
    "vehicle": "vehicle",
    "car": "vehicle",
    "truck": "vehicle",
    "bus": "vehicle",
    "rickshaw": "vehicle",
    "cng": "vehicle",
    "easybike": "vehicle",
    "motorcycle": "vehicle",
    "train": "train",
    "parked_wagon": "train",
    # Generic obstacles
    "obstacle": "obstacle",
    "handcart": "obstacle",
}


def normalize_obstacle_class(cls_name: str) -> str:
    """Normalize object class names into canonical environment and perception categories."""
    if not cls_name:
        return "obstacle"
    raw = str(cls_name).strip().lower().replace("-", "_").replace(" ", "_")
    return ENVIRONMENT_CLASS_MAPPING.get(raw, raw)


def compute_speeds(
    positions: Union[Sequence[Sequence[float]], np.ndarray],
    timestamps: Optional[Sequence[Optional[int]]] = None,
    fps: int = 20,
    window_size: int = 5,
) -> np.ndarray:
    """Compute smoothed speed in km/h from odometry coordinate differences.

    Handles frame 0 via forward difference (v0 = v1), zero/negative dt via nominal fps fallback,
    and rolling window smoothing with edge padding.
    """
    pos_arr = np.asarray(positions, dtype=np.float64)
    n = len(pos_arr)
    if n == 0:
        return np.array([], dtype=np.float64)
    if n == 1:
        return np.array([0.0], dtype=np.float64)

    speeds = np.zeros(n, dtype=np.float64)
    for i in range(1, n):
        dx = pos_arr[i, 0] - pos_arr[i - 1, 0]
        dy = pos_arr[i, 1] - pos_arr[i - 1, 1]
        dist = float(np.sqrt(dx * dx + dy * dy))
        dt = None
        if timestamps is not None and i < len(timestamps) and (i - 1) < len(timestamps):
            t1 = timestamps[i]
            t0 = timestamps[i - 1]
            if t1 is not None and t0 is not None:
                dt = (t1 - t0) / 1000.0
        if dt is None or dt <= 1e-6:
            dt = 1.0 / max(1, fps)
        speeds[i] = (dist / dt) * 3.6

    speeds[0] = speeds[1]

    if n >= 3 and window_size > 1:
        w = min(window_size, n)
        if w % 2 == 0:
            w -= 1
        if w > 1:
            pad = w // 2
            padded = np.pad(speeds, (pad, pad), mode="edge")
            kernel = np.ones(w, dtype=np.float64) / w
            speeds = np.convolve(padded, kernel, mode="valid")

    return speeds


def scale_camera_intrinsics(
    K: np.ndarray,
    orig_size: Tuple[int, int],
    target_size: Tuple[int, int],
) -> np.ndarray:
    """Scale 3x3 or 3x4 camera matrix K from orig_size (W, H) to target_size (W, H)."""
    orig_w, orig_h = orig_size
    target_w, target_h = target_size
    sx = target_w / max(1, orig_w)
    sy = target_h / max(1, orig_h)
    K_scaled = np.asarray(K, dtype=np.float64).copy()
    K_scaled[0, :] *= sx
    K_scaled[1, :] *= sy
    return K_scaled


def project_cuboid_to_camera(
    cuboid: Annotation,
    scene: Scene,
    frame_idx: int,
    K_scaled: np.ndarray,
    min_depth: float = 0.1,
) -> Tuple[Optional[Dict[str, float]], List[List[float]]]:
    """Project a 3D cuboid into 2D camera coordinates, returning (bbox2D, corners2D).

    When cuboid corners are behind camera or invalid, corners2D is an empty list []
    (or contains only valid non-null coordinates), and bbox2D is None.
    """
    T = scene.transform(cuboid.coordinate_system, "camera", frame_idx)
    C_cam = geo.transform_points(T, cuboid.corners())
    uv, valid = geo.project_points(C_cam, K_scaled, min_depth=min_depth)

    valid_finite = valid & np.isfinite(uv[:, 0]) & np.isfinite(uv[:, 1])
    if not valid_finite.any():
        return None, []

    corners2D: List[List[float]] = []
    for ok, p in zip(valid_finite, uv):
        if ok:
            corners2D.append([round(float(p[0]), 1), round(float(p[1]), 1)])

    u_val = uv[valid_finite, 0]
    v_val = uv[valid_finite, 1]
    u_min = float(np.min(u_val))
    u_max = float(np.max(u_val))
    v_min = float(np.min(v_val))
    v_max = float(np.max(v_val))
    bbox2D: Optional[Dict[str, float]] = {
        "x": round(u_min, 1),
        "y": round(v_min, 1),
        "w": round(u_max - u_min, 1),
        "h": round(v_max - v_min, 1),
    }

    return bbox2D, corners2D


def project_rails_to_camera(
    frame: Frame,
    K_scaled: np.ndarray,
    min_depth: float = 0.5,
    step: float = 2.0,
    bounds: Optional[Tuple[int, int]] = None,
) -> Dict[str, List[List[float]]]:
    """Project left and right rail polylines into 2D camera coordinates."""
    out: Dict[str, List[List[float]]] = {}
    try:
        rails_cam = frame.rails(cs="camera")
    except Exception:
        return out

    for name, pts in rails_cam.items():
        if len(pts) < 2:
            continue
        pts_dense = geo.densify_polyline(pts, step=step)
        uv, valid = geo.project_points(pts_dense, K_scaled, min_depth=min_depth)
        pts_2d = []
        for (u, v), ok in zip(uv, valid):
            if ok and np.all(np.isfinite([u, v])):
                if bounds:
                    W, H = bounds
                    if -100 <= u <= W + 100 and -100 <= v <= H + 100:
                        pts_2d.append([round(float(u), 1), round(float(v), 1)])
                else:
                    pts_2d.append([round(float(u), 1), round(float(v), 1)])
        key = "left" if "left" in name else ("right" if "right" in name else name)
        out[key] = pts_2d
    return out


def render_camera_stream(
    scene: Scene,
    out_path: PathLike,
    fps: int = 20,
    stride: int = 1,
    start: int = 0,
    end: Optional[int] = None,
    camera: str = "camera",
    lidar: Optional[str] = None,
    width: int = 1920,
    height: int = 1080,
    progress: bool = False,
) -> Path:
    """Pre-render camera stream MP4."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    ids = [i for i in scene.frame_ids if i >= start and (end is None or i <= end)][::stride]
    it = ids
    if progress:
        from tqdm import tqdm
        it = tqdm(ids, desc=f"camera stream {scene.name}")

    try:
        orig_w, orig_h = scene.image_size(camera)
    except Exception:
        orig_w, orig_h = (1232, 1028)

    W = width - (width % 2)
    H = height - (height % 2)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (W, H))
    if not writer.isOpened():
        raise RuntimeError(f"Could not open VideoWriter for {out_path}")

    try:
        for i in it:
            frame = scene.frame(i)
            if lidar:
                try:
                    from .viz import overlay_camera
                    img = overlay_camera(frame, camera=camera, lidar=lidar, draw_points=True,
                                         draw_rails=False, draw_boxes=False)
                except Exception:
                    img = np.full((orig_h, orig_w, 3), 40, np.uint8)
            else:
                try:
                    img = frame.image(camera)
                except Exception:
                    img = np.full((orig_h, orig_w, 3), 40, np.uint8)
                    cv2.putText(img, "camera image missing", (orig_w // 2 - 170, 60),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (200, 200, 200), 2, cv2.LINE_AA)

            img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            if img_bgr.shape[1] != W or img_bgr.shape[0] != H:
                img_bgr = cv2.resize(img_bgr, (W, H), interpolation=cv2.INTER_AREA)
            writer.write(img_bgr)
    finally:
        writer.release()

    if not out_path.exists() or out_path.stat().st_size == 0:
        raise RuntimeError(f"Failed to generate camera stream at {out_path}")
    return out_path


def render_bev_stream(
    scene: Scene,
    out_path: PathLike,
    fps: int = 20,
    stride: int = 1,
    start: int = 0,
    end: Optional[int] = None,
    sensor: str = "pandar64",
    size: Tuple[int, int] = (800, 400),
    color_by: str = "tag",
    progress: bool = False,
) -> Path:
    """Pre-render BEV radar stream MP4."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    ids = [i for i in scene.frame_ids if i >= start and (end is None or i <= end)][::stride]
    it = ids
    if progress:
        from tqdm import tqdm
        it = tqdm(ids, desc=f"bev stream {scene.name}")

    W, H = size
    W = W - (W % 2)
    H = H - (H % 2)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (W, H))
    if not writer.isOpened():
        raise RuntimeError(f"Could not open VideoWriter for {out_path}")

    try:
        for i in it:
            frame = scene.frame(i)
            try:
                bev = viz.render_bev(frame, sensor=sensor, size=(W, H), color_by=color_by, show_labels=False)
            except Exception:
                bev = np.zeros((H, W, 3), np.uint8)
            bev_bgr = cv2.cvtColor(bev, cv2.COLOR_RGB2BGR)
            if bev_bgr.shape[1] != W or bev_bgr.shape[0] != H:
                bev_bgr = cv2.resize(bev_bgr, (W, H), interpolation=cv2.INTER_AREA)
            writer.write(bev_bgr)
    finally:
        writer.release()

    if not out_path.exists() or out_path.stat().st_size == 0:
        raise RuntimeError(f"Failed to generate BEV stream at {out_path}")
    return out_path


def _find_ffmpeg() -> Optional[str]:
    """Locate system ffmpeg or Remotion's bundled ffmpeg binary."""
    sys_ff = shutil.which("ffmpeg")
    if sys_ff:
        return sys_ff
    bundled = default_remotion_dir() / "node_modules" / "@remotion" / "compositor-linux-x64-gnu" / "ffmpeg"
    if bundled.exists():
        return str(bundled)
    return None


def _ensure_h264(mp4_path: Path) -> None:
    """Transcode OpenCV mp4v output to browser-compatible H.264 (yuv420p) if ffmpeg is available."""
    ff = _find_ffmpeg()
    if not ff or not mp4_path.exists():
        return
    tmp_path = mp4_path.with_suffix(".h264.mp4")
    proc = subprocess.run(
        [ff, "-y", "-i", str(mp4_path), "-c:v", "libx264", "-pix_fmt", "yuv420p",
         "-preset", "fast", "-crf", "20", "-movflags", "+faststart", str(tmp_path)],
        capture_output=True,
        check=False,
    )
    if proc.returncode == 0 and tmp_path.exists() and tmp_path.stat().st_size > 0:
        tmp_path.replace(mp4_path)
    elif tmp_path.exists():
        tmp_path.unlink()


def export_scene_to_remotion(
    scene: Scene,
    out_dir: Optional[PathLike] = None,
    stride: int = 1,
    fps: int = 20,
    width: int = 1920,
    height: int = 1080,
    start: int = 0,
    end: Optional[int] = None,
    export_media: bool = True,
    bev_sensor: str = "pandar64",
    camera: str = "camera",
    danger_threshold_m: float = 80.0,
    progress: bool = False,
    output_dir: Optional[PathLike] = None,
) -> Path:
    """Export scene metadata to scene_data.json and encode video streams for Remotion."""
    target_out = out_dir if out_dir is not None else output_dir
    if target_out is None:
        target_out = default_export_dir(scene)
    out_path = Path(target_out)
    out_path.mkdir(parents=True, exist_ok=True)

    frame_ids = [i for i in scene.frame_ids if i >= start and (end is None or i <= end)][::stride]
    duration = len(frame_ids)

    # 1. Odometry & Speeds
    positions = []
    timestamps = []
    yaws = []
    for fid in frame_ids:
        f = scene.frame(fid)
        if f.odometry_xyzypr is not None:
            positions.append(f.odometry_xyzypr[:3])
            yaws.append(float(f.odometry_xyzypr[3]))
        else:
            positions.append(f.ego_to_odom[:3, 3])
            yaws.append(geo.yaw_from_matrix(f.ego_to_odom))
        timestamps.append(f.timestamp_ms)

    pos_arr = np.asarray(positions, dtype=np.float64) if len(positions) else np.zeros((0, 3), dtype=np.float64)
    yaw_arr = np.asarray(yaws, dtype=np.float64) if len(yaws) else np.zeros((0,), dtype=np.float64)
    speeds = compute_speeds(pos_arr, timestamps, fps=fps)

    pos0 = pos_arr[0] if len(pos_arr) else np.zeros(3)
    yaw0 = yaw_arr[0] if len(yaw_arr) else 0.0

    # 2. Camera Intrinsics Scaled
    try:
        orig_w, orig_h = scene.image_size(camera)
        K = scene.intrinsics(camera)
    except Exception:
        orig_w, orig_h = (1232, 1028)
        K = np.array([[700, 0, 616, 0], [0, 700, 514, 0], [0, 0, 1, 0]], dtype=np.float64)

    K_scaled = scale_camera_intrinsics(K, (orig_w, orig_h), (width, height))

    # 3. Frames Manifest
    frames_manifest = []
    for idx, fid in enumerate(frame_ids):
        f = scene.frame(fid)
        cur_pos = pos_arr[idx] if idx < len(pos_arr) else np.zeros(3)
        cur_yaw = yaw_arr[idx] if idx < len(yaw_arr) else 0.0

        # Deduplicate boxes by UID across sensors
        seen_uids = set()
        boxes: List[Annotation] = []
        for s in (bev_sensor, "pandar64", "tele15"):
            if s in scene.sensors:
                for b in f.cuboids(sensor=s):
                    if b.uid not in seen_uids:
                        seen_uids.add(b.uid)
                        boxes.append(b)
        for b in f.cuboids():
            if b.uid not in seen_uids:
                seen_uids.add(b.uid)
                boxes.append(b)

        obs_manifest = []
        has_danger = False
        for b in boxes:
            bbox2d, corners2d = project_cuboid_to_camera(b, scene, f.index, K_scaled)
            is_dangerous = bool(b.dangerous)
            dist_m = round(float(b.distance), 1)
            if is_dangerous:
                has_danger = True

            norm_cls = normalize_obstacle_class(b.cls)

            obs_manifest.append({
                "uid": str(b.uid),
                "cls": norm_cls,
                "rawCls": str(b.cls),
                "distanceM": dist_m,
                "dangerous": is_dangerous,
                "dynamic": bool(b.dynamic),
                "bbox2D": bbox2d,
                "corners2D": corners2d,
            })

        rails_2d = project_rails_to_camera(f, K_scaled, bounds=(width, height))
        rails_manifest: List[Dict[str, Any]] = []
        for track_name, pts in rails_2d.items():
            rail_name = (
                f"{track_name}_rail"
                if not track_name.endswith("_rail") and track_name != "centerline"
                else track_name
            )
            rail_color = "#00ccff" if "center" in track_name else "#00ff88"
            rails_manifest.append({
                "name": rail_name,
                "points2D": pts,
                "color": rail_color,
            })

        frames_manifest.append({
            "frameIdx": idx,
            "timestampMs": timestamps[idx] if timestamps[idx] is not None else int(idx * (1000.0 / fps)),
            "speedKmh": round(float(speeds[idx]), 1),
            "odometry": {
                "x": round(float(cur_pos[0] - pos0[0]), 2),
                "y": round(float(cur_pos[1] - pos0[1]), 2),
                "z": round(float(cur_pos[2] - pos0[2]), 2),
                "yaw": round(float(cur_yaw - yaw0), 4),
            },
            "dangerActive": has_danger,
            "obstacles": obs_manifest,
            "rails": rails_manifest,
        })

    # 4. Media Streams Encoding
    cam_filename = "camera_stream.mp4"
    bev_filename = "bev_stream.mp4"

    if export_media and duration > 0:
        render_camera_stream(
            scene,
            out_path / cam_filename,
            fps=fps,
            stride=stride,
            start=start,
            end=end,
            camera=camera,
            width=width,
            height=height,
            progress=progress,
        )
        _ensure_h264(out_path / cam_filename)
        render_bev_stream(
            scene,
            out_path / bev_filename,
            fps=fps,
            stride=stride,
            start=start,
            end=end,
            sensor=bev_sensor,
            size=(800, 400),
            progress=progress,
        )
        _ensure_h264(out_path / bev_filename)

    # 5. Output JSON Manifest
    if hasattr(scene, "info") and scene.info and isinstance(getattr(scene.info, "id", None), int):
        scene_id = f"{scene.info.id:03d}"
    elif hasattr(scene, "name") and isinstance(getattr(scene, "name", None), str):
        scene_id = str(scene.name)[:3]
    else:
        scene_id = "000"

    if hasattr(scene, "info") and scene.info and isinstance(getattr(scene.info, "path_name", None), str):
        path_name = scene.info.path_name
    else:
        path_name = ""

    scene_name = str(scene.name) if hasattr(scene, "name") and isinstance(getattr(scene, "name", None), str) else "scene"

    rel_prefix = ""
    if "public" in out_path.parts:
        idx = len(out_path.parts) - 1 - out_path.parts[::-1].index("public")
        rel = Path(*out_path.parts[idx + 1 :]).as_posix()
        if rel and rel != ".":
            rel_prefix = rel + "/"

    manifest = {
        "sceneId": scene_id,
        "sceneName": scene_name,
        "pathName": path_name,
        "fps": fps,
        "durationInFrames": duration,
        "width": width,
        "height": height,
        "cameraStream": f"{rel_prefix}{cam_filename}",
        "bevStream": f"{rel_prefix}{bev_filename}",
        "frames": frames_manifest,
    }

    manifest_file = out_path / "scene_data.json"
    with open(manifest_file, "w", encoding="utf-8") as fp:
        json.dump(manifest, fp, indent=2)

    return manifest_file


def render_remotion_video(
    scene_or_manifest: Union[Scene, Path, str],
    out_mp4: Union[Path, str],
    export_dir: Optional[Union[Path, str]] = None,
    remotion_dir: Optional[Union[Path, str]] = None,
    browser_executable: Optional[str] = "/usr/bin/google-chrome",
    composition_id: str = "SOSDaR24Scene",
    entry_point: str = "src/index.ts",
    fps: int = 20,
    stride: int = 1,
    start: int = 0,
    end: Optional[int] = None,
    extra_args: Optional[List[str]] = None,
) -> Path:
    """Render Remotion video using Remotion CLI via subprocess.

    Accepts either an already-exported scene_data.json path OR a Scene instance.
    """
    out_mp4 = Path(out_mp4).resolve()
    out_mp4.parent.mkdir(parents=True, exist_ok=True)

    r_dir = Path(remotion_dir).resolve() if remotion_dir else default_remotion_dir()

    # If a Scene instance was passed, export assets first
    if isinstance(scene_or_manifest, Scene):
        target_dir = Path(export_dir).resolve() if export_dir else default_export_dir(scene_or_manifest, r_dir)
        manifest_path = export_scene_to_remotion(
            scene_or_manifest,
            out_dir=target_dir,
            fps=fps,
            stride=stride,
            start=start,
            end=end,
        )
    else:
        manifest_path = Path(scene_or_manifest).resolve()

    if not manifest_path.exists():
        raise FileNotFoundError(f"Remotion scene manifest not found at {manifest_path}")

    npx_bin = shutil.which("npx") or "npx"

    cmd = [
        npx_bin,
        "remotion",
        "render",
        entry_point,
        composition_id,
        str(out_mp4),
        f"--props={manifest_path}",
    ]

    chrome_path = browser_executable or os.environ.get("REMOTION_BROWSER_EXECUTABLE")
    if chrome_path:
        cmd.append(f"--browser-executable={chrome_path}")

    if extra_args:
        cmd.extend(extra_args)

    env = os.environ.copy()
    env.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
    if "/usr/local/bin" not in env.get("PATH", ""):
        env["PATH"] = f"/usr/local/bin:{env.get('PATH', '')}"

    proc = subprocess.run(
        cmd,
        cwd=str(r_dir),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    if proc.returncode != 0:
        err_msg = (proc.stderr or "").strip() or (proc.stdout or "").strip()
        raise RuntimeError(
            f"Remotion render failed with exit code {proc.returncode}.\n"
            f"Command: {' '.join(cmd)}\n"
            f"Error details:\n{err_msg}"
        )

    if not out_mp4.exists() or out_mp4.stat().st_size == 0:
        raise RuntimeError(
            f"Remotion render exited with code 0, but output file was not generated or is empty: {out_mp4}"
        )

    return out_mp4
