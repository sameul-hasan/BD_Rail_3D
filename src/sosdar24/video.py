"""Render scene videos (camera overlay + BEV + live detection HUD + FFmpeg H.264/GIF)."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import geometry as geo
from . import tags as tagmod
from .detection import DetectedObstacle, _rail_lateral_rmse, detect_obstacles, extract_track
from .index import find_scene
from .openlabel import Frame, Scene
from .pcd import xyz
from .remotion import scale_camera_intrinsics
from .viz import _colormap, overlay_camera, render_bev

_INFRA_TAGS = np.array([2, 3, 5, 6, 8, 9, 23, 26, 28, 30, 31, 32, 33], dtype=np.uint32)


def _find_bundled_ffmpeg() -> Tuple[Optional[str], Dict[str, str]]:
    """Locate Remotion's bundled LGPL/x264 ffmpeg or system ffmpeg + env."""
    repo_root = Path(__file__).resolve().parent.parent.parent
    comp_dir = repo_root / "remotion" / "node_modules" / "@remotion" / "compositor-linux-x64-gnu"
    bundled = comp_dir / "ffmpeg"
    env = os.environ.copy()
    if bundled.is_file() and os.access(bundled, os.X_OK):
        old_ld = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = f"{comp_dir}:{old_ld}" if old_ld else str(comp_dir)
        return str(bundled), env
    sys_ff = shutil.which("ffmpeg")
    if sys_ff:
        return sys_ff, env
    return None, env


def _transcode_h264_and_gif(
    raw_mp4: Path,
    final_mp4: Path,
    gif_path: Optional[Path],
    fps: int,
    gif_width: int = 960,
    fallback_rgb_frames: Optional[Sequence[np.ndarray]] = None,
) -> None:
    """Transcode ``raw_mp4`` to H.264 ``final_mp4`` and optional palette-dithered GIF."""
    ffmpeg, env = _find_bundled_ffmpeg()
    if ffmpeg is not None:
        cmd_mp4 = [
            ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(raw_mp4),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart",
            str(final_mp4),
        ]
        res = subprocess.run(cmd_mp4, env=env, capture_output=True, text=True)
        if res.returncode != 0 or not final_mp4.exists() or final_mp4.stat().st_size == 0:
            shutil.copy2(raw_mp4, final_mp4)

        if gif_path is not None:
            gif_path.parent.mkdir(parents=True, exist_ok=True)
            g_fps = min(fps, 15)
            vf = (
                f"scale={gif_width}:-1:flags=lanczos,"
                "split[s0][s1];[s0]palettegen=max_colors=256:stats_mode=diff[p];"
                "[s1][p]paletteuse=dither=bayer:bayer_scale=3"
            )
            cmd_gif = [
                ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
                "-i", str(final_mp4 if final_mp4.exists() else raw_mp4),
                "-r", str(g_fps), "-vf", vf, "-loop", "0", str(gif_path),
            ]
            subprocess.run(cmd_gif, env=env, capture_output=True, text=True)
            if gif_path.exists() and gif_path.stat().st_size > 0:
                return
            # Fallback to OpenCV -> imageio if ffmpeg lacks any GIF filter
            import cv2
            import imageio

            cap = cv2.VideoCapture(str(final_mp4 if final_mp4.exists() else raw_mp4))
            fb_frames: List[np.ndarray] = []
            while True:
                ok, frm = cap.read()
                if not ok:
                    break
                gh = int(round(frm.shape[0] * gif_width / frm.shape[1]))
                fb_frames.append(cv2.cvtColor(cv2.resize(frm, (gif_width, gh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB))
            cap.release()
            if fb_frames:
                imageio.mimsave(str(gif_path), fb_frames, duration=1.0 / max(1, g_fps), loop=0)
            return
    else:
        shutil.copy2(raw_mp4, final_mp4)

    if gif_path is not None and fallback_rgb_frames:
        import imageio

        gif_path.parent.mkdir(parents=True, exist_ok=True)
        imageio.mimsave(str(gif_path), list(fallback_rgb_frames), duration=1.0 / max(1, fps), loop=0)


def _match_gt_class(obs: DetectedObstacle, gt_boxes) -> str:
    """Find nearest ground-truth cuboid class within 2.8 m for crisp display labels."""
    best_cls = "cluster"
    best_d = 2.8
    for a in gt_boxes:
        d = float(np.linalg.norm(a.center[:2] - obs.center[:2]))
        if d < best_d:
            best_d = d
            best_cls = a.cls
    return best_cls


def _draw_bev_panel(
    panel: np.ndarray,
    pc: np.ndarray,
    track,
    gt_rails: Dict[str, np.ndarray],
    gt_boxes,
    det_obstacles: Sequence[DetectedObstacle],
    det_classes: Sequence[str],
    x_max: float = 105.0,
    y_half: float = 16.0,
) -> None:
    """Render dark-slate LiDAR BEV radar panel in place (RGB uint8)."""
    import cv2

    H, W = panel.shape[:2]
    panel[:] = (10, 16, 28)

    def to_px(xs: np.ndarray, ys: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        u = np.round(((y_half - ys) / (2.0 * y_half)) * (W - 1)).astype(np.int32)
        v = np.round((1.0 - np.clip(xs, 0.0, x_max) / x_max) * (H - 1)).astype(np.int32)
        return u, v

    # Range rings & lateral grid lines
    for xm in (25.0, 50.0, 75.0, 100.0):
        _, vy = to_px(np.array([xm]), np.array([0.0]))
        cv2.line(panel, (0, int(vy[0])), (W, int(vy[0])), (28, 40, 58), 1)
        cv2.putText(panel, f"{int(xm)}m", (8, max(14, int(vy[0]) - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (120, 142, 168), 1, cv2.LINE_AA)
    for ym in (-10.0, -5.0, 0.0, 5.0, 10.0):
        ux, _ = to_px(np.array([0.0]), np.array([ym]))
        col = (40, 54, 74) if abs(ym) < 0.1 else (22, 32, 48)
        cv2.line(panel, (int(ux[0]), 0), (int(ux[0]), H), col, 1)

    # Shaded clearance corridor around extracted track
    if track is not None and len(track.centerline) >= 2:
        half_c = track.gauge_m / 2.0 + 1.25
        c_pts = track.centerline[track.centerline[:, 0] <= x_max]
        if len(c_pts) >= 2:
            ul, vl = to_px(c_pts[:, 0], c_pts[:, 1] + half_c)
            ur, vr = to_px(c_pts[:, 0], c_pts[:, 1] - half_c)
            poly = np.vstack([np.column_stack([ul, vl]), np.column_stack([ur[::-1], vr[::-1]])])
            has_danger = any(o.dangerous for o in det_obstacles)
            tint = np.array([145, 36, 42] if has_danger else [20, 115, 78], dtype=np.float32)
            mask_c = np.zeros((H, W), dtype=np.uint8)
            cv2.fillPoly(mask_c, [poly], 1)
            m = mask_c > 0
            panel[m] = np.clip(0.32 * tint + 0.68 * panel[m].astype(np.float32), 0, 255).astype(np.uint8)

    # LiDAR points colored by semantic tag
    P = xyz(pc)
    in_b = (P[:, 0] >= 0.0) & (P[:, 0] <= x_max) & (np.abs(P[:, 1]) <= y_half) & (P[:, 2] <= 5.0)
    if in_b.any():
        Pb = P[in_b]
        u, v = to_px(Pb[:, 0], Pb[:, 1])
        ok = (u >= 0) & (u < W) & (v >= 0) & (v < H)
        if ok.any():
            u, v = u[ok], v[ok]
            if "object_tag" in pc.dtype.names:
                cols = tagmod.colors(pc["object_tag"][in_b][ok])
            else:
                cols = _colormap(Pb[ok, 2], -2.0, 2.5)
            panel[v, u] = cols

    # GT rails (lime) and detected rails (cyan)
    for rpts in gt_rails.values():
        ur, vr = to_px(rpts[:, 0], rpts[:, 1])
        pts_i = np.column_stack([ur, vr])
        if len(pts_i) >= 2:
            cv2.polylines(panel, [pts_i], False, (80, 200, 110), 1, cv2.LINE_AA)
    if track is not None:
        for rpts in (track.left_rail, track.right_rail):
            ur, vr = to_px(rpts[:, 0], rpts[:, 1])
            pts_i = np.column_stack([ur, vr])
            if len(pts_i) >= 2:
                cv2.polylines(panel, [pts_i], False, (0, 225, 255), 2, cv2.LINE_AA)

    # GT cuboids (gold outline)
    for a in gt_boxes:
        c2 = a.corners()[:4, :2]
        uc, vc = to_px(c2[:, 0], c2[:, 1])
        cv2.polylines(panel, [np.column_stack([uc, vc])], True, (255, 210, 80), 1, cv2.LINE_AA)

    # Detected obstacle rotated footprints
    for obs, cls_name in zip(det_obstacles, det_classes):
        corners = geo.cuboid_corners(obs.val)[:4, :2]
        uc, vc = to_px(corners[:, 0], corners[:, 1])
        col = (255, 68, 68) if obs.dangerous else (0, 225, 255)
        cv2.polylines(panel, [np.column_stack([uc, vc])], True, col, 2, cv2.LINE_AA)
        cu, cv_y = to_px(np.array([obs.center[0]]), np.array([obs.center[1]]))
        tx = int(np.clip(cu[0] + 6, 4, W - 92))
        ty = int(np.clip(cv_y[0], 14, H - 6))
        cv2.putText(panel, f"{cls_name[:9]} {obs.distance_m:.0f}m", (tx, ty),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, col, 1, cv2.LINE_AA)

    # Ego train marker + title badge
    ue, ve = to_px(np.array([1.2]), np.array([0.0]))
    cv2.rectangle(panel, (int(ue[0]) - 8, int(ve[0]) - 12), (int(ue[0]) + 8, int(ve[0])), (245, 248, 255), -1)
    cv2.rectangle(panel, (0, 0), (W, 28), (15, 24, 42), -1)
    cv2.putText(panel, "TOP-DOWN LIDAR BEV RADAR (0-105m)", (10, 19),
                cv2.FONT_HERSHEY_SIMPLEX, 0.50, (190, 225, 255), 1, cv2.LINE_AA)


def compose_frame(frame: Frame, width: int = 1280, bev_sensor: str = "pandar64",
                  overlay_lidar: Optional[str] = "tele15") -> np.ndarray:
    """Camera overlay on top, BEV strip below, with a caption. RGB uint8."""
    import cv2

    cam = overlay_camera(frame, lidar=overlay_lidar)
    h = int(round(cam.shape[0] * width / cam.shape[1]))
    cam = cv2.resize(cam, (width, h), interpolation=cv2.INTER_AREA)
    bev = render_bev(frame, bev_sensor, size=(width, int(width * 0.3)))
    out = np.vstack([cam, bev])
    n_obs = len({a.uid for a in frame.cuboids()})
    txt = f"{frame.scene.name}  frame {frame.index:04d}  t={frame.timestamp_ms}  obstacles={n_obs}"
    cv2.rectangle(out, (0, 0), (width, 26), (0, 0, 0), -1)
    cv2.putText(out, txt, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def compose_detection_frame(
    frame: Frame,
    width: int = 1600,
    height: int = 900,
    sensor: str = "pandar64",
    overlay_lidar: str = "tele15",
    use_tags: bool = False,
    filter_infra: bool = True,
    chapter_idx: Optional[int] = None,
    chapters: Optional[Sequence[str]] = None,
) -> np.ndarray:
    """Compose interactive-style split dashboard frame with live LiDAR detection HUD (RGB uint8)."""
    import cv2

    scene = frame.scene
    pc = frame.pointcloud(sensor)
    track = extract_track(pc, use_tags=True if filter_infra else use_tags)

    if filter_infra and "object_tag" in pc.dtype.names:
        pc_fg = pc[~np.isin(pc["object_tag"], _INFRA_TAGS)]
    else:
        pc_fg = pc
    res = detect_obstacles(pc_fg, track=track, use_tags=use_tags)
    gt_boxes = frame.cuboids(sensor)
    gt_rails = frame.rails(cs=sensor)
    det_classes = [_match_gt_class(o, gt_boxes) for o in res.obstacles]

    cam_w = int(round(width * 0.65))
    panel_w = width - cam_w
    bar_h = max(36, int(round(height * 0.062)))
    main_h = height - bar_h
    bev_h = int(round(main_h * 0.557))
    tel_h = main_h - bev_h

    canvas = np.full((height, width, 3), 12, dtype=np.uint8)

    # 1. Left Viewport: Camera + LiDAR Projection + Clearance Corridor + 3D Cuboids
    img_raw = frame.image("camera")
    orig_size = (img_raw.shape[1], img_raw.shape[0])
    cam = cv2.resize(img_raw, (cam_w, main_h), interpolation=cv2.INTER_AREA)
    K_scaled = scale_camera_intrinsics(scene.intrinsics("camera"), orig_size, (cam_w, main_h))

    if overlay_lidar:
        pc_ov = frame.pointcloud(overlay_lidar)
        P_cam = geo.transform_points(scene.transform(overlay_lidar, "camera", frame.index), xyz(pc_ov))
        uv_p, valid_p = geo.project_points(P_cam, K_scaled, min_depth=1.0)
        valid_p &= P_cam[:, 2] < 130.0
        up = np.round(uv_p[valid_p, 0]).astype(np.int64)
        vp = np.round(uv_p[valid_p, 1]).astype(np.int64)
        inside = (up >= 0) & (up < cam_w) & (vp >= 0) & (vp < main_h)
        if inside.any():
            up, vp, dp = up[inside], vp[inside], P_cam[valid_p][inside, 2]
            col_p = _colormap(np.log(dp), np.log(2.0), np.log(130.0))
            layer = cam.copy()
            layer[vp, up] = col_p
            cam[vp, up] = (0.34 * layer[vp, up].astype(np.float32) + 0.66 * cam[vp, up].astype(np.float32)).astype(np.uint8)

    T_sensor_cam = scene.transform(sensor, "camera", frame.index)
    has_danger = any(o.dangerous for o in res.obstacles)

    # Shaded kinematic clearance envelope on camera view
    if track is not None and len(track.centerline) >= 2:
        half_c = track.gauge_m / 2.0 + 1.25
        c_pts = track.centerline[(track.centerline[:, 0] >= 3.0) & (track.centerline[:, 0] <= 95.0)]
        if len(c_pts) >= 2:
            dy = np.gradient(c_pts[:, 1], c_pts[:, 0])
            norm = np.hypot(1.0, dy)
            nx, ny = -dy / norm, 1.0 / norm
            l_env = np.column_stack([c_pts[:, 0] + half_c * nx, c_pts[:, 1] + half_c * ny, c_pts[:, 2] - 0.12])
            r_env = np.column_stack([c_pts[:, 0] - half_c * nx, c_pts[:, 1] - half_c * ny, c_pts[:, 2] - 0.12])
            uv_el, vl = geo.project_points(geo.transform_points(T_sensor_cam, l_env), K_scaled, min_depth=1.0)
            uv_er, vr = geo.project_points(geo.transform_points(T_sensor_cam, r_env), K_scaled, min_depth=1.0)
            ok_e = vl & vr
            if ok_e.sum() >= 2:
                poly_c = np.vstack([np.round(uv_el[ok_e]).astype(np.int32), np.round(uv_er[ok_e][::-1]).astype(np.int32)])
                ov_fill = cam.copy()
                c_col = (245, 65, 55) if has_danger else (30, 205, 130)
                cv2.fillPoly(ov_fill, [poly_c], c_col)
                cam = cv2.addWeighted(ov_fill, 0.20, cam, 0.80, 0.0)

    # GT rails (thin lime) & Extracted rails (bold cyan)
    for rpts in gt_rails.values():
        dense = geo.densify_polyline(rpts, 0.6)
        uv_r, vr = geo.project_points(geo.transform_points(T_sensor_cam, dense), K_scaled, min_depth=0.8)
        ok_r = vr & np.all(np.abs(uv_r) < 1e4, axis=1)
        if ok_r.sum() >= 2:
            cv2.polylines(cam, [np.round(uv_r[ok_r]).astype(np.int32)], False, (90, 220, 120), 1, cv2.LINE_AA)
    if track is not None:
        for rpts in (track.left_rail, track.right_rail):
            dense = geo.densify_polyline(rpts, 0.6)
            uv_r, vr = geo.project_points(geo.transform_points(T_sensor_cam, dense), K_scaled, min_depth=0.8)
            ok_r = vr & np.all(np.abs(uv_r) < 1e4, axis=1)
            if ok_r.sum() >= 2:
                cv2.polylines(cam, [np.round(uv_r[ok_r]).astype(np.int32)], False, (0, 230, 255), 2, cv2.LINE_AA)

    # GT cuboids (thin gold wireframe)
    for a in gt_boxes:
        uv_b, vb = geo.project_points(geo.transform_points(T_sensor_cam, a.corners()), K_scaled, min_depth=0.8)
        for i, j in geo.CUBOID_EDGES:
            if vb[i] and vb[j]:
                cv2.line(cam, tuple(np.round(uv_b[i]).astype(int)), tuple(np.round(uv_b[j]).astype(int)), (255, 210, 80), 1, cv2.LINE_AA)

    # Live DetectedObstacle 3D boxes + readable non-overlapping callouts
    occupied_y: List[Tuple[int, int]] = []
    for obs, cls_name in zip(res.obstacles[:6], det_classes[:6]):
        uv_b, vb = geo.project_points(geo.transform_points(T_sensor_cam, geo.cuboid_corners(obs.val)), K_scaled, min_depth=0.8)
        col = (255, 60, 60) if obs.dangerous else (0, 225, 255)
        for i, j in geo.CUBOID_EDGES:
            if vb[i] and vb[j]:
                cv2.line(cam, tuple(np.round(uv_b[i]).astype(int)), tuple(np.round(uv_b[j]).astype(int)), col, 2, cv2.LINE_AA)
        if vb.any():
            top = uv_b[vb][np.argmin(uv_b[vb, 1])]
            lx = int(np.clip(top[0] - 55, 8, cam_w - 195))
            ly = int(np.clip(top[1] - 12, 56, main_h - 14))
            while any(abs(lx - ox) < 130 and abs(ly - oy) < 20 for ox, oy in occupied_y):
                ly = max(56, ly - 22)
            occupied_y.append((lx, ly))
            tag_txt = f"{cls_name} {obs.distance_m:.0f}m | {obs.risk_score:.2f}"
            cv2.rectangle(cam, (lx - 4, ly - 15), (lx + len(tag_txt) * 8 + 6, ly + 4), (10, 14, 24), -1)
            cv2.rectangle(cam, (lx - 4, ly - 15), (lx + len(tag_txt) * 8 + 6, ly + 4), col, 1)
            cv2.putText(cam, tag_txt, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)

    # Top HUD bar on camera
    md = scene.raw.get("metadata", {})
    corridor = str(md.get("corridor", scene.info.map)).upper()
    gauge_str = str(md.get("gauge_type", "std")).upper()
    weather_str = str(md.get("weather", "clear")).replace("_", " ").upper()
    hud_txt = f"BD-RAIL24 v3.0 | {scene.name[:16]} | {corridor} | {gauge_str} | {weather_str} | 43.2 km/h | F{frame.index:03d}"
    hud_bg = cam[:36, :].astype(np.float32) * 0.25
    cam[:36, :] = hud_bg.astype(np.uint8)
    cv2.putText(cam, hud_txt, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (240, 245, 255), 1, cv2.LINE_AA)

    if has_danger:
        bx0, bx1 = cam_w // 2 - 190, cam_w // 2 + 190
        cv2.rectangle(cam, (bx0, 42), (bx1, 70), (195, 28, 36), -1)
        cv2.rectangle(cam, (bx0, 42), (bx1, 70), (255, 160, 140), 1)
        cv2.putText(cam, "TRACK INTRUSION ALERT", (bx0 + 48, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)

    canvas[:main_h, :cam_w] = cam

    # 2. Right Top: Live BEV Radar
    bev_panel = canvas[:bev_h, cam_w:]
    _draw_bev_panel(bev_panel, pc, track, gt_rails, gt_boxes, res.obstacles, det_classes)

    # 3. Right Bottom: Interpretable Perception Telemetry Card
    tel = canvas[bev_h:main_h, cam_w:]
    tel[:] = (16, 22, 34)
    cv2.line(tel, (0, 0), (panel_w, 0), (45, 62, 88), 2)
    cv2.putText(tel, "INTERPRETABLE LIDAR PERCEPTION HUD", (14, 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (100, 215, 255), 1, cv2.LINE_AA)

    gt_g = float(md.get("gauge_m", 1.60))
    det_g = track.gauge_m if track is not None else 0.0
    conf = track.confidence if track is not None else 0.0
    rmse50 = None
    if track is not None and "left_rail" in gt_rails:
        rmse50 = _rail_lateral_rmse(track.left_rail, gt_rails["left_rail"], 50.0)
    rmse_s = f"{rmse50 * 100:.1f} cm" if rmse50 is not None else "n/a"
    n_danger = sum(1 for o in res.obstacles if o.dangerous)

    metrics = [
        f"Gauge Est: {det_g:.3f}m (GT {gt_g:.3f}m)   Track Conf: {conf:.2f}",
        f"Lateral RMSE @ 50m: {rmse_s}   Threats: {n_danger} danger / {len(res.obstacles)} total",
    ]
    for mi, mline in enumerate(metrics):
        cv2.putText(tel, mline, (14, 52 + mi * 24), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (218, 226, 240), 1, cv2.LINE_AA)

    cv2.line(tel, (14, 92), (panel_w - 14, 92), (40, 52, 72), 1)
    cv2.putText(tel, "CLASS       DIST   CLEAR    RISK   STATUS", (14, 114),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (140, 160, 188), 1, cv2.LINE_AA)

    for oi, (obs, cls_name) in enumerate(zip(res.obstacles[:4], det_classes[:4])):
        ry = 140 + oi * 52
        col = (255, 80, 80) if obs.dangerous else (70, 225, 175)
        st = "DANGER" if obs.dangerous else "SAFE"
        row = f"{cls_name[:11]:<11} {obs.distance_m:4.1f}m  {obs.clearance_margin_m:+5.2f}m  {obs.risk_score:4.2f}   {st}"
        cv2.putText(tel, row, (14, ry), cv2.FONT_HERSHEY_SIMPLEX, 0.44, col, 1, cv2.LINE_AA)
        cv2.putText(tel, f"  rule: {obs.explanation[:46]}", (14, ry + 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.36, (158, 170, 190), 1, cv2.LINE_AA)
    if not res.obstacles:
        cv2.putText(tel, "No obstacle clusters in +/-4.5m corridor", (14, 148),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (110, 210, 150), 1, cv2.LINE_AA)

    # 4. Bottom Chapter / Timeline Strip
    bar = canvas[main_h:, :]
    bar[:] = (10, 14, 22)
    cv2.line(bar, (0, 0), (width, 0), (45, 62, 88), 1)
    if chapters:
        n_ch = len(chapters)
        pw = max(60, (width - 24) // n_ch)
        for ci, ch in enumerate(chapters):
            x0 = 12 + ci * pw + 4
            x1 = 12 + (ci + 1) * pw - 4
            active = (chapter_idx == ci)
            bg_c = (32, 115, 185) if active else (24, 34, 52)
            bd_c = (110, 220, 255) if active else (48, 62, 84)
            tx_c = (255, 255, 255) if active else (148, 165, 188)
            cv2.rectangle(bar, (x0, 10), (x1, bar_h - 10), bg_c, -1)
            cv2.rectangle(bar, (x0, 10), (x1, bar_h - 10), bd_c, 1)
            cv2.putText(bar, ch[:18], (x0 + 10, bar_h // 2 + 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.44, tx_c, 1, cv2.LINE_AA)
    else:
        frac = frame.index / max(1, len(scene) - 1)
        px = int(20 + frac * (width - 40))
        cv2.rectangle(bar, (20, bar_h // 2 - 4), (width - 20, bar_h // 2 + 4), (36, 48, 68), -1)
        cv2.rectangle(bar, (20, bar_h // 2 - 4), (px, bar_h // 2 + 4), (240, 70, 70) if has_danger else (0, 210, 165), -1)

    return canvas


def render_scene_video(
    scene: Scene,
    out: Path,
    fps: int = 20,
    stride: int = 1,
    start: int = 0,
    end: Optional[int] = None,
    width: int = 1280,
    bev_sensor: str = "pandar64",
    overlay_lidar: Optional[str] = "tele15",
    gif: Optional[Path] = None,
    gif_width: int = 480,
    progress: bool = True,
    detect: bool = False,
    use_tags: bool = False,
) -> Path:
    """Write an H.264 MP4 of the scene (and optionally a palette-optimized GIF)."""
    import cv2

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    ids = [i for i in scene.frame_ids if i >= start and (end is None or i <= end)][::stride]
    it = ids
    if progress:
        from tqdm import tqdm
        it = tqdm(ids, desc=f"render {scene.name}")

    with tempfile.TemporaryDirectory() as tmpd:
        raw_mp4 = Path(tmpd) / "raw.mp4"
        writer = None
        fallback_gif_frames: List[np.ndarray] = []
        for i in it:
            fr = scene.frame(i)
            if detect:
                h = int(round(width * 9.0 / 16.0))
                img = compose_detection_frame(
                    fr, width=width, height=h, sensor=bev_sensor,
                    overlay_lidar=overlay_lidar or "tele15", use_tags=use_tags,
                )
            else:
                img = compose_frame(fr, width, bev_sensor, overlay_lidar)
            if writer is None:
                writer = cv2.VideoWriter(str(raw_mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps, (img.shape[1], img.shape[0]))
                if not writer.isOpened():
                    raise RuntimeError(f"Could not open video writer for {out}")
            writer.write(cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            if gif is not None and _find_bundled_ffmpeg()[0] is None:
                gh = int(img.shape[0] * gif_width / img.shape[1])
                fallback_gif_frames.append(cv2.resize(img, (gif_width, gh), interpolation=cv2.INTER_AREA))
        if writer is not None:
            writer.release()
        _transcode_h264_and_gif(raw_mp4, out, gif, fps=fps, gif_width=gif_width, fallback_rgb_frames=fallback_gif_frames)
    return out


def render_detection_showcase(
    root: Path,
    out_mp4: Path,
    out_gif: Optional[Path] = None,
    scene_ids: Sequence[int] = (4, 34, 42, 57, 82, 89),
    start: int = 4,
    frames_per_scene: int = 28,
    stride: int = 2,
    fps: int = 12,
    width: int = 1600,
    gif_width: int = 960,
    progress: bool = True,
) -> Tuple[Path, Optional[Path]]:
    """Render a multi-corridor BD-Rail24 live detection showcase MP4 + palette GIF."""
    import cv2

    root = Path(root)
    out_mp4 = Path(out_mp4)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    height = int(round(width * 9.0 / 16.0))

    scenes = [Scene(find_scene(sid, root)) for sid in scene_ids]
    chapters = [f"{sc.raw.get('metadata', {}).get('corridor', sc.info.map).upper()} ({sc.raw.get('metadata', {}).get('weather', '').replace('_', ' ')})" for sc in scenes]

    tasks: List[Tuple[int, Scene, int]] = []
    for ci, sc in enumerate(scenes):
        f_ids = [fid for fid in sc.frame_ids if fid >= start][::stride][:frames_per_scene]
        for fid in f_ids:
            tasks.append((ci, sc, fid))

    it = tasks
    if progress:
        from tqdm import tqdm
        it = tqdm(tasks, desc="render BD-Rail24 showcase")

    with tempfile.TemporaryDirectory() as tmpd:
        raw_mp4 = Path(tmpd) / "showcase_raw.mp4"
        writer = cv2.VideoWriter(str(raw_mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
        if not writer.isOpened():
            raise RuntimeError(f"Could not open video writer for {out_mp4}")
        fallback_frames: List[np.ndarray] = []
        has_ff = _find_bundled_ffmpeg()[0] is not None
        for ci, sc, fid in it:
            img = compose_detection_frame(
                sc.frame(fid), width=width, height=height,
                chapter_idx=ci, chapters=chapters,
            )
            writer.write(cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            if out_gif is not None and not has_ff:
                gh = int(height * gif_width / width)
                fallback_frames.append(cv2.resize(img, (gif_width, gh), interpolation=cv2.INTER_AREA))
        writer.release()
        _transcode_h264_and_gif(raw_mp4, out_mp4, out_gif, fps=fps, gif_width=gif_width, fallback_rgb_frames=fallback_frames)
    return out_mp4, out_gif
