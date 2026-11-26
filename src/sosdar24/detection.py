"""Interpretable LiDAR-based railway track and obstacle detection.

Implements a transparent, geometry-driven perception pipeline inspired by
Iglesias et al. ("Interpretable Railway Track and Obstacle Detection using
On-board LiDAR", IEEE Sensors Journal, 2026):

1. **Track Extraction**: Sliding-window rail-head ridge detection with gauge
   constraints (supports standard 1.6 m, broad 1.676 m, and meter 1.000 m),
   followed by smooth centerline + rail polyline fitting.
2. **Clearance Corridor**: Extrudes a configurable dynamic kinematic envelope
   around the extracted track centerline.
3. **Obstacle Detection & Danger Classification**: Filters ground/track-bed
   points, clusters remaining points via Euclidean connectivity, fits oriented
   3D bounding boxes, and assigns an interpretable ``dangerous`` flag + risk
   score based on lateral clearance intrusion and height above rail.
4. **Evaluation**: Computes track lateral RMSE, gauge error, obstacle
   precision/recall/F1, center error, and dangerous-obstacle recall against
   OpenLABEL ground truth.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .openlabel import Annotation, Frame, Scene
from .pcd import xyz


@dataclass
class TrackPrediction:
    left_rail: np.ndarray   # (K, 3)
    right_rail: np.ndarray  # (K, 3)
    centerline: np.ndarray  # (K, 3)
    gauge_m: float
    confidence: float


@dataclass
class DetectedObstacle:
    center: np.ndarray      # (3,)
    size: np.ndarray        # (3,) sx, sy, sz
    yaw: float
    num_points: int
    distance_m: float
    lateral_offset_m: float
    clearance_margin_m: float
    dangerous: bool
    risk_score: float
    explanation: str

    @property
    def val(self) -> np.ndarray:
        return np.array([
            self.center[0], self.center[1], self.center[2],
            0.0, 0.0, self.yaw,
            self.size[0], self.size[1], self.size[2],
        ], dtype=np.float64)


@dataclass
class DetectionResult:
    track: Optional[TrackPrediction]
    obstacles: List[DetectedObstacle] = field(default_factory=list)


# ---------------------------------------------------------------------------
# 1. Interpretable Track Extraction
# ---------------------------------------------------------------------------

def _fit_centerline_poly(xs: np.ndarray, ys: np.ndarray, zs: np.ndarray,
                         x_out: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    deg = 3 if len(xs) >= 8 else (2 if len(xs) >= 4 else 1)
    py = np.poly1d(np.polyfit(xs, ys, deg))
    pz = np.poly1d(np.polyfit(xs, zs, min(deg, 2)))
    return py(x_out), pz(x_out)


def extract_track(
    pc: np.ndarray,
    expected_gauge: Optional[float] = None,
    use_tags: bool = False,
    x_min: float = 2.0,
    x_max: float = 120.0,
    step: float = 4.0,
) -> Optional[TrackPrediction]:
    """Extract left/right rail polylines and centerline from a LiDAR frame.

    When ``expected_gauge`` is ``None``, it is estimated from near-field rail
    peaks (supporting 1.00 m meter gauge, 1.60 m CARLA standard, and 1.676 m
    Bangladesh broad gauge).
    """
    pts = xyz(pc).astype(np.float64)
    in_roi = (pts[:, 0] >= x_min) & (pts[:, 0] <= x_max) & (np.abs(pts[:, 1]) <= 18.0) & (pts[:, 2] >= -2.3) & (pts[:, 2] <= -0.6)
    pts_roi = pts[in_roi]
    if len(pts_roi) < 30:
        return None

    if use_tags and "object_tag" in pc.dtype.names:
        tags_roi = pc["object_tag"][in_roi]
        rail_pts = pts_roi[tags_roi == 32]
        if len(rail_pts) >= 12:
            # Restrict to points within ±1.5 m of the ego-track in the near field
            near = rail_pts[(rail_pts[:, 0] < 25.0) & (np.abs(rail_pts[:, 1]) < 1.5)]
            if len(near) >= 6:
                y_pos = near[near[:, 1] > 0.25, 1]
                y_neg = near[near[:, 1] < -0.25, 1]
                est_g = float(np.median(y_pos) - np.median(y_neg)) if (len(y_pos) and len(y_neg)) else (expected_gauge or 1.6)
            else:
                est_g = expected_gauge or 1.6
            if expected_gauge is not None:
                est_g = expected_gauge
            return _fit_rails_from_candidates(rail_pts, est_g, x_min, x_max, step, confidence=0.98)

    # Purely geometric sliding-window rail-head extraction
    x_bins = np.arange(x_min, x_max, step)
    y_pred = 0.0
    dy_dx = 0.0
    half_g = (expected_gauge / 2.0) if expected_gauge else 0.8
    gauge_votes: List[float] = []
    cx_list, cy_list, cz_list = [], [], []

    for xb in x_bins:
        win = pts_roi[(pts_roi[:, 0] >= xb) & (pts_roi[:, 0] < xb + step * 1.4)]
        if len(win) < 8:
            y_pred += dy_dx * step
            continue
        # Local corridor around predicted centerline
        local = win[np.abs(win[:, 1] - y_pred) <= max(2.2, half_g + 1.2)]
        if len(local) < 6:
            y_pred += dy_dx * step
            continue
        # Estimate local track-bed height (20th percentile) and rail-head band
        z_bed = float(np.percentile(local[:, 2], 20))
        heads = local[(local[:, 2] >= z_bed + 0.10) & (local[:, 2] <= z_bed + 0.48)]
        if len(heads) < 2:
            heads = local[local[:, 2] >= np.percentile(local[:, 2], 65)]
        dy = heads[:, 1] - y_pred
        left_cand = heads[(dy > 0.35) & (dy < 1.35)]
        right_cand = heads[(dy < -0.35) & (dy > -1.35)]
        if len(left_cand) >= 1 and len(right_cand) >= 1:
            ly = float(np.median(left_cand[:, 1]))
            ry = float(np.median(right_cand[:, 1]))
            g_meas = ly - ry
            if 0.85 <= g_meas <= 1.95:
                if expected_gauge is None or abs(g_meas - expected_gauge) < 0.25:
                    if xb < 35.0:
                        gauge_votes.append(g_meas)
                    c_y = 0.5 * (ly + ry)
                    c_z = 0.5 * (float(np.median(left_cand[:, 2])) + float(np.median(right_cand[:, 2])))
                    cx_list.append(float(xb + 0.5 * step))
                    cy_list.append(c_y)
                    cz_list.append(c_z)
                    if len(cx_list) >= 2:
                        dx_prev = cx_list[-1] - cx_list[-2]
                        if dx_prev > 0:
                            dy_dx = np.clip((cy_list[-1] - cy_list[-2]) / dx_prev, -0.35, 0.35)
                    y_pred = c_y + dy_dx * step
                    continue
        y_pred += dy_dx * step

    if len(cx_list) < 3:
        return None

    gauge = expected_gauge if expected_gauge is not None else (float(np.median(gauge_votes)) if gauge_votes else 1.6)
    xs = np.asarray(cx_list)
    ys = np.asarray(cy_list)
    zs = np.asarray(cz_list)
    x_out = np.arange(0.0, min(x_max, xs.max() + step), step)
    y_out, z_out = _fit_centerline_poly(xs, ys, zs, x_out)

    # Normal vector to centerline in XY plane for accurate gauge offset on curves
    dy = np.gradient(y_out, x_out)
    norm = np.hypot(1.0, dy)
    nx, ny = -dy / norm, 1.0 / norm
    half = gauge / 2.0

    center = np.stack([x_out, y_out, z_out], axis=1)
    left = np.stack([x_out + half * nx, y_out + half * ny, z_out], axis=1)
    right = np.stack([x_out - half * nx, y_out - half * ny, z_out], axis=1)
    conf = float(min(1.0, len(cx_list) / max(1.0, len(x_bins) * 0.6)))
    return TrackPrediction(left_rail=left, right_rail=right, centerline=center, gauge_m=gauge, confidence=conf)


def _fit_rails_from_candidates(
    rail_pts: np.ndarray,
    gauge: float,
    x_min: float,
    x_max: float,
    step: float,
    confidence: float,
) -> Optional[TrackPrediction]:
    x_bins = np.arange(x_min, min(x_max, rail_pts[:, 0].max() + step), step)
    cx_list, cy_list, cz_list = [], [], []
    y_pred = 0.0
    for xb in x_bins:
        win = rail_pts[(rail_pts[:, 0] >= xb) & (rail_pts[:, 0] < xb + step)]
        if len(win) < 2:
            continue
        dy = win[:, 1] - y_pred
        left = win[(dy > 0.30) & (dy < 1.35)]
        right = win[(dy < -0.30) & (dy > -1.35)]
        if len(left) and len(right):
            c_y = 0.5 * (float(np.median(left[:, 1])) + float(np.median(right[:, 1])))
            c_z = float(np.median(win[:, 2]))
            cx_list.append(float(xb + 0.5 * step))
            cy_list.append(c_y)
            cz_list.append(c_z)
            y_pred = c_y
    if len(cx_list) < 3:
        return None
    xs, ys, zs = np.asarray(cx_list), np.asarray(cy_list), np.asarray(cz_list)
    x_out = np.arange(0.0, min(x_max, xs.max() + step), step)
    y_out, z_out = _fit_centerline_poly(xs, ys, zs, x_out)
    dy = np.gradient(y_out, x_out)
    norm = np.hypot(1.0, dy)
    nx, ny = -dy / norm, 1.0 / norm
    half = gauge / 2.0
    center = np.stack([x_out, y_out, z_out], axis=1)
    left = np.stack([x_out + half * nx, y_out + half * ny, z_out], axis=1)
    right = np.stack([x_out - half * nx, y_out - half * ny, z_out], axis=1)
    return TrackPrediction(left_rail=left, right_rail=right, centerline=center, gauge_m=gauge, confidence=confidence)


# ---------------------------------------------------------------------------
# 2. Interpretable Obstacle Clustering & Danger Scoring
# ---------------------------------------------------------------------------

def _euclidean_clusters(pts: np.ndarray, eps: float = 0.75, min_samples: int = 3) -> List[np.ndarray]:
    """Fast Euclidean clustering using a 3D spatial hash grid (pure NumPy)."""
    n = len(pts)
    if n == 0:
        return []
    # Map points to 3D grid cells of size eps
    cells = np.floor(pts / eps).astype(np.int64)
    grid: Dict[Tuple[int, int, int], List[int]] = {}
    for idx, c in enumerate(cells):
        key = (int(c[0]), int(c[1]), int(c[2]))
        grid.setdefault(key, []).append(idx)

    eps2 = eps * eps
    visited = np.zeros(n, dtype=bool)
    clusters: List[np.ndarray] = []
    offsets = [(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)]

    for i in range(n):
        if visited[i]:
            continue
        visited[i] = True
        queue = deque([i])
        comp = []
        while queue:
            u = queue.popleft()
            comp.append(u)
            pu = pts[u]
            cu = cells[u]
            cx, cy, cz = int(cu[0]), int(cu[1]), int(cu[2])
            for dx, dy, dz in offsets:
                cand = grid.get((cx + dx, cy + dy, cz + dz))
                if not cand:
                    continue
                for v in cand:
                    if not visited[v]:
                        d = pts[v] - pu
                        if d[0] * d[0] + d[1] * d[1] + d[2] * d[2] <= eps2:
                            visited[v] = True
                            queue.append(v)
        if len(comp) >= min_samples:
            clusters.append(np.asarray(comp, dtype=np.int64))
    return clusters


def detect_obstacles(
    pc: np.ndarray,
    track: Optional[TrackPrediction] = None,
    corridor_half_width: float = 4.5,
    clearance_margin: float = 1.25,
    x_range: Tuple[float, float] = (3.0, 140.0),
    cluster_eps: float = 0.85,
    min_points: int = 3,
    use_tags: bool = False,
) -> DetectionResult:
    """Detect obstacles along the extracted track corridor with interpretable risk."""
    if track is None:
        track = extract_track(pc, use_tags=use_tags)

    pts = xyz(pc).astype(np.float64)
    if len(pts) == 0:
        return DetectionResult(track=track, obstacles=[])

    # Reference centerline (fallback to straight track at z=-1.33 if extraction failed)
    if track is not None:
        cx, cy, cz = track.centerline[:, 0], track.centerline[:, 1], track.centerline[:, 2]
        gauge = track.gauge_m
    else:
        cx = np.array([0.0, x_range[1]])
        cy = np.array([0.0, 0.0])
        cz = np.array([-1.33, -1.33])
        gauge = 1.6

    m_x = (pts[:, 0] >= x_range[0]) & (pts[:, 0] <= x_range[1])
    pts_x = pts[m_x]
    if len(pts_x) == 0:
        return DetectionResult(track=track, obstacles=[])

    y_ref = np.interp(pts_x[:, 0], cx, cy)
    z_ref = np.interp(pts_x[:, 0], cx, cz)
    lat = pts_x[:, 1] - y_ref
    h_above_rail = pts_x[:, 2] - z_ref

    # Remove ground / track-bed / overhead catenary wires (> 3.2 m above rail)
    fg_mask = (np.abs(lat) <= corridor_half_width) & (h_above_rail >= 0.28) & (h_above_rail <= 3.2)

    # Exclude known track tags if tag-assisted mode is enabled
    if use_tags and "object_tag" in pc.dtype.names:
        tags_x = pc["object_tag"][m_x]
        fg_mask &= ~np.isin(tags_x, [30, 31, 32, 33])

    fg_pts = pts_x[fg_mask]
    fg_lat = lat[fg_mask]
    fg_h = h_above_rail[fg_mask]

    if len(fg_pts) == 0:
        return DetectionResult(track=track, obstacles=[])

    # Adaptive clustering: keep tighter clusters near, allow slightly larger eps far away
    clusters = _euclidean_clusters(fg_pts, eps=cluster_eps, min_samples=min_points)
    obstacles: List[DetectedObstacle] = []
    half_gauge = gauge / 2.0

    for idx in clusters:
        c_pts = fg_pts[idx]
        c_min = c_pts.min(axis=0)
        c_max = c_pts.max(axis=0)
        center = 0.5 * (c_min + c_max)
        size = np.maximum(c_max - c_min, np.array([0.25, 0.25, 0.25]))
        # Reject huge background walls/buildings/embankments or floating overhead structures (wires/bridges)
        if size[1] > 6.5 or size[0] > 12.0:
            continue
        z_local_ref = float(np.interp(center[0], cx, cz))
        if (c_min[2] - z_local_ref) > 0.85:
            continue

        # PCA yaw in XY
        yaw = 0.0
        if len(c_pts) >= 4:
            cov = np.cov(c_pts[:, :2].T)
            if cov.shape == (2, 2) and np.all(np.isfinite(cov)):
                eigvals, eigvecs = np.linalg.eigh(cov)
                major = eigvecs[:, np.argmax(eigvals)]
                yaw = float(np.arctan2(major[1], major[0]))

        lat_off = float(np.mean(fg_lat[idx]))
        h_max = float(np.max(fg_h[idx]))
        dist = float(np.hypot(center[0], center[1]))

        # Clearance margin from nearest rail head
        margin_to_rail = abs(lat_off) - (half_gauge + size[1] / 2.0)
        in_clearance = margin_to_rail <= clearance_margin
        dangerous = bool(in_clearance and h_max >= 0.30)

        # Interpretable risk score in [0, 1]
        lat_risk = float(np.clip(1.0 - max(0.0, margin_to_rail) / (clearance_margin + 1.5), 0.0, 1.0))
        dist_risk = float(np.clip(1.0 - dist / 150.0, 0.0, 1.0))
        risk = round(0.65 * lat_risk + 0.35 * dist_risk, 3)

        zone_str = "INSIDE_CLEARANCE" if in_clearance else f"outside(+{margin_to_rail:.1f}m)"
        expl = f"{zone_str}, dist={dist:.1f}m, h={h_max:.2f}m, pts={len(idx)}"

        obstacles.append(DetectedObstacle(
            center=center,
            size=size,
            yaw=yaw,
            num_points=len(idx),
            distance_m=dist,
            lateral_offset_m=lat_off,
            clearance_margin_m=float(margin_to_rail),
            dangerous=dangerous,
            risk_score=risk,
            explanation=expl,
        ))

    obstacles.sort(key=lambda o: o.distance_m)
    return DetectionResult(track=track, obstacles=obstacles)


# ---------------------------------------------------------------------------
# 3. Quantitative Evaluation against OpenLABEL Ground Truth
# ---------------------------------------------------------------------------

def _rail_lateral_rmse(pred_rail: np.ndarray, gt_rail: np.ndarray, max_x: float) -> Optional[float]:
    m = (gt_rail[:, 0] >= 2.0) & (gt_rail[:, 0] <= max_x) & (gt_rail[:, 0] <= pred_rail[:, 0].max())
    if m.sum() < 2:
        return None
    y_pred = np.interp(gt_rail[m, 0], pred_rail[:, 0], pred_rail[:, 1])
    return float(np.sqrt(np.mean((y_pred - gt_rail[m, 1]) ** 2)))


def evaluate_frame(
    frame: Frame,
    sensor: str = "pandar64",
    expected_gauge: Optional[float] = None,
    use_tags: bool = False,
    match_radius_m: float = 2.5,
    max_eval_dist: float = 120.0,
) -> dict:
    """Evaluate track extraction and obstacle detection on a single frame."""
    pc = frame.pointcloud(sensor)
    res = detect_obstacles(pc, track=extract_track(pc, expected_gauge=expected_gauge, use_tags=use_tags), use_tags=use_tags)

    gt_rails = frame.rails(cs=sensor)
    rmse_50, rmse_100, gauge_err = None, None, None
    if res.track is not None and "left_rail" in gt_rails and "right_rail" in gt_rails:
        el50 = _rail_lateral_rmse(res.track.left_rail, gt_rails["left_rail"], 50.0)
        er50 = _rail_lateral_rmse(res.track.right_rail, gt_rails["right_rail"], 50.0)
        if el50 is not None and er50 is not None:
            rmse_50 = 0.5 * (el50 + er50)
        el100 = _rail_lateral_rmse(res.track.left_rail, gt_rails["left_rail"], 100.0)
        er100 = _rail_lateral_rmse(res.track.right_rail, gt_rails["right_rail"], 100.0)
        if el100 is not None and er100 is not None:
            rmse_100 = 0.5 * (el100 + er100)
        gt_g = float(np.median(np.linalg.norm(gt_rails["left_rail"][:5] - gt_rails["right_rail"][:5], axis=1)))
        gauge_err = abs(res.track.gauge_m - gt_g)

    gt_boxes = [b for b in frame.cuboids(sensor) if 3.0 <= b.distance <= max_eval_dist]
    preds = [p for p in res.obstacles if 3.0 <= p.distance_m <= max_eval_dist]

    # Greedy nearest-center matching within match_radius_m
    matched_gt = set()
    tp = 0
    center_errs: List[float] = []
    danger_tp, danger_gt = 0, sum(1 for g in gt_boxes if g.dangerous)
    safe_gt = sum(1 for g in gt_boxes if not g.dangerous)
    safe_fp_danger = 0

    for p in preds:
        best_j, best_d = None, match_radius_m
        for j, g in enumerate(gt_boxes):
            if j in matched_gt:
                continue
            d = float(np.linalg.norm(p.center[:2] - g.center[:2]))
            if d < best_d:
                best_d = d
                best_j = j
        if best_j is not None:
            matched_gt.add(best_j)
            tp += 1
            center_errs.append(best_d)
            if gt_boxes[best_j].dangerous and p.dangerous:
                danger_tp += 1
            elif (not gt_boxes[best_j].dangerous) and p.dangerous:
                safe_fp_danger += 1

    return {
        "track_detected": res.track is not None,
        "rmse_50m": rmse_50,
        "rmse_100m": rmse_100,
        "gauge_err_m": gauge_err,
        "tp": tp,
        "fp": len(preds) - tp,
        "fn": len(gt_boxes) - tp,
        "danger_tp": danger_tp,
        "danger_gt": danger_gt,
        "safe_gt": safe_gt,
        "safe_fp_danger": safe_fp_danger,
        "center_errs": center_errs,
    }


def _aggregate_eval_rows(rows: List[dict]) -> dict:
    n = len(rows)
    r50 = [r["rmse_50m"] for r in rows if r["rmse_50m"] is not None]
    r100 = [r["rmse_100m"] for r in rows if r["rmse_100m"] is not None]
    gerr = [r["gauge_err_m"] for r in rows if r["gauge_err_m"] is not None]
    tp = sum(r["tp"] for r in rows)
    fp = sum(r["fp"] for r in rows)
    fn = sum(r["fn"] for r in rows)
    dtp = sum(r["danger_tp"] for r in rows)
    dgt = sum(r["danger_gt"] for r in rows)
    sgt = sum(r.get("safe_gt", 0) for r in rows)
    sfp = sum(r.get("safe_fp_danger", 0) for r in rows)
    cerrs = [e for r in rows for e in r["center_errs"]]

    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    return {
        "frames_evaluated": n,
        "track_detection_rate": sum(r["track_detected"] for r in rows) / max(1, n),
        "track_rmse_50m": float(np.mean(r50)) if r50 else None,
        "track_rmse_100m": float(np.mean(r100)) if r100 else None,
        "gauge_error_m": float(np.mean(gerr)) if gerr else None,
        "tp": tp, "fp": fp, "fn": fn,
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
        "dangerous_recall": float(dtp / max(1, dgt)) if dgt else 1.0,
        "safe_false_alarm_rate": float(sfp / max(1, sgt)) if sgt else 0.0,
        "mean_center_error_m": float(np.mean(cerrs)) if cerrs else None,
    }


def evaluate_scenes(
    scenes: Sequence[Scene],
    sensor: str = "pandar64",
    stride: int = 10,
    expected_gauge: Optional[float] = None,
    use_tags: bool = False,
) -> dict:
    """Aggregate evaluation metrics across multiple scenes."""
    rows = []
    for sc in scenes:
        for i in sc.frame_ids[::stride]:
            rows.append(evaluate_frame(sc.frame(i), sensor=sensor, expected_gauge=expected_gauge, use_tags=use_tags))
    return _aggregate_eval_rows(rows)


def evaluate_scenes_breakdown(
    scenes: Sequence[Scene],
    sensor: str = "pandar64",
    stride: int = 10,
    expected_gauge: Optional[float] = None,
    use_tags: bool = False,
) -> dict:
    """Evaluate scenes and include metric breakdowns by corridor, gauge_type, and weather."""
    all_rows: List[dict] = []
    by_corridor: Dict[str, List[dict]] = {}
    by_gauge: Dict[str, List[dict]] = {}
    by_weather: Dict[str, List[dict]] = {}

    for sc in scenes:
        meta = sc.raw.get("metadata", {})
        corridor = str(meta.get("corridor", sc.info.map))
        gauge_type = str(meta.get("gauge_type", "standard"))
        weather = str(meta.get("weather", "clear_day"))
        for i in sc.frame_ids[::stride]:
            row = evaluate_frame(sc.frame(i), sensor=sensor, expected_gauge=expected_gauge, use_tags=use_tags)
            all_rows.append(row)
            by_corridor.setdefault(corridor, []).append(row)
            by_gauge.setdefault(gauge_type, []).append(row)
            by_weather.setdefault(weather, []).append(row)

    out = _aggregate_eval_rows(all_rows)
    out["breakdown"] = {
        "corridor": {k: _aggregate_eval_rows(v) for k, v in sorted(by_corridor.items())},
        "gauge_type": {k: _aggregate_eval_rows(v) for k, v in sorted(by_gauge.items())},
        "weather": {k: _aggregate_eval_rows(v) for k, v in sorted(by_weather.items())},
    }
    return out
