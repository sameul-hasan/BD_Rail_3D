"""Visualization: BEV plots, camera overlays and an interactive Open3D viewer."""

from __future__ import annotations

from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np

from . import geometry as geo
from . import tags as tagmod
from .openlabel import Annotation, Frame
from .pcd import xyz

RAIL_COLOR = (0, 255, 0)
DANGER_COLOR = (255, 40, 40)
SAFE_COLOR = (255, 170, 0)


def box_color(a: Annotation) -> Tuple[int, int, int]:
    return DANGER_COLOR if a.dangerous else SAFE_COLOR


def _colormap(values: np.ndarray, vmin: float, vmax: float, name: str = "turbo") -> np.ndarray:
    import matplotlib

    cmap = matplotlib.colormaps.get_cmap(name) if hasattr(matplotlib, "colormaps") else matplotlib.cm.get_cmap(name)
    t = np.clip((values - vmin) / max(vmax - vmin, 1e-9), 0, 1)
    return (cmap(t)[:, :3] * 255).astype(np.uint8)


def point_colors(pc: np.ndarray, color_by: str = "tag") -> np.ndarray:
    """(N,3) uint8 colors for a point cloud: ``tag``, ``height``, ``distance`` or ``object``."""
    if color_by == "tag":
        return tagmod.colors(pc["object_tag"])
    if color_by == "height":
        return _colormap(pc["z"], -2.0, 4.0)
    if color_by == "distance":
        return _colormap(np.hypot(pc["x"], pc["y"]), 0, 150)
    if color_by == "object":
        ids = pc["object_id"].astype(np.int64)
        rng = np.random.default_rng(0)
        lut = rng.integers(60, 255, size=(int(ids.max()) + 1 if len(ids) else 1, 3)).astype(np.uint8)
        out = lut[ids]
        out[ids == 0] = (110, 110, 110)
        return out
    raise ValueError(f"unknown color_by {color_by!r}")


def _cuboids_for(frame: Frame, sensor: str) -> List[Annotation]:
    """Boxes annotated for ``sensor``; falls back to any sensor, expressed in ``sensor`` CS."""
    boxes = frame.cuboids(sensor)
    if boxes:
        return boxes
    seen, out = set(), []
    for a in frame.cuboids(cs=sensor):
        if a.uid not in seen:
            seen.add(a.uid)
            out.append(a)
    return out


# --------------------------------------------------------------------- BEV ---
def plot_bev(
    frame: Frame,
    sensor: str = "pandar64",
    ax=None,
    xlim: Tuple[float, float] = (-10, 160),
    ylim: Tuple[float, float] = (-30, 30),
    color_by: str = "tag",
    point_size: float = 0.5,
    show_labels: bool = True,
):
    """Matplotlib bird's-eye view (x forward to the right, y left up)."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon

    if ax is None:
        _, ax = plt.subplots(figsize=(16, 16 * (ylim[1] - ylim[0]) / (xlim[1] - xlim[0]) + 1))
    pc = frame.pointcloud(sensor)
    m = (pc["x"] >= xlim[0]) & (pc["x"] <= xlim[1]) & (pc["y"] >= ylim[0]) & (pc["y"] <= ylim[1])
    pc = pc[m]
    order = np.argsort(pc["object_tag"] != 0)  # draw unlabeled first
    pc = pc[order]
    ax.scatter(pc["x"], pc["y"], s=point_size, c=point_colors(pc, color_by) / 255.0, linewidths=0)
    for name, poly in frame.rails(cs=sensor).items():
        ax.plot(poly[:, 0], poly[:, 1], "-", color=np.array(RAIL_COLOR) / 255, lw=1.2, label=name)
    for a in _cuboids_for(frame, sensor):
        c = a.corners()[:4, :2]
        col = np.array(box_color(a)) / 255
        ax.add_patch(Polygon(c, closed=True, fill=False, ec=col, lw=1.5))
        if show_labels:
            ax.text(a.center[0], a.center[1] + a.size[1] / 2 + 0.8, f"{a.cls} {a.distance:.0f}m",
                    color=col, fontsize=7, ha="center")
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    ax.set_facecolor("black")
    ax.set_xlabel("x [m] (forward)")
    ax.set_ylabel("y [m] (left)")
    ax.set_title(f"{frame.scene.name}  frame {frame.index}  {sensor}")
    return ax


def render_bev(
    frame: Frame,
    sensor: str = "pandar64",
    size: Tuple[int, int] = (1200, 420),
    xlim: Tuple[float, float] = (-10, 160),
    color_by: str = "tag",
    show_labels: bool = True,
) -> np.ndarray:
    """Fast OpenCV BEV raster (RGB uint8). ``size`` = (width, height); y range follows aspect."""
    import cv2

    W, H = size
    res = (xlim[1] - xlim[0]) / W  # metres per pixel
    half_y = H * res / 2
    img = np.zeros((H, W, 3), np.uint8)

    def to_px(x, y):
        u = ((np.asarray(x) - xlim[0]) / res).astype(np.int64)
        v = ((half_y - np.asarray(y)) / res).astype(np.int64)
        return u, v

    # range rings
    for r in range(25, int(xlim[1]) + 1, 25):
        u, _ = to_px(r, 0)
        cv2.line(img, (int(u), 0), (int(u), H - 1), (40, 40, 40), 1)
        cv2.putText(img, f"{r}m", (int(u) + 2, H - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (90, 90, 90), 1)

    pc = frame.pointcloud(sensor)
    pc = pc[np.argsort(pc["object_tag"] != 0)]
    u, v = to_px(pc["x"], pc["y"])
    ok = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    col = point_colors(pc, color_by)
    img[v[ok], u[ok]] = col[ok]
    # thicken labelled points for visibility
    lab = ok & (pc["object_tag"] != 0)
    for du, dv in ((1, 0), (0, 1), (1, 1)):
        uu, vv = np.clip(u[lab] + du, 0, W - 1), np.clip(v[lab] + dv, 0, H - 1)
        img[vv, uu] = col[lab]

    for poly in frame.rails(cs=sensor).values():
        pu, pv = to_px(poly[:, 0], poly[:, 1])
        cv2.polylines(img, [np.stack([pu, pv], 1).astype(np.int32)], False, RAIL_COLOR, 1, cv2.LINE_AA)

    for a in _cuboids_for(frame, sensor):
        c = a.corners()[:4]
        pu, pv = to_px(c[:, 0], c[:, 1])
        pts = np.stack([pu, pv], 1).astype(np.int32)
        cv2.polylines(img, [pts], True, box_color(a), 2, cv2.LINE_AA)
        if show_labels:
            cv2.putText(img, f"{a.cls} {a.distance:.0f}m", (int(pu.min()), int(pv.min()) - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, box_color(a), 1, cv2.LINE_AA)
    # ego marker
    eu, ev = to_px(0, 0)
    cv2.drawMarker(img, (int(eu), int(ev)), (255, 255, 255), cv2.MARKER_TRIANGLE_UP, 10, 2)
    return img


# --------------------------------------------------------- camera overlay ---
def overlay_camera(
    frame: Frame,
    camera: str = "camera",
    lidar: Optional[str] = "tele15",
    draw_points: bool = True,
    draw_rails: bool = True,
    draw_boxes: bool = True,
    max_depth: float = 150.0,
    point_radius: int = 1,
    point_alpha: float = 0.55,
) -> np.ndarray:
    """Camera image with projected LiDAR points (depth-colored), rails and 3D boxes."""
    import cv2

    scene = frame.scene
    try:
        img = frame.image(camera).copy()
    except FileNotFoundError:  # e.g. scene 064 ships only 27/200 camera images
        w, h = scene.image_size(camera)
        img = np.full((h, w, 3), 40, np.uint8)
        cv2.putText(img, "camera image missing", (w // 2 - 170, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                    (200, 200, 200), 2, cv2.LINE_AA)
    H, W = img.shape[:2]
    K = scene.intrinsics(camera)

    if draw_points and lidar:
        pc = frame.pointcloud(lidar)
        P = geo.transform_points(scene.transform(lidar, camera, frame.index), xyz(pc))
        uv, valid = geo.project_points(P, K)
        valid &= P[:, 2] < max_depth
        u = np.round(uv[valid, 0]).astype(np.int64)
        v = np.round(uv[valid, 1]).astype(np.int64)
        inside = (u >= 0) & (u < W) & (v >= 0) & (v < H)
        u, v, d = u[inside], v[inside], P[valid][inside, 2]
        order = np.argsort(-d)  # far first, near drawn on top
        u, v, d = u[order], v[order], d[order]
        col = _colormap(np.log(d), np.log(2.0), np.log(max_depth))
        layer = img.copy()
        mask = np.zeros((H, W), bool)
        r = point_radius
        for du in range(-r, r + 1):
            for dv in range(-r, r + 1):
                vv, uu = np.clip(v + dv, 0, H - 1), np.clip(u + du, 0, W - 1)
                layer[vv, uu] = col
                mask[vv, uu] = True
        img[mask] = (point_alpha * layer[mask] + (1 - point_alpha) * img[mask]).astype(np.uint8)

    if draw_rails:
        for uid, data in frame._object_data():
            for p in data.get("poly3d", []):
                pts = np.asarray(p["val"], dtype=np.float64).reshape(-1, 3)
                pts = geo.densify_polyline(pts, 0.5)
                P = geo.transform_points(scene.transform(p["coordinate_system"], camera, frame.index), pts)
                uv, valid = geo.project_points(P, K, min_depth=0.5)
                _draw_valid_polyline(img, uv, valid, RAIL_COLOR, 2)

    if draw_boxes:
        boxes = _cuboids_for(frame, lidar or scene.lidars[0])
        for a in boxes:
            T = scene.transform(a.coordinate_system, camera, frame.index)
            C = geo.transform_points(T, a.corners())
            uv, valid = geo.project_points(C, K, min_depth=0.5)
            col = box_color(a)
            for i, j in geo.CUBOID_EDGES:
                if valid[i] and valid[j]:
                    cv2.line(img, tuple(np.round(uv[i]).astype(int)), tuple(np.round(uv[j]).astype(int)),
                             col, 2, cv2.LINE_AA)
            if valid.any():
                top = uv[valid][np.argmin(uv[valid, 1])]
                cv2.putText(img, f"{a.cls} {a.distance:.0f}m", (int(top[0]) - 20, int(top[1]) - 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
    return img


def _draw_valid_polyline(img, uv, valid, color, thickness):
    import cv2

    seg: List[np.ndarray] = []
    for p, ok in zip(uv, valid):
        if ok and np.all(np.abs(p) < 1e5):
            seg.append(p)
        else:
            if len(seg) > 1:
                cv2.polylines(img, [np.round(np.array(seg)).astype(np.int32)], False, color, thickness, cv2.LINE_AA)
            seg = []
    if len(seg) > 1:
        cv2.polylines(img, [np.round(np.array(seg)).astype(np.int32)], False, color, thickness, cv2.LINE_AA)


# ------------------------------------------------------------- 3D viewer ---
def accumulate_points(frames: Sequence[Frame], sensor: str, ref: Frame) -> np.ndarray:
    """Merge several frames' clouds into ``ref``'s sensor frame using ego odometry."""
    scene = ref.scene
    T_ref = geo.invert(scene.transform(sensor, "odom", ref.index))
    chunks = []
    for f in frames:
        pc = f.pointcloud(sensor)
        T = T_ref @ scene.transform(sensor, "odom", f.index)
        out = pc.copy()
        P = geo.transform_points(T, xyz(pc))
        out["x"], out["y"], out["z"] = P[:, 0], P[:, 1], P[:, 2]
        chunks.append(out)
    return np.concatenate(chunks)


def open3d_geometries(frame: Frame, sensor: str = "pandar64", color_by: str = "tag", accumulate: int = 0):
    """Build Open3D geometries (point cloud, rails, boxes) for a frame."""
    import open3d as o3d

    if accumulate > 0:
        ids = [i for i in frame.scene.frame_ids if frame.index - accumulate <= i <= frame.index]
        pc = accumulate_points([frame.scene.frame(i) for i in ids], sensor, frame)
    else:
        pc = frame.pointcloud(sensor)
    geoms = []
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(xyz(pc).astype(np.float64)))
    cloud.colors = o3d.utility.Vector3dVector(point_colors(pc, color_by) / 255.0)
    geoms.append(cloud)
    for poly in frame.rails(cs=sensor).values():
        ls = o3d.geometry.LineSet(
            o3d.utility.Vector3dVector(poly),
            o3d.utility.Vector2iVector([[i, i + 1] for i in range(len(poly) - 1)]),
        )
        ls.paint_uniform_color(np.array(RAIL_COLOR) / 255)
        geoms.append(ls)
    for a in _cuboids_for(frame, sensor):
        ls = o3d.geometry.LineSet(
            o3d.utility.Vector3dVector(a.corners()),
            o3d.utility.Vector2iVector(list(geo.CUBOID_EDGES)),
        )
        ls.paint_uniform_color(np.array(box_color(a)) / 255)
        geoms.append(ls)
    geoms.append(o3d.geometry.TriangleMesh.create_coordinate_frame(size=2.0))
    return geoms


def view3d(frame: Frame, sensor: str = "pandar64", color_by: str = "tag", accumulate: int = 0) -> None:
    """Open an interactive Open3D window (requires a display)."""
    import open3d as o3d

    geoms = open3d_geometries(frame, sensor, color_by, accumulate)
    o3d.visualization.draw_geometries(geoms, window_name=f"{frame.scene.name} #{frame.index} {sensor}")


def export_ply(frame: Frame, path: str, sensor: str = "pandar64", color_by: str = "tag", accumulate: int = 0) -> None:
    """Write the (optionally accumulated) colored point cloud to PLY (no display needed)."""
    import open3d as o3d

    cloud = open3d_geometries(frame, sensor, color_by, accumulate)[0]
    o3d.io.write_point_cloud(path, cloud)
