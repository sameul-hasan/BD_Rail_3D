"""OpenLABEL scene/frame access for SOSDaR24.

Coordinate systems in every scene::

    odom (scene_cs)
     └── ego_train (local_cs)     per-frame transform ``ego_train_to_odom``
          ├── tele15   (sensor_cs, Livox Tele-15, Risley prism)
          ├── pandar64 (sensor_cs, Hesai Pandar64, surround)
          └── camera   (sensor_cs, pinhole, z forward)

``pose_wrt_parent`` matrices map points from the child CS to the parent CS.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np

from . import geometry as geo
from .index import SceneInfo
from .pcd import read_pcd

PathLike = Union[str, os.PathLike]


@dataclass(frozen=True)
class ObjectMeta:
    uid: str
    name: str
    type: str
    frame_intervals: Tuple[Tuple[int, int], ...] = ()

    def in_frame(self, i: int) -> bool:
        return any(a <= i <= b for a, b in self.frame_intervals)


@dataclass
class Annotation:
    """A cuboid annotation of an object in a single frame."""

    uid: str
    name: str
    type: str
    cls: str
    coordinate_system: str
    val: np.ndarray  # [x, y, z, rx, ry, rz, sx, sy, sz]
    attributes: Dict[str, object] = field(default_factory=dict)

    @property
    def center(self) -> np.ndarray:
        return self.val[:3]

    @property
    def rotation(self) -> np.ndarray:
        return self.val[3:6]

    @property
    def size(self) -> np.ndarray:
        return self.val[6:9]

    @property
    def dynamic(self) -> bool:
        return bool(self.attributes.get("dynamic", False))

    @property
    def dangerous(self) -> bool:
        return bool(self.attributes.get("dangerous", False))

    @property
    def distance(self) -> float:
        return float(np.linalg.norm(self.val[:2]))

    def corners(self) -> np.ndarray:
        return geo.cuboid_corners(self.val)

    def contains(self, pts: np.ndarray, margin: float = 0.0) -> np.ndarray:
        return geo.points_in_cuboid(pts, self.val, margin)


class Scene:
    """One SOSDaR24 scene (OpenLABEL file + sensor streams)."""

    def __init__(self, source: Union[SceneInfo, PathLike]):
        if isinstance(source, SceneInfo):
            self.info = source
        else:
            p = Path(source)
            self.info = SceneInfo.from_dir(p.parent if p.is_file() else p)
        with open(self.info.json, "r") as f:
            self._ol = json.load(f)["openlabel"]
        self._frames = self._ol.get("frames", {})
        self._frame_ids = sorted(int(k) for k in self._frames)

    # ------------------------------------------------------------------ basics
    @property
    def name(self) -> str:
        return self.info.name

    @property
    def dir(self) -> Path:
        return self.info.dir

    @property
    def raw(self) -> dict:
        """The raw ``openlabel`` dictionary."""
        return self._ol

    @property
    def frame_ids(self) -> List[int]:
        return self._frame_ids

    def __len__(self) -> int:
        return len(self._frame_ids)

    def __iter__(self) -> Iterator["Frame"]:
        for i in self._frame_ids:
            yield self.frame(i)

    def __repr__(self) -> str:
        return f"Scene({self.name!r}, frames={len(self)}, objects={len(self.objects)})"

    @property
    def streams(self) -> Dict[str, dict]:
        return self._ol.get("streams", {})

    @property
    def sensors(self) -> List[str]:
        return list(self.streams)

    @property
    def lidars(self) -> List[str]:
        return [k for k, v in self.streams.items() if v.get("type") == "lidar"]

    @property
    def cameras(self) -> List[str]:
        return [k for k, v in self.streams.items() if v.get("type") == "camera"]

    def intrinsics(self, camera: str = "camera") -> np.ndarray:
        """3x4 camera matrix."""
        p = self.streams[camera]["stream_properties"]["intrinsics_pinhole"]
        return np.asarray(p["camera_matrix_3x4"], dtype=np.float64).reshape(3, 4)

    def image_size(self, camera: str = "camera") -> Tuple[int, int]:
        p = self.streams[camera]["stream_properties"]["intrinsics_pinhole"]
        return int(p["width_px"]), int(p["height_px"])

    @cached_property
    def objects(self) -> Dict[str, ObjectMeta]:
        out = {}
        for uid, o in self._ol.get("objects", {}).items():
            fi = tuple((d["frame_start"], d["frame_end"]) for d in o.get("frame_intervals", []))
            out[uid] = ObjectMeta(uid=uid, name=o.get("name", uid), type=o.get("type", ""), frame_intervals=fi)
        return out

    def objects_of_type(self, *types: str) -> List[ObjectMeta]:
        return [o for o in self.objects.values() if o.type in types]

    @property
    def obstacles(self) -> List[ObjectMeta]:
        """All annotated objects except the ego train and the rails."""
        return [o for o in self.objects.values() if o.type not in ("train", "rail")]

    # -------------------------------------------------------- coordinate frames
    @property
    def coordinate_systems(self) -> Dict[str, dict]:
        return self._ol.get("coordinate_systems", {})

    def _parent_transform(self, cs: str, frame: Optional[int]) -> Tuple[str, np.ndarray]:
        node = self.coordinate_systems[cs]
        parent = node.get("parent", "")
        if frame is not None:
            tr = self._frames[str(frame)].get("frame_properties", {}).get("transforms", {})
            for t in tr.values():
                if t.get("src") == cs and t.get("dst") == parent:
                    return parent, geo.matrix4x4(t["transform_src_to_dst"]["matrix4x4"])
        pose = node.get("pose_wrt_parent")
        return parent, geo.matrix4x4(pose["matrix4x4"]) if pose else np.eye(4)

    def _to_root(self, cs: str, frame: Optional[int]) -> Tuple[List[str], np.ndarray]:
        chain, T = [cs], np.eye(4)
        while self.coordinate_systems[cs].get("parent"):
            parent, P = self._parent_transform(cs, frame)
            T = P @ T
            cs = parent
            chain.append(cs)
        return chain, T

    def transform(self, src: str, dst: str, frame: Optional[int] = None) -> np.ndarray:
        """4x4 matrix mapping points from ``src`` CS to ``dst`` CS.

        ``frame`` is required when the chain crosses ``ego_train`` <-> ``odom``.
        """
        if src == dst:
            return np.eye(4)
        _, Ts = self._to_root(src, frame)
        _, Td = self._to_root(dst, frame)
        return geo.invert(Td) @ Ts

    # ------------------------------------------------------------------ frames
    def frame(self, i: int) -> "Frame":
        if str(i) not in self._frames:
            raise IndexError(f"{self.name}: frame {i} not in [0, {self._frame_ids[-1]}]")
        return Frame(self, i)

    def ego_trajectory(self) -> np.ndarray:
        """(N, 3) ego position in ``odom`` for every frame."""
        return np.array([self.frame(i).ego_to_odom[:3, 3] for i in self._frame_ids])


class Frame:
    """A single synchronized time step of a scene."""

    def __init__(self, scene: Scene, index: int):
        self.scene = scene
        self.index = index
        self._raw = scene._frames[str(index)]

    def __repr__(self) -> str:
        return f"Frame({self.scene.name!r}, {self.index}, t={self.timestamp_ms})"

    @property
    def raw(self) -> dict:
        return self._raw

    @property
    def _props(self) -> dict:
        return self._raw.get("frame_properties", {})

    def uri(self, sensor: str) -> Path:
        rel = self._props["streams"][sensor]["stream_properties"]["uri"]
        return self.scene.dir / rel

    @property
    def timestamp_ms(self) -> Optional[int]:
        streams = self._props.get("streams", {})
        for s in streams:
            stem = Path(streams[s]["stream_properties"]["uri"]).stem
            if stem.isdigit():
                return int(stem)
        return None

    @property
    def ego_to_odom(self) -> np.ndarray:
        return self.scene.transform("ego_train", "odom", self.index)

    @property
    def odometry_xyzypr(self) -> Optional[np.ndarray]:
        for t in self._props.get("transforms", {}).values():
            if "odometry_xyzypr" in t:
                return np.asarray(t["odometry_xyzypr"], dtype=np.float64)
        return None

    # ---- sensor data
    def pointcloud(self, sensor: str = "pandar64") -> np.ndarray:
        """Structured array with fields ``x y z object_id object_tag`` (sensor CS)."""
        return read_pcd(self.uri(sensor))

    def image(self, camera: str = "camera") -> np.ndarray:
        """RGB uint8 image."""
        import cv2

        img = cv2.imread(str(self.uri(camera)), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(self.uri(camera))
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # ---- annotations
    def _object_data(self) -> Iterator[Tuple[str, dict]]:
        for uid, o in self._raw.get("objects", {}).items():
            yield uid, o.get("object_data", {})

    def rails(self, cs: Optional[str] = None) -> Dict[str, np.ndarray]:
        """Rail polylines ``{"left_rail": (K,3), "right_rail": (K,3)}``.

        Returned in their native CS (``tele15``) or transformed into ``cs``.
        """
        out = {}
        for uid, data in self._object_data():
            for p in data.get("poly3d", []):
                pts = np.asarray(p["val"], dtype=np.float64).reshape(-1, 3)
                if cs is not None and cs != p.get("coordinate_system", cs):
                    pts = geo.transform_points(self.scene.transform(p["coordinate_system"], cs, self.index), pts)
                name = self.scene.objects[uid].name if uid in self.scene.objects else uid
                out[name] = pts
        return out

    def track_centerline(self, cs: Optional[str] = None) -> Optional[np.ndarray]:
        r = self.rails(cs)
        if "left_rail" in r and "right_rail" in r and len(r["left_rail"]) == len(r["right_rail"]):
            return (r["left_rail"] + r["right_rail"]) / 2.0
        return None

    def cuboids(self, sensor: Optional[str] = None, cs: Optional[str] = None) -> List[Annotation]:
        """Cuboid annotations visible in this frame.

        ``sensor`` selects the per-sensor box (``cuboid_3d_<sensor>``); objects are only
        annotated for a sensor in the frames where that sensor observes them.
        With ``sensor=None`` all boxes are returned (one per object and sensor).
        ``cs`` optionally re-expresses boxes in another coordinate system.
        """
        out = []
        for uid, data in self._object_data():
            meta = self.scene.objects.get(uid)
            texts = {t["name"]: t["val"] for t in data.get("text", [])}
            attrs: Dict[str, object] = {b["name"]: b["val"] for b in data.get("boolean", [])}
            attrs.update({n["name"]: n["val"] for n in data.get("num", [])})
            attrs.update(texts)
            for c in data.get("cuboid", []):
                ccs = c.get("coordinate_system", "")
                if sensor is not None and ccs != sensor and not c["name"].endswith(sensor):
                    continue
                val = np.asarray(c["val"], dtype=np.float64)
                if cs is not None and cs != ccs:
                    T = self.scene.transform(ccs, cs, self.index) @ geo.cuboid_pose(val)
                    R = T[:3, :3]
                    rx = np.arctan2(R[2, 1], R[2, 2])
                    ry = np.arcsin(-np.clip(R[2, 0], -1, 1))
                    rz = np.arctan2(R[1, 0], R[0, 0])
                    val = np.concatenate([T[:3, 3], [rx, ry, rz], val[6:9]])
                    ccs = cs
                out.append(Annotation(
                    uid=uid,
                    name=meta.name if meta else uid,
                    type=meta.type if meta else "",
                    cls=str(texts.get("class", meta.type if meta else "")),
                    coordinate_system=ccs,
                    val=val,
                    attributes=attrs,
                ))
        return out

