"""Shared pytest fixtures and validation helpers for the SOSDaR24 test suite.

Provides:
- REMOTION_AVAILABLE flag checking Node.js/Remotion tooling presence.
- JSON Schema Draft-07 manifest validator for Remotion scene_data.json.
- OpenCV video verification helper (`verify_mp4_video`).
- Synthetic mock scene generator supporting realistic environment elements.
"""

from __future__ import annotations

import json
import math
import os
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import jsonschema
import numpy as np
import pytest

from sosdar24 import Scene, find_scene
from sosdar24.pcd import write_pcd

# Check Remotion runtime availability
REMOTION_AVAILABLE = (
    shutil.which("npx") is not None
    and (Path("remotion/src/index.ts").exists() or Path("remotion/package.json").exists())
)

# Standard SE(3) identity and camera transform
_I4 = np.eye(4, dtype=np.float64).ravel().tolist()
_CAM_TRANSFORM = [0.0, 0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]

# Official Remotion scene_data.json Draft-07 Schema
REMOTION_SCENE_SCHEMA: Dict[str, Any] = {
    "$schema": "http://json-schema.org/draft-07/schema#",
    "title": "SOSDaR24RemotionSceneManifest",
    "type": "object",
    "required": [
        "sceneId",
        "sceneName",
        "pathName",
        "fps",
        "durationInFrames",
        "width",
        "height",
        "cameraStream",
        "bevStream",
        "frames",
    ],
    "properties": {
        "sceneId": {"type": "string"},
        "sceneName": {"type": "string"},
        "pathName": {"type": "string"},
        "fps": {"type": "number", "minimum": 1},
        "durationInFrames": {"type": "integer", "minimum": 0},
        "width": {"type": "integer", "minimum": 100},
        "height": {"type": "integer", "minimum": 100},
        "cameraStream": {"type": "string"},
        "bevStream": {"type": "string"},
        "frames": {
            "type": "array",
            "items": {
                "type": "object",
                "required": [
                    "frameIdx",
                    "timestampMs",
                    "speedKmh",
                    "odometry",
                    "dangerActive",
                    "obstacles",
                ],
                "properties": {
                    "frameIdx": {"type": "integer", "minimum": 0},
                    "timestampMs": {"type": "integer"},
                    "speedKmh": {"type": "number", "minimum": 0},
                    "odometry": {
                        "type": "object",
                        "required": ["x", "y", "z", "yaw"],
                        "properties": {
                            "x": {"type": "number"},
                            "y": {"type": "number"},
                            "z": {"type": "number"},
                            "yaw": {"type": "number"},
                        },
                    },
                    "dangerActive": {"type": "boolean"},
                    "obstacles": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "required": [
                                "uid",
                                "cls",
                                "distanceM",
                                "dangerous",
                                "dynamic",
                            ],
                            "properties": {
                                "uid": {"type": "string"},
                                "cls": {"type": "string"},
                                "distanceM": {"type": "number", "minimum": 0},
                                "dangerous": {"type": "boolean"},
                                "dynamic": {"type": "boolean"},
                                "bbox2D": {
                                    "type": ["object", "null"],
                                    "properties": {
                                        "x": {"type": "number"},
                                        "y": {"type": "number"},
                                        "w": {"type": "number"},
                                        "h": {"type": "number"},
                                    },
                                    "required": ["x", "y", "w", "h"],
                                },
                                "corners2D": {
                                    "type": "array",
                                    "items": {
                                        "type": ["array", "null"],
                                        "items": {"type": "number"},
                                        "minItems": 2,
                                        "maxItems": 2,
                                    },
                                },
                            },
                        },
                    },
                    "rails": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "required": ["name", "points2D"],
                            "properties": {
                                "name": {"type": "string"},
                                "points2D": {
                                    "type": "array",
                                    "items": {
                                        "type": "array",
                                        "items": {"type": "number"},
                                        "minItems": 2,
                                        "maxItems": 2,
                                    },
                                },
                                "color": {"type": "string"},
                            },
                        },
                    },
                },
            },
        },
    },
}


def validate_manifest_schema(manifest_data_or_path: Union[dict, str, Path]) -> dict:
    """Validate a Remotion manifest dict or JSON file against the JSON Schema Draft-07 specification.

    Also asserts that no non-standard JSON literals (NaN, Infinity, -Infinity) exist.
    """
    if isinstance(manifest_data_or_path, (str, Path)):
        p = Path(manifest_data_or_path)
        assert p.exists(), f"Manifest file not found: {p}"
        raw_text = p.read_text(encoding="utf-8")
        assert "NaN" not in raw_text, "Manifest contains literal NaN which breaks Node.js JSON.parse"
        assert "Infinity" not in raw_text, "Manifest contains literal Infinity"
        data = json.loads(raw_text)
    else:
        data = manifest_data_or_path
        raw_text = json.dumps(data)
        assert "NaN" not in raw_text, "Manifest dict serializes to NaN literal"
        assert "Infinity" not in raw_text, "Manifest dict serializes to Infinity literal"

    jsonschema.validate(instance=data, schema=REMOTION_SCENE_SCHEMA)
    return data


def verify_mp4_video(
    mp4_path: Union[str, Path],
    expected_width: Optional[int] = None,
    expected_height: Optional[int] = None,
    expected_fps: Optional[float] = None,
    min_frames: int = 1,
    check_non_blank: bool = True,
    min_size_bytes: int = 1024,
) -> Dict[str, Any]:
    """Assert filesystem and container validity of an MP4 video file using OpenCV.

    Verifies:
    1. Level 1: File exists, is regular file, size >= min_size_bytes.
    2. Level 2: cv2.VideoCapture opens container, decodes frame 0, conforms to dimensions and FPS.
    """
    p = Path(mp4_path)
    assert p.exists(), f"Video file not found at {p}"
    assert p.is_file(), f"Video path is not a regular file: {p}"
    size = p.stat().st_size
    assert size >= min_size_bytes, f"Video size ({size} bytes) below minimum threshold ({min_size_bytes} bytes)"

    cap = cv2.VideoCapture(str(p))
    assert cap.isOpened(), f"OpenCV failed to open video container at {p}"
    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if expected_width is not None:
            assert width == expected_width, f"Expected width {expected_width}, got {width}"
        if expected_height is not None:
            assert height == expected_height, f"Expected height {expected_height}, got {height}"
        if expected_fps is not None:
            assert abs(fps - expected_fps) <= 1.0, f"Expected FPS ~{expected_fps}, got {fps}"
        assert frame_count >= min_frames, f"Frame count ({frame_count}) < min required ({min_frames})"

        ret, frame0 = cap.read()
        assert ret and frame0 is not None, f"Failed to decode first frame from {p}"
        assert frame0.ndim == 3 and frame0.shape[2] == 3, f"Unexpected decoded frame shape: {frame0.shape}"

        if check_non_blank:
            std_dev = float(np.std(frame0))
            assert std_dev > 1.0, f"Frame 0 appears blank/solid (standard deviation = {std_dev:.2f})"

        return {
            "path": str(p),
            "width": width,
            "height": height,
            "fps": fps,
            "frame_count": frame_count,
            "size_bytes": size,
            "frame0_std": float(np.std(frame0)),
        }
    finally:
        cap.release()


def create_synthetic_scene(
    root: Path,
    scene_name: str = "007_urban_03_01_01",
    n_frames: int = 3,
    image_size: Tuple[int, int] = (1232, 1028),
    include_realistic_objects: bool = True,
) -> Path:
    """Create a fully valid synthetic SOSDaR24 scene directory for isolated unit testing.

    Includes:
    - streams/tele15 and streams/pandar64 PCD binary files
    - streams/camera PNG test images
    - openlabel JSON metadata with sensors, rails, ego transforms, and optional realistic elements
    """
    scene_dir = root / "SOSDaR24_part_01" / scene_name
    for stream in ("tele15", "pandar64", "camera"):
        (scene_dir / "streams" / stream).mkdir(parents=True, exist_ok=True)

    dt_pcd = np.dtype([
        ("x", "<f4"),
        ("y", "<f4"),
        ("z", "<f4"),
        ("object_id", "<u4"),
        ("object_tag", "<u4"),
    ])

    img_w, img_h = image_size
    frames_dict: Dict[str, Any] = {}

    for i in range(n_frames):
        ts = 1000 + 50 * i
        ego = np.eye(4, dtype=np.float64)
        ego[0, 3] = 100.0 + 1.2 * i
        ego[1, 3] = 50.0
        ego[2, 3] = 1.7

        # 1. Point Cloud
        pc = np.zeros(6, dtype=dt_pcd)
        pc["x"] = [15.0, 15.5, 30.0, 5.0, 10.0, 25.0]
        pc["y"] = [0.0, 0.2, -1.0, 0.8, -0.8, 1.5]
        pc["z"] = [-1.0, -1.0, 0.5, -1.33, -1.33, 0.0]
        pc["object_id"] = [5, 5, 10, 1, 2, 20]
        pc["object_tag"] = [12, 12, 14, 32, 32, 16]

        for s in ("tele15", "pandar64"):
            write_pcd(scene_dir / "streams" / s / f"{ts}.pcd", pc)

        # 2. Camera Image (test pattern with rail lines)
        test_img = np.zeros((img_h, img_w, 3), dtype=np.uint8)
        # Synthetic horizon and track
        test_img[: img_h // 2, :] = [45, 30, 20]  # dark sky
        test_img[img_h // 2 :, :] = [30, 45, 35]  # ground
        # Rails
        cv2.line(test_img, (img_w // 2 - 80, img_h), (img_w // 2 - 20, img_h // 2), (0, 255, 136), 3)
        cv2.line(test_img, (img_w // 2 + 80, img_h), (img_w // 2 + 20, img_h // 2), (0, 255, 136), 3)
        cv2.putText(
            test_img,
            f"FRAME {i} TS {ts}",
            (40, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (255, 255, 255),
            2,
        )
        cv2.imwrite(str(scene_dir / "streams" / "camera" / f"{ts}.png"), test_img)

        # 3. Frame Objects
        objects: Dict[str, Any] = {
            "1": {
                "object_data": {
                    "poly3d": [{
                        "name": "rail_poly3d",
                        "coordinate_system": "tele15",
                        "val": [0, 0.8, -1.33, 10, 0.8, -1.33, 20, 0.8, -1.33],
                    }]
                }
            },
            "2": {
                "object_data": {
                    "poly3d": [{
                        "name": "rail_poly3d",
                        "coordinate_system": "tele15",
                        "val": [0, -0.8, -1.33, 10, -0.8, -1.33, 20, -0.8, -1.33],
                    }]
                }
            },
            "5": {
                "object_data": {
                    "text": [{"name": "class", "val": "pedestrian"}],
                    "cuboid": [{
                        "name": "cuboid_3d_pandar64",
                        "coordinate_system": "pandar64",
                        "val": [15.0 - i * 0.5, 0.5, 0.0, 0, 0, 0, 0.8, 0.8, 1.8],
                    }],
                    "boolean": [
                        {"name": "dynamic", "val": True},
                        {"name": "dangerous", "val": True},
                    ],
                }
            },
        }

        if include_realistic_objects:
            # Realistic Environment Objects from user requirements:
            # road_sign, building, overbridge, cattle, tree
            objects.update({
                "10": {
                    "object_data": {
                        "text": [{"name": "class", "val": "road_sign"}],
                        "cuboid": [{
                            "name": "cuboid_3d_pandar64",
                            "coordinate_system": "pandar64",
                            "val": [22.0, 4.0, 0.5, 0, 0, 0, 0.5, 0.5, 2.2],
                        }],
                        "boolean": [{"name": "dynamic", "val": False}, {"name": "dangerous", "val": False}],
                    }
                },
                "20": {
                    "object_data": {
                        "text": [{"name": "class", "val": "building"}],
                        "cuboid": [{
                            "name": "cuboid_3d_pandar64",
                            "coordinate_system": "pandar64",
                            "val": [35.0, -12.0, 3.0, 0, 0, 0, 10.0, 8.0, 6.0],
                        }],
                        "boolean": [{"name": "dynamic", "val": False}, {"name": "dangerous", "val": False}],
                    }
                },
                "30": {
                    "object_data": {
                        "text": [{"name": "class", "val": "overbridge"}],
                        "cuboid": [{
                            "name": "cuboid_3d_pandar64",
                            "coordinate_system": "pandar64",
                            "val": [50.0, 0.0, 6.0, 0, 0, 0, 8.0, 25.0, 4.0],
                        }],
                        "boolean": [{"name": "dynamic", "val": False}, {"name": "dangerous", "val": False}],
                    }
                },
                "40": {
                    "object_data": {
                        "text": [{"name": "class", "val": "cattle"}],
                        "cuboid": [{
                            "name": "cuboid_3d_pandar64",
                            "coordinate_system": "pandar64",
                            "val": [28.0, 2.5, -0.2, 0, 0, 0, 2.0, 1.0, 1.5],
                        }],
                        "boolean": [{"name": "dynamic", "val": True}, {"name": "dangerous", "val": False}],
                    }
                },
                "50": {
                    "object_data": {
                        "text": [{"name": "class", "val": "tree"}],
                        "cuboid": [{
                            "name": "cuboid_3d_pandar64",
                            "coordinate_system": "pandar64",
                            "val": [18.0, -5.0, 1.0, 0, 0, 0, 3.0, 3.0, 5.0],
                        }],
                        "boolean": [{"name": "dynamic", "val": False}, {"name": "dangerous", "val": False}],
                    }
                },
            })

        frames_dict[str(i)] = {
            "frame_properties": {
                "transforms": {
                    "ego_train_to_odom": {
                        "src": "ego_train",
                        "dst": "odom",
                        "transform_src_to_dst": {"matrix4x4": ego.ravel().tolist()},
                        "odometry_xyzypr": [100.0 + 1.2 * i, 50.0, 1.7, 0.0, 0.0, 0.0],
                    }
                },
                "streams": {
                    s: {
                        "stream_properties": {
                            "uri": f"streams/{s}/{ts}.{'png' if s == 'camera' else 'pcd'}"
                        }
                    }
                    for s in ("tele15", "pandar64", "camera")
                },
            },
            "objects": objects,
        }

    all_objects = {
        "0": {"name": "ego_train", "type": "train"},
        "1": {"name": "left_rail", "type": "rail", "frame_intervals": [{"frame_start": 0, "frame_end": n_frames - 1}]},
        "2": {"name": "right_rail", "type": "rail", "frame_intervals": [{"frame_start": 0, "frame_end": n_frames - 1}]},
        "5": {"name": "pedestrian_5", "type": "pedestrian", "frame_intervals": [{"frame_start": 0, "frame_end": n_frames - 1}]},
    }
    if include_realistic_objects:
        all_objects.update({
            "10": {"name": "road_sign_10", "type": "road_sign", "frame_intervals": [{"frame_start": 0, "frame_end": n_frames - 1}]},
            "20": {"name": "building_20", "type": "building", "frame_intervals": [{"frame_start": 0, "frame_end": n_frames - 1}]},
            "30": {"name": "overbridge_30", "type": "overbridge", "frame_intervals": [{"frame_start": 0, "frame_end": n_frames - 1}]},
            "40": {"name": "cattle_40", "type": "cattle", "frame_intervals": [{"frame_start": 0, "frame_end": n_frames - 1}]},
            "50": {"name": "tree_50", "type": "tree", "frame_intervals": [{"frame_start": 0, "frame_end": n_frames - 1}]},
        })

    openlabel = {
        "openlabel": {
            "metadata": {"schema_version": "1.0.0", "rec_file": f"{scene_name}.log"},
            "coordinate_systems": {
                "odom": {"type": "scene_cs", "parent": "", "children": ["ego_train"]},
                "ego_train": {
                    "type": "local_cs",
                    "parent": "odom",
                    "children": ["tele15", "pandar64", "camera"],
                    "pose_wrt_parent": {"matrix4x4": _I4},
                },
                "tele15": {
                    "type": "sensor_cs",
                    "parent": "ego_train",
                    "pose_wrt_parent": {"matrix4x4": _I4},
                },
                "pandar64": {
                    "type": "sensor_cs",
                    "parent": "ego_train",
                    "pose_wrt_parent": {"matrix4x4": _I4},
                },
                "camera": {
                    "type": "sensor_cs",
                    "parent": "ego_train",
                    "pose_wrt_parent": {"matrix4x4": _CAM_TRANSFORM},
                },
            },
            "objects": all_objects,
            "streams": {
                "tele15": {"type": "lidar"},
                "pandar64": {"type": "lidar"},
                "camera": {
                    "type": "camera",
                    "stream_properties": {
                        "intrinsics_pinhole": {
                            "width_px": img_w,
                            "height_px": img_h,
                            "camera_matrix_3x4": [700.0, 0.0, img_w / 2.0, 0.0, 0.0, 700.0, img_h / 2.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                        }
                    },
                },
            },
            "frames": frames_dict,
            "frame_intervals": [{"frame_start": 0, "frame_end": n_frames - 1}],
        }
    }

    (scene_dir / f"{scene_name}.json").write_text(json.dumps(openlabel, indent=2))
    return scene_dir


# Pytest Fixtures

@pytest.fixture
def manifest_validator():
    """Fixture providing manifest validation against Draft-07 JSON Schema."""
    return validate_manifest_schema


@pytest.fixture
def video_verifier():
    """Fixture providing OpenCV MP4 container and decoding validation."""
    return verify_mp4_video


@pytest.fixture
def synthetic_scene(tmp_path: Path) -> Scene:
    """Fixture providing an isolated 3-frame synthetic Scene with realistic environment elements."""
    scene_dir = create_synthetic_scene(tmp_path, n_frames=3, include_realistic_objects=True)
    info = find_scene(7, tmp_path)
    return Scene(info)
