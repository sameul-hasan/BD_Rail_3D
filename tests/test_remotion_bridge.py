"""Unit tests for Remotion bridge data export, rendering invocation, and CLI."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

import sosdar24 as sd
from sosdar24 import cli
from sosdar24 import geometry as geo
from sosdar24.openlabel import Annotation
from sosdar24.pcd import write_pcd
from sosdar24.remotion import (
    compute_speeds,
    default_export_dir,
    default_remotion_dir,
    export_scene_to_remotion,
    project_cuboid_to_camera,
    project_rails_to_camera,
    render_remotion_video,
    scale_camera_intrinsics,
)


# ---------------------------------------------------------------------------
# Fixtures and Mock Scene Generator
# ---------------------------------------------------------------------------

def _create_mock_scene_dir(
    root: Path,
    scene_name: str = "085_urban_05_03_03",
    num_frames: int = 4,
    dt_ms: int = 50,
    dx: float = 1.0,
    dy: float = 0.0,
    pedestrian_dangerous: bool = True,
    cuboid_x: float = 20.0,
) -> Path:
    """Create a fully compliant OpenLABEL scene directory with known geometry."""
    d = root / "SOSDaR24_part_05" / scene_name
    for s in ("tele15", "pandar64", "camera"):
        (d / "streams" / s).mkdir(parents=True, exist_ok=True)

    dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("object_id", "<u4"), ("object_tag", "<u4")])
    frames = {}
    I4 = np.eye(4).ravel().tolist()
    # Camera CS: z fwd, x right, y down. Ego CS: x fwd, y left, z up.
    # camera_to_ego: x_ego = z_cam, y_ego = -x_cam, z_ego = -y_cam
    CAM = [0, 0, 1, 0, -1, 0, 0, 0, 0, -1, 0, 0, 0, 0, 0, 1]

    for i in range(num_frames):
        ts = 1000 + i * dt_ms
        ego = np.eye(4)
        ego[0, 3] = 100.0 + i * dx
        ego[1, 3] = 50.0 + i * dy
        ego[2, 3] = 1.7

        pc = np.zeros(4, dt)
        pc["x"] = [20.0, 20.0, 30.0, 5.0]
        pc["object_id"] = [707, 707, 0, 0]
        pc["object_tag"] = [12, 12, 0, 32]
        for s in ("tele15", "pandar64"):
            write_pcd(d / "streams" / s / f"{ts}.pcd", pc)

        # Create dummy camera image
        (d / "streams" / "camera" / f"{ts}.png").write_bytes(b"\x89PNG\r\n\x1a\n")

        # Cuboid ahead in pandar64 (aligned with ego_train)
        cub = [cuboid_x, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 2.0]
        is_dangerous = pedestrian_dangerous if i > 0 else False

        frames[str(i)] = {
            "frame_properties": {
                "transforms": {
                    "ego_train_to_odom": {
                        "src": "ego_train",
                        "dst": "odom",
                        "transform_src_to_dst": {"matrix4x4": ego.ravel().tolist()},
                        "odometry_xyzypr": [100.0 + i * dx, 50.0 + i * dy, 1.7, 0.0, 0.0, 0.0],
                    }
                },
                "streams": {
                    s: {"stream_properties": {"uri": f"streams/{s}/{ts}.{'png' if s == 'camera' else 'pcd'}"}}
                    for s in ("tele15", "pandar64", "camera")
                },
            },
            "objects": {
                "1": {
                    "object_data": {
                        "poly3d": [
                            {"name": "rail_poly3d", "coordinate_system": "tele15", "val": [0, 0.8, -1.3, 20, 0.8, -1.3]}
                        ]
                    }
                },
                "2": {
                    "object_data": {
                        "poly3d": [
                            {"name": "rail_poly3d", "coordinate_system": "tele15", "val": [0, -0.8, -1.3, 20, -0.8, -1.3]}
                        ]
                    }
                },
                "707": {
                    "object_data": {
                        "text": [{"name": "class", "val": "obstacle"}],
                        "cuboid": [
                            {"name": "cuboid_3d_pandar64", "coordinate_system": "pandar64", "val": cub},
                            {"name": "cuboid_3d_tele15", "coordinate_system": "tele15", "val": cub},
                        ],
                        "boolean": [{"name": "dynamic", "val": False}, {"name": "dangerous", "val": is_dangerous}],
                    }
                },
            },
        }

    ol = {
        "openlabel": {
            "metadata": {"schema_version": "1.0.0", "rec_file": f"{scene_name}.log"},
            "coordinate_systems": {
                "odom": {"type": "scene_cs", "parent": "", "children": ["ego_train"]},
                "ego_train": {
                    "type": "local_cs",
                    "parent": "odom",
                    "children": ["tele15", "pandar64", "camera"],
                    "pose_wrt_parent": {"matrix4x4": I4},
                },
                "tele15": {"type": "sensor_cs", "parent": "ego_train", "pose_wrt_parent": {"matrix4x4": I4}},
                "pandar64": {"type": "sensor_cs", "parent": "ego_train", "pose_wrt_parent": {"matrix4x4": I4}},
                "camera": {"type": "sensor_cs", "parent": "ego_train", "pose_wrt_parent": {"matrix4x4": CAM}},
            },
            "objects": {
                "0": {"name": "ego_train", "type": "train"},
                "1": {"name": "left_rail", "type": "rail"},
                "2": {"name": "right_rail", "type": "rail"},
                "707": {"name": "obstacle_707", "type": "obstacle"},
            },
            "streams": {
                "tele15": {"type": "lidar"},
                "pandar64": {"type": "lidar"},
                "camera": {
                    "type": "camera",
                    "stream_properties": {
                        "intrinsics_pinhole": {
                            "width_px": 1232,
                            "height_px": 1028,
                            "camera_matrix_3x4": [700, 0, 616, 0, 0, 700, 514, 0, 0, 0, 1, 0],
                        }
                    },
                },
            },
            "frames": frames,
        }
    }
    (d / f"{scene_name}.json").write_text(json.dumps(ol))
    return d


@pytest.fixture
def mock_scene(tmp_path):
    scene_dir = _create_mock_scene_dir(tmp_path, num_frames=4, dt_ms=100, dx=1.0, dy=0.0)
    return sd.Scene(scene_dir)


# ---------------------------------------------------------------------------
# 1. Speed Calculation Tests
# ---------------------------------------------------------------------------

def test_speed_stationary(tmp_path):
    """When ego coordinates do not change, speed must be exactly 0.0 km/h."""
    scene_dir = _create_mock_scene_dir(tmp_path, num_frames=3, dt_ms=100, dx=0.0, dy=0.0)
    scene = sd.Scene(scene_dir)
    out_dir = tmp_path / "remotion_export"
    manifest_path = export_scene_to_remotion(scene, out_dir=out_dir)

    data = json.loads(Path(manifest_path).read_text())
    for f in data["frames"]:
        assert f["speedKmh"] == pytest.approx(0.0)


def test_speed_moving_forward_and_diagonal(tmp_path):
    """Verify v = (sqrt(dx^2 + dy^2) / dt) * 3.6 for forward and diagonal motion."""
    # dx = 3.0m, dy = 4.0m -> dist = 5.0m; dt = 500ms = 0.5s -> v = (5.0 / 0.5) * 3.6 = 36.0 km/h
    scene_dir = _create_mock_scene_dir(tmp_path, num_frames=3, dt_ms=500, dx=3.0, dy=4.0)
    scene = sd.Scene(scene_dir)
    out_dir = tmp_path / "remotion_export"
    manifest_path = export_scene_to_remotion(scene, out_dir=out_dir)

    data = json.loads(Path(manifest_path).read_text())
    # Frame 1 and 2 should have 36.0 km/h
    assert data["frames"][1]["speedKmh"] == pytest.approx(36.0, rel=1e-3)
    assert data["frames"][2]["speedKmh"] == pytest.approx(36.0, rel=1e-3)


def test_speed_first_frame(mock_scene, tmp_path):
    """First frame should have a valid non-negative float speed without crashing."""
    out_dir = tmp_path / "remotion_export"
    manifest_path = export_scene_to_remotion(mock_scene, out_dir=out_dir)

    data = json.loads(Path(manifest_path).read_text())
    v0 = data["frames"][0]["speedKmh"]
    assert isinstance(v0, (int, float))
    assert v0 >= 0.0


def test_speed_zero_or_negative_dt(tmp_path):
    """Non-positive dt (dt <= 0) must not divide by zero or emit NaN; must default safely."""
    # Create scene with identical timestamps (dt_ms = 0)
    scene_dir = _create_mock_scene_dir(tmp_path, num_frames=3, dt_ms=0, dx=2.0, dy=0.0)
    scene = sd.Scene(scene_dir)
    out_dir = tmp_path / "remotion_export"
    manifest_path = export_scene_to_remotion(scene, out_dir=out_dir)

    data = json.loads(Path(manifest_path).read_text())
    for f in data["frames"]:
        assert isinstance(f["speedKmh"], (int, float))
        assert not np.isnan(f["speedKmh"])
        assert not np.isinf(f["speedKmh"])


# ---------------------------------------------------------------------------
# 2. 3D Cuboid Projection & Danger Evaluation Tests
# ---------------------------------------------------------------------------

def test_cuboid_projection_in_camera_view(mock_scene, tmp_path):
    """Verify 3D cuboid corners project to 2D camera coordinates and bbox2D is valid."""
    out_dir = tmp_path / "remotion_export"
    manifest_path = export_scene_to_remotion(mock_scene, out_dir=out_dir)
    data = json.loads(Path(manifest_path).read_text())

    f0 = data["frames"][0]
    assert len(f0["obstacles"]) >= 1
    obs = f0["obstacles"][0]

    # Verify 8 2D corners
    assert len(obs["corners2D"]) == 8
    for pt in obs["corners2D"]:
        assert len(pt) == 2
        assert not np.isnan(pt[0]) and not np.isnan(pt[1])

    # Verify 2D bounding box
    bbox = obs["bbox2D"]
    assert all(k in bbox for k in ("x", "y", "w", "h"))
    assert bbox["w"] > 0
    assert bbox["h"] > 0


def test_cuboid_behind_camera_handling():
    """Verify cuboids behind the camera produce null bbox2D and None corners."""
    # Dummy annotation located behind camera (z = -20m in camera CS)
    # camera matrix:
    K = np.array([[700, 0, 616, 0], [0, 700, 514, 0], [0, 0, 1, 0]], dtype=np.float64)
    cub = Annotation(
        uid="999",
        name="test_behind",
        type="obstacle",
        cls="obstacle",
        coordinate_system="camera",
        val=np.array([0.0, 0.0, -20.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0]),
    )
    mock_sc = MagicMock()
    mock_sc.transform.return_value = np.eye(4)

    bbox2D, corners2D = project_cuboid_to_camera(cub, mock_sc, 0, K)
    assert bbox2D is None
    assert all(c is None for c in corners2D)


def test_cuboid_deduplication_by_uid(mock_scene, tmp_path):
    """Obstacles annotated across multiple LiDARs must only appear once per UID in obstacles."""
    out_dir = tmp_path / "remotion_export"
    manifest_path = export_scene_to_remotion(mock_scene, out_dir=out_dir)
    data = json.loads(Path(manifest_path).read_text())

    for f in data["frames"]:
        uids = [o["uid"] for o in f["obstacles"]]
        assert len(uids) == len(set(uids)), f"Duplicate obstacle UIDs found: {uids}"


def test_danger_flag_and_active_state(mock_scene, tmp_path):
    """dangerActive must be True if any obstacle is dangerous, and False otherwise."""
    out_dir = tmp_path / "remotion_export"
    manifest_path = export_scene_to_remotion(mock_scene, out_dir=out_dir)
    data = json.loads(Path(manifest_path).read_text())

    # In our fixture: frame 0 dangerous is False, frames 1..3 dangerous is True
    assert data["frames"][0]["dangerActive"] is False
    assert data["frames"][1]["dangerActive"] is True
    assert data["frames"][2]["dangerActive"] is True


# ---------------------------------------------------------------------------
# 3. export_scene_to_remotion Schema & File Tests
# ---------------------------------------------------------------------------

def test_export_directory_creation_and_file_generation(mock_scene, tmp_path):
    """Output directory should be created and scene_data.json written."""
    out_dir = tmp_path / "new_dir" / "nested_dir"
    manifest_path = export_scene_to_remotion(mock_scene, out_dir=out_dir)

    assert Path(manifest_path).exists()
    assert Path(manifest_path).name == "scene_data.json"


def test_export_json_schema_compliance(mock_scene, tmp_path):
    """Verify top-level and per-frame schema matches PROJECT.md § Interface Contracts."""
    out_dir = tmp_path / "remotion_export"
    manifest_path = export_scene_to_remotion(mock_scene, out_dir=out_dir)
    data = json.loads(Path(manifest_path).read_text())

    # Top-level schema
    required_top_keys = {
        "sceneId", "sceneName", "pathName", "fps", "durationInFrames",
        "width", "height", "cameraStream", "bevStream", "frames"
    }
    assert required_top_keys <= set(data.keys())
    assert isinstance(data["fps"], int)
    assert isinstance(data["durationInFrames"], int)
    assert data["durationInFrames"] == len(data["frames"])

    # Frame schema
    required_frame_keys = {"frameIdx", "timestampMs", "speedKmh", "odometry", "dangerActive", "obstacles"}
    for f in data["frames"]:
        assert required_frame_keys <= set(f.keys())
        assert set(f["odometry"].keys()) == {"x", "y", "z", "yaw"}


def test_export_stride_and_frame_duration(mock_scene, tmp_path):
    """With stride=2, exported frames count should be reduced accordingly."""
    out_dir = tmp_path / "remotion_export"
    manifest_path = export_scene_to_remotion(mock_scene, out_dir=out_dir, stride=2)
    data = json.loads(Path(manifest_path).read_text())

    expected_count = int(np.ceil(len(mock_scene) / 2))
    assert len(data["frames"]) == expected_count
    assert data["durationInFrames"] == expected_count


def test_export_odometry_normalization(mock_scene, tmp_path):
    """Frame 0 odometry must be normalized to x=0.0, y=0.0, z=0.0, yaw=0.0."""
    out_dir = tmp_path / "remotion_export"
    manifest_path = export_scene_to_remotion(mock_scene, out_dir=out_dir)
    data = json.loads(Path(manifest_path).read_text())

    odom0 = data["frames"][0]["odometry"]
    assert odom0["x"] == pytest.approx(0.0)
    assert odom0["y"] == pytest.approx(0.0)
    assert odom0["z"] == pytest.approx(0.0)
    assert odom0["yaw"] == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# 4. render_remotion_video Subprocess Tests
# ---------------------------------------------------------------------------

@patch("subprocess.run")
def test_render_subprocess_invocation_args(mock_run, tmp_path):
    """Verify npx remotion render is invoked with correct composition and flags."""
    manifest_file = tmp_path / "scene_data.json"
    manifest_file.write_text("{}")
    out_mp4 = tmp_path / "output.mp4"
    out_mp4.write_bytes(b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00")  # Simulate generated non-empty MP4

    mock_run.return_value = subprocess.CompletedProcess(args=[], returncode=0)

    render_remotion_video(manifest_file, out_mp4, browser_executable="/usr/bin/google-chrome")

    assert mock_run.called
    cmd = mock_run.call_args[0][0]
    cmd_str = " ".join(str(c) for c in cmd)
    assert "npx" in cmd[0]
    assert "remotion" in cmd
    assert "render" in cmd
    assert "SOSDaR24Scene" in cmd
    assert f"--props={manifest_file}" in cmd_str
    assert "--browser-executable=/usr/bin/google-chrome" in cmd_str


@patch("subprocess.run")
def test_render_subprocess_failure_error_handling(mock_run, tmp_path):
    """Non-zero subprocess returncode must raise RuntimeError with stderr."""
    manifest_file = tmp_path / "scene_data.json"
    manifest_file.write_text("{}")
    out_mp4 = tmp_path / "output.mp4"

    mock_run.return_value = subprocess.CompletedProcess(
        args=[], returncode=1, stderr="Remotion rendering failed: bundle error"
    )

    with pytest.raises(RuntimeError, match="Remotion rendering failed"):
        render_remotion_video(manifest_file, out_mp4)


@patch("subprocess.run")
def test_render_output_missing_error_handling(mock_run, tmp_path):
    """If subprocess succeeds but out_mp4 was not written, raise RuntimeError."""
    manifest_file = tmp_path / "scene_data.json"
    manifest_file.write_text("{}")
    out_mp4 = tmp_path / "output.mp4"
    # Notice: out_mp4 does not exist

    mock_run.return_value = subprocess.CompletedProcess(args=[], returncode=0)

    with pytest.raises(RuntimeError, match="output file was not generated"):
        render_remotion_video(manifest_file, out_mp4)


@patch("sosdar24.remotion.export_scene_to_remotion")
@patch("subprocess.run")
def test_render_with_scene_instance(mock_run, mock_export, mock_scene, tmp_path):
    """Passing a Scene instance to render_remotion_video automatically exports first."""
    manifest_file = tmp_path / "scene_data.json"
    manifest_file.write_text("{}")
    mock_export.return_value = manifest_file
    out_mp4 = tmp_path / "output.mp4"
    out_mp4.write_bytes(b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00")

    mock_run.return_value = subprocess.CompletedProcess(args=[], returncode=0)

    render_remotion_video(mock_scene, out_mp4, export_dir=tmp_path)
    assert mock_export.called
    assert mock_run.called


# ---------------------------------------------------------------------------
# 5. CLI Parser & Backward Compatibility Tests
# ---------------------------------------------------------------------------

def test_cli_remotion_flags_parsing():
    """Verify sosdar24 remotion parser flags and default values."""
    parser = cli.build_parser()

    # Default flags
    args = parser.parse_args(["remotion", "85"])
    assert args.cmd == "remotion"
    assert args.scene == "85"
    assert args.stride == 1
    assert args.fps == 20
    assert args.export_only is False

    # Custom flags
    args2 = parser.parse_args([
        "remotion", "85", "-o", "custom.mp4", "--stride", "5", "--fps", "30",
        "--export-only", "--out-dir", "custom_dir"
    ])
    assert args2.output == "custom.mp4"
    assert args2.stride == 5
    assert args2.fps == 30
    assert args2.export_only is True
    assert args2.out_dir == "custom_dir"


def test_cli_video_backend_backward_compatibility():
    """Verify sosdar24 video retains backward compatibility with --backend."""
    parser = cli.build_parser()

    # Default backend must remain opencv
    args = parser.parse_args(["video", "85"])
    assert args.backend == "opencv"

    # Explicit remotion backend
    args_remotion = parser.parse_args(["video", "85", "--backend", "remotion"])
    assert args_remotion.backend == "remotion"

    # Invalid backend raises SystemExit
    with pytest.raises(SystemExit):
        parser.parse_args(["video", "85", "--backend", "invalid_backend"])


@patch("sosdar24.cli._scene")
@patch("sosdar24.remotion.export_scene_to_remotion")
@patch("sosdar24.remotion.render_remotion_video")
def test_cli_remotion_and_video_dispatching(mock_render, mock_export, mock_scene_fn, tmp_path):
    """Verify CLI dispatching logic for remotion and video --backend remotion."""
    mock_sc = MagicMock()
    mock_sc.name = "085_urban_05_03_03"
    mock_scene_fn.return_value = mock_sc

    # Test --export-only skips rendering
    args_export = MagicMock(
        scene="85", root=str(tmp_path), output=None, stride=1, fps=20,
        start=0, end=None,
        export_only=True, out_dir=str(tmp_path)
    )
    mock_export.return_value = tmp_path / "scene_data.json"

    cli.cmd_remotion(args_export)
    assert mock_export.called
    assert not mock_render.called

    # Test full remotion render dispatch
    mock_export.reset_mock()
    mock_render.reset_mock()
    args_full = MagicMock(
        scene="85", root=str(tmp_path), output="out.mp4", stride=1, fps=20,
        start=0, end=None,
        export_only=False, out_dir=str(tmp_path)
    )
    cli.cmd_remotion(args_full)
    assert mock_export.called
    assert mock_render.called

    # Test video subcommand with --backend remotion
    mock_export.reset_mock()
    mock_render.reset_mock()
    args_video_remotion = MagicMock(
        scene="85", root=str(tmp_path), output="video_remotion.mp4",
        backend="remotion", fps=20, stride=1, start=0, end=None, width=1280, gif=False
    )
    cli.cmd_video(args_video_remotion)
    assert mock_export.called
    assert mock_render.called


def test_environment_class_normalization_and_serialization(tmp_path):
    """Verify road signs, buildings, overbridges, humans, cattle, and trees are classified & serialized."""
    d = tmp_path / "SOSDaR24_part_05" / "099_urban_05_04_04"
    for s in ("tele15", "pandar64", "camera"):
        (d / "streams" / s).mkdir(parents=True, exist_ok=True)

    dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("object_id", "<u4"), ("object_tag", "<u4")])
    pc = np.zeros(2, dt)
    write_pcd(d / "streams" / "pandar64" / "1000.pcd", pc)
    write_pcd(d / "streams" / "tele15" / "1000.pcd", pc)
    (d / "streams" / "camera" / "1000.png").write_bytes(b"\x89PNG\r\n\x1a\n")

    CAM = [0, 0, 1, 0, -1, 0, 0, 0, 0, -1, 0, 0, 0, 0, 0, 1]
    I4 = np.eye(4).ravel().tolist()

    env_objects = [
        ("101", "traffic_sign", "road_sign", [15.0, 3.0, 2.0]),
        ("102", "building", "building", [40.0, 15.0, 5.0]),
        ("103", "overbridge", "overbridge", [60.0, 0.0, 8.0]),
        ("104", "human", "pedestrian", [20.0, 1.0, 0.0]),
        ("105", "cattle", "cattle", [30.0, -2.0, 0.0]),
        ("106", "tree", "tree", [25.0, -8.0, 2.0]),
    ]

    objects_dict = {}
    ol_objects = {"0": {"name": "ego_train", "type": "train"}}
    for uid, raw_class, expected_canonical, pos in env_objects:
        cub = [pos[0], pos[1], pos[2], 0.0, 0.0, 0.0, 2.0, 2.0, 2.0]
        objects_dict[uid] = {
            "object_data": {
                "text": [{"name": "class", "val": raw_class}],
                "cuboid": [{"name": "cuboid_3d_pandar64", "coordinate_system": "pandar64", "val": cub}],
                "boolean": [{"name": "dynamic", "val": False}, {"name": "dangerous", "val": False}],
            }
        }
        ol_objects[uid] = {"name": f"{raw_class}_{uid}", "type": raw_class}

    ol = {
        "openlabel": {
            "metadata": {"schema_version": "1.0.0", "rec_file": "099_urban_05_04_04.log"},
            "coordinate_systems": {
                "odom": {"type": "scene_cs", "parent": "", "children": ["ego_train"]},
                "ego_train": {
                    "type": "local_cs", "parent": "odom", "children": ["tele15", "pandar64", "camera"],
                    "pose_wrt_parent": {"matrix4x4": I4},
                },
                "tele15": {"type": "sensor_cs", "parent": "ego_train", "pose_wrt_parent": {"matrix4x4": I4}},
                "pandar64": {"type": "sensor_cs", "parent": "ego_train", "pose_wrt_parent": {"matrix4x4": I4}},
                "camera": {"type": "sensor_cs", "parent": "ego_train", "pose_wrt_parent": {"matrix4x4": CAM}},
            },
            "objects": ol_objects,
            "streams": {
                "tele15": {"type": "lidar"},
                "pandar64": {"type": "lidar"},
                "camera": {
                    "type": "camera",
                    "stream_properties": {
                        "intrinsics_pinhole": {
                            "width_px": 1232, "height_px": 1028,
                            "camera_matrix_3x4": [700, 0, 616, 0, 0, 700, 514, 0, 0, 0, 1, 0],
                        }
                    },
                },
            },
            "frames": {
                "0": {
                    "frame_properties": {
                        "transforms": {
                            "ego_train_to_odom": {
                                "src": "ego_train", "dst": "odom",
                                "transform_src_to_dst": {"matrix4x4": I4},
                                "odometry_xyzypr": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                            }
                        },
                        "streams": {
                            s: {"stream_properties": {"uri": f"streams/{s}/1000.{'png' if s == 'camera' else 'pcd'}"}}
                            for s in ("tele15", "pandar64", "camera")
                        },
                    },
                    "objects": objects_dict,
                }
            },
        }
    }
    (d / "099_urban_05_04_04.json").write_text(json.dumps(ol))

    scene = sd.Scene(d)
    out_dir = tmp_path / "env_remotion_export"
    manifest_path = export_scene_to_remotion(scene, out_dir=out_dir)

    data = json.loads(Path(manifest_path).read_text())
    obstacles = data["frames"][0]["obstacles"]

    by_uid = {obs["uid"]: obs for obs in obstacles}
    for uid, raw_class, expected_canonical, _ in env_objects:
        assert uid in by_uid, f"Missing obstacle {uid} ({raw_class})"
        obs = by_uid[uid]
        assert obs["cls"] == expected_canonical, f"Class mismatch for {uid}: expected {expected_canonical}, got {obs['cls']}"
        assert obs["rawCls"] == raw_class
        assert obs["distanceM"] > 0

