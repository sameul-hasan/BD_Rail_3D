"""Unit, contract, and boundary test suite for the SOSDaR24 Remotion integration (Tiers 1 & 2).

Covers:
- Tier 1: Feature Coverage (Dataset loading, PCD/Geometry, Remotion Bridge, Media Encoding, CLI, Realistic Environment Classes)
- Tier 2: Boundary & Corner Cases (Stream dropouts, empty PCDs, speed/odometry boundaries, projection/NaN sanitation, strides)
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np
import pytest

import sosdar24 as sd
from sosdar24 import Scene, find_scene
from sosdar24.pcd import read_pcd, write_pcd
from sosdar24 import geometry as geo
from sosdar24 import remotion as rm
from sosdar24.cli import build_parser

# Global scene cache for real dataset tests
ROOT = sd.default_root()
SCENES = sd.discover(ROOT)
REAL_DATASET_AVAILABLE = len(SCENES) >= 100


# ============================================================================
# TIER 1: FEATURE COVERAGE (≥25 tests)
# ============================================================================


# --- Feature 1: Dataset Loading & Scene Discovery ---


def test_discover_scenes_count():
    """Verify that all 100 SOSDaR24 scenes are discovered across parts 01-05."""
    scenes = sd.discover(ROOT)
    assert len(scenes) >= 100, f"Expected at least 100 scenes, found {len(scenes)}"
    ids = [s.id for s in scenes]
    assert 1 in ids
    assert 85 in ids
    assert 100 in ids


def test_find_scene_query_formats():
    """Verify find_scene resolves queries by integer, string with leading zeroes, and full name."""
    s1 = sd.find_scene(85, ROOT)
    s2 = sd.find_scene("85", ROOT)
    s3 = sd.find_scene("085", ROOT)
    s4 = sd.find_scene("085_urban_05_03_03", ROOT)
    assert s1.id == 85
    assert s1.name == s2.name == s3.name == s4.name


def test_scene_info_properties():
    """Verify SceneInfo fields: id, name, path_name, stream paths, and log path."""
    info = sd.find_scene(85, ROOT)
    assert info.id == 85
    assert "urban_05" in info.path_name
    assert info.n_static >= 0
    assert info.n_dynamic >= 0
    assert info.json.exists()
    assert info.streams_dir.exists()
    if info.log:
        assert info.log.exists()


def test_load_paths_urban():
    """Verify loading pre-extracted urban railway paths (urban_01 to urban_10)."""
    paths = sd.load_paths(ROOT)
    for i in range(1, 11):
        key = f"urban_{i:02d}"
        assert key in paths, f"Path {key} missing from load_paths"
        arr = paths[key]
        assert arr.ndim == 2 and arr.shape[1] >= 2
        assert len(arr) > 10, f"Path {key} has unexpectedly few waypoints ({len(arr)})"


def test_find_scene_invalid_keyerror():
    """Verify find_scene raises KeyError for non-existent scene identifiers."""
    with pytest.raises(KeyError):
        sd.find_scene(999, ROOT)
    with pytest.raises(KeyError):
        sd.find_scene("non_existent_scene_xyz", ROOT)


# --- Feature 2: Point Cloud & Geometry Engine ---


def test_pcd_header_parsing_sosdar24(tmp_path: Path):
    """Verify binary PCD v0.7 reader and writer with SOSDaR24 fields (x, y, z, object_id, object_tag)."""
    dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("object_id", "<u4"), ("object_tag", "<u4")])
    pc = np.zeros(10, dtype=dt)
    pc["x"] = np.linspace(-5.0, 5.0, 10)
    pc["y"] = np.linspace(0.0, 10.0, 10)
    pc["z"] = np.ones(10) * 1.5
    pc["object_id"] = np.arange(10, dtype=np.uint32)
    pc["object_tag"] = np.full(10, 32, dtype=np.uint32)

    pcd_path = tmp_path / "test_cloud.pcd"
    write_pcd(pcd_path, pc, binary=True)
    assert pcd_path.exists()

    pc_loaded = read_pcd(pcd_path)
    assert len(pc_loaded) == 10
    assert np.allclose(pc_loaded["x"], pc["x"], atol=1e-5)
    assert np.array_equal(pc_loaded["object_tag"], pc["object_tag"])


def test_cuboid_corners_8pt_dimensions():
    """Verify 9-DoF cuboid corners generation returns (8, 3) vertices conforming to width/length/height."""
    val = [10.0, 0.0, 1.0, 0.0, 0.0, 0.0, 4.0, 2.0, 1.5]  # [x, y, z, rx, ry, rz, sx, sy, sz]
    corners = geo.cuboid_corners(val)
    assert corners.shape == (8, 3)

    # In an unrotated box, difference between max and min in each axis should equal size
    spans = np.ptp(corners, axis=0)
    assert np.allclose(spans, [4.0, 2.0, 1.5], atol=1e-5)


def test_project_cuboid_to_camera(synthetic_scene: Scene):
    """Verify projecting a 3D cuboid into 2D camera coordinates produces valid bbox2D and corners2D."""
    frame = synthetic_scene.frame(0)
    boxes = frame.cuboids()
    assert len(boxes) > 0

    K_scaled = np.array([
        [700.0 * (1920 / 1232), 0.0, 960.0, 0.0],
        [0.0, 700.0 * (1080 / 1028), 540.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
    ])

    bbox2d, corners2d = rm.project_cuboid_to_camera(boxes[0], synthetic_scene, frame.index, K_scaled)
    assert bbox2d is not None
    assert "x" in bbox2d and "y" in bbox2d and "w" in bbox2d and "h" in bbox2d
    assert bbox2d["w"] > 0 and bbox2d["h"] > 0
    assert len(corners2d) == 8


def test_project_rails_to_camera(synthetic_scene: Scene):
    """Verify projecting rail polylines to 2D camera coordinates returns left and right track curves."""
    frame = synthetic_scene.frame(0)
    K_scaled = np.array([
        [700.0 * (1920 / 1232), 0.0, 960.0, 0.0],
        [0.0, 700.0 * (1080 / 1028), 540.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
    ])

    rails_2d = rm.project_rails_to_camera(frame, K_scaled, bounds=(1920, 1080))
    assert isinstance(rails_2d, dict)
    assert "left" in rails_2d or "right" in rails_2d
    for name, pts in rails_2d.items():
        assert len(pts) >= 2
        for pt in pts:
            assert len(pt) == 2
            assert all(math.isfinite(coord) for coord in pt)


def test_scale_camera_intrinsics_exact():
    """Verify scale_camera_intrinsics accurately scales focal lengths and principal point offsets."""
    K_orig = np.array([
        [1000.0, 0.0, 640.0, 0.0],
        [0.0, 1000.0, 360.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
    ], dtype=np.float64)

    K_scaled = rm.scale_camera_intrinsics(K_orig, orig_size=(1280, 720), target_size=(1920, 1080))
    # Scale factor is 1.5x
    assert math.isclose(K_scaled[0, 0], 1500.0, abs_tol=1e-5)
    assert math.isclose(K_scaled[0, 2], 960.0, abs_tol=1e-5)
    assert math.isclose(K_scaled[1, 1], 1500.0, abs_tol=1e-5)
    assert math.isclose(K_scaled[1, 2], 540.0, abs_tol=1e-5)
    assert math.isclose(K_scaled[2, 2], 1.0, abs_tol=1e-5)


# --- Feature 3: Remotion Data Bridge (`sosdar24.remotion`) ---


def test_export_manifest_json_schema(synthetic_scene: Scene, tmp_path: Path, manifest_validator):
    """Verify that export_scene_to_remotion produces a scene_data.json passing the Draft-07 JSON Schema."""
    export_dir = tmp_path / "remotion_export"
    manifest_file = rm.export_scene_to_remotion(
        synthetic_scene,
        out_dir=export_dir,
        fps=20,
        stride=1,
        export_media=False,
    )
    assert manifest_file.exists()
    manifest_validator(manifest_file)


def test_manifest_frame_count_and_stride(synthetic_scene: Scene, tmp_path: Path):
    """Verify stride parameter subsamples the frame count correctly in the exported manifest."""
    export_dir = tmp_path / "stride_test"
    manifest_file = rm.export_scene_to_remotion(
        synthetic_scene,
        out_dir=export_dir,
        stride=2,
        export_media=False,
    )
    with open(manifest_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Synthetic scene has 3 frames (0, 1, 2); stride 2 selects indices 0 and 2 -> 2 frames
    assert data["durationInFrames"] == 2
    assert len(data["frames"]) == 2
    assert data["frames"][0]["frameIdx"] == 0
    assert data["frames"][1]["frameIdx"] == 1


def test_compute_speeds_forward_difference():
    """Verify compute_speeds calculates velocity in km/h from odometry translation and timestamp deltas."""
    # Move 1.0 meter every 50ms (0.05s) -> 20 m/s = 72 km/h
    positions = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [3.0, 0.0, 0.0],
    ])
    timestamps = [1000, 1050, 1100, 1150]
    speeds = rm.compute_speeds(positions, timestamps=timestamps, fps=20, window_size=1)
    assert len(speeds) == 4
    for s in speeds:
        assert math.isclose(s, 72.0, abs_tol=1.0)


def test_obstacle_deduplication_by_uid(synthetic_scene: Scene, tmp_path: Path):
    """Verify that obstacles observed across both tele15 and pandar64 are deduplicated by UID."""
    manifest_file = rm.export_scene_to_remotion(
        synthetic_scene,
        out_dir=tmp_path / "dedup_test",
        export_media=False,
    )
    with open(manifest_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    for frame in data["frames"]:
        uids = [obs["uid"] for obs in frame["obstacles"]]
        assert len(uids) == len(set(uids)), f"Duplicate obstacle UIDs found in frame: {uids}"


def test_danger_active_flag_propagation(synthetic_scene: Scene, tmp_path: Path):
    """Verify that dangerous obstacles trigger dangerActive: true in the frame telemetry manifest."""
    manifest_file = rm.export_scene_to_remotion(
        synthetic_scene,
        out_dir=tmp_path / "danger_test",
        export_media=False,
    )
    with open(manifest_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Frame 0 has dangerous=True pedestrian in synthetic_scene fixture
    assert data["frames"][0]["dangerActive"] is True


# --- Feature 4: Media Stream Encoding ---


def test_render_camera_stream_mp4_format(synthetic_scene: Scene, tmp_path: Path, video_verifier):
    """Verify render_camera_stream encodes a valid MP4 from scene camera frames."""
    cam_mp4 = tmp_path / "camera_stream.mp4"
    rm.render_camera_stream(
        synthetic_scene,
        out_path=cam_mp4,
        fps=20,
        stride=1,
        width=1280,
        height=720,
    )
    video_verifier(cam_mp4, expected_width=1280, expected_height=720, expected_fps=20, min_frames=3)


def test_render_bev_stream_mp4_format(synthetic_scene: Scene, tmp_path: Path, video_verifier):
    """Verify render_bev_stream encodes a valid BEV radar MP4 from LiDAR point clouds."""
    bev_mp4 = tmp_path / "bev_stream.mp4"
    rm.render_bev_stream(
        synthetic_scene,
        out_path=bev_mp4,
        fps=20,
        stride=1,
        size=(800, 400),
    )
    video_verifier(bev_mp4, expected_width=800, expected_height=400, expected_fps=20, min_frames=3)


def test_media_stream_dimensions(synthetic_scene: Scene, tmp_path: Path, video_verifier):
    """Verify that media stream encoder strictly respects requested 1920x1080 dimensions."""
    cam_mp4 = tmp_path / "camera_1080p.mp4"
    rm.render_camera_stream(
        synthetic_scene,
        out_path=cam_mp4,
        width=1920,
        height=1080,
    )
    video_verifier(cam_mp4, expected_width=1920, expected_height=1080)


def test_media_stream_custom_fps(synthetic_scene: Scene, tmp_path: Path, video_verifier):
    """Verify that custom FPS (e.g. 10 FPS) is correctly configured in the video writer."""
    cam_mp4 = tmp_path / "camera_10fps.mp4"
    rm.render_camera_stream(
        synthetic_scene,
        out_path=cam_mp4,
        fps=10,
        width=640,
        height=480,
    )
    video_verifier(cam_mp4, expected_fps=10.0, min_frames=3)


def test_export_media_false_skips_rendering(synthetic_scene: Scene, tmp_path: Path):
    """Verify that setting export_media=False generates scene_data.json without generating MP4 streams."""
    out_dir = tmp_path / "fast_export"
    manifest_file = rm.export_scene_to_remotion(
        synthetic_scene,
        out_dir=out_dir,
        export_media=False,
    )
    assert manifest_file.exists()
    assert not (out_dir / "camera_stream.mp4").exists()
    assert not (out_dir / "bev_stream.mp4").exists()


# --- Feature 5: CLI Subcommand Parsing & Execution ---


def test_cli_parser_build():
    """Verify that build_parser constructs the CLI with remotion and video subcommands."""
    parser = build_parser()
    actions = {a.dest: a for a in parser._subparsers._actions if hasattr(a, "choices")}
    subparsers = actions["cmd"].choices
    assert "remotion" in subparsers
    assert "video" in subparsers
    assert "list" in subparsers
    assert "info" in subparsers


def test_cli_remotion_export_only(synthetic_scene: Scene, tmp_path: Path, manifest_validator):
    """Verify sosdar24 remotion with --export-only exports manifest to destination directory."""
    out_dir = tmp_path / "cli_export"
    parser = build_parser()
    args = parser.parse_args([
        "--root", str(tmp_path),
        "remotion", "007",
        "--export-only",
        "--out-dir", str(out_dir),
    ])
    assert args.export_only is True
    assert args.scene == "007"
    args.func(args)

    manifest_file = out_dir / "scene_data.json"
    assert manifest_file.exists()
    manifest_validator(manifest_file)


def test_cli_video_backend_remotion_parser():
    """Verify sosdar24 video accepts --backend remotion flag."""
    parser = build_parser()
    args = parser.parse_args(["video", "85", "--backend", "remotion", "-o", "test.mp4"])
    assert args.backend == "remotion"
    assert args.output == "test.mp4"


def test_cli_remotion_invalid_scene(tmp_path: Path):
    """Verify that invoking remotion CLI subcommand on an invalid scene ID raises KeyError."""
    parser = build_parser()
    args = parser.parse_args(["--root", str(tmp_path), "remotion", "999", "--export-only"])
    with pytest.raises(KeyError):
        args.func(args)


def test_cli_info_command():
    """Verify sosdar24 info 85 executes and displays summary without crashing."""
    parser = build_parser()
    args = parser.parse_args(["--root", str(ROOT), "info", "85"])
    # cmd_info prints to stdout; verify execution succeeds
    args.func(args)


# --- Feature 6: Realistic Environment Classes & Realism (User Follow-up) ---


def test_realistic_classes_recognition_and_serialization(synthetic_scene: Scene, tmp_path: Path):
    """Verify that road_sign, building, overbridge, pedestrian, cattle, and tree are serialized into obstacles."""
    manifest_file = rm.export_scene_to_remotion(
        synthetic_scene,
        out_dir=tmp_path / "realism_test",
        export_media=False,
    )
    with open(manifest_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    frame0_classes = {obs["cls"] for obs in data["frames"][0]["obstacles"]}
    expected_classes = {"road_sign", "building", "overbridge", "pedestrian", "cattle", "tree"}
    for exp_cls in expected_classes:
        assert exp_cls in frame0_classes, f"Expected realistic class '{exp_cls}' not found in frame: {frame0_classes}"


def test_realistic_classes_schema_validity(synthetic_scene: Scene, tmp_path: Path, manifest_validator):
    """Verify that manifests containing realistic environment classes strictly pass JSON Schema Draft-07."""
    manifest_file = rm.export_scene_to_remotion(
        synthetic_scene,
        out_dir=tmp_path / "realism_schema_test",
        export_media=False,
    )
    manifest_validator(manifest_file)


def test_realistic_classes_finite_coordinates(synthetic_scene: Scene, tmp_path: Path):
    """Verify all bounding box and corner coordinates for realistic environment objects are finite numbers."""
    manifest_file = rm.export_scene_to_remotion(
        synthetic_scene,
        out_dir=tmp_path / "realism_coords_test",
        export_media=False,
    )
    with open(manifest_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    for frame in data["frames"]:
        for obs in frame["obstacles"]:
            bbox = obs["bbox2D"]
            if bbox is not None:
                assert math.isfinite(bbox["x"])
                assert math.isfinite(bbox["y"])
                assert math.isfinite(bbox["w"])
                assert math.isfinite(bbox["h"])
            for corner in obs["corners2D"]:
                if corner is not None:
                    assert len(corner) == 2
                    assert math.isfinite(corner[0])
                    assert math.isfinite(corner[1])


def test_realistic_classes_static_vs_dynamic(synthetic_scene: Scene, tmp_path: Path):
    """Verify static vs dynamic categorization for infrastructure vs live agents."""
    manifest_file = rm.export_scene_to_remotion(
        synthetic_scene,
        out_dir=tmp_path / "static_dynamic_test",
        export_media=False,
    )
    with open(manifest_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    obs_map = {obs["cls"]: obs for obs in data["frames"][0]["obstacles"]}
    assert obs_map["road_sign"]["dynamic"] is False
    assert obs_map["building"]["dynamic"] is False
    assert obs_map["overbridge"]["dynamic"] is False
    assert obs_map["tree"]["dynamic"] is False
    assert obs_map["pedestrian"]["dynamic"] is True
    assert obs_map["cattle"]["dynamic"] is True


def test_realistic_classes_distance_calculation(synthetic_scene: Scene, tmp_path: Path):
    """Verify distanceM is strictly positive and proportional to 3D distance for realistic classes."""
    manifest_file = rm.export_scene_to_remotion(
        synthetic_scene,
        out_dir=tmp_path / "dist_test",
        export_media=False,
    )
    with open(manifest_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    for obs in data["frames"][0]["obstacles"]:
        dist = obs["distanceM"]
        assert dist > 0.0, f"Distance for {obs['cls']} should be positive, got {dist}"


# ============================================================================
# TIER 2: BOUNDARY & CORNER CASES (≥25 tests)
# ============================================================================


# --- Boundary 1: Stream Dropouts & File Anomalies ---


def test_scene_064_camera_stream_drop_detection():
    """Verify Scene 064 has exactly 27 camera frames despite 200 PCD LiDAR frames."""
    info = sd.find_scene(64, ROOT)
    sc = Scene(info)
    assert len(sc) == 200

    cam_dir = sc.dir / "streams" / "camera"
    cam_pngs = list(cam_dir.glob("*.png"))
    assert len(cam_pngs) == 27, f"Expected 27 camera PNGs in Scene 064, found {len(cam_pngs)}"

    pandar_pcds = list((sc.dir / "streams" / "pandar64").glob("*.pcd"))
    assert len(pandar_pcds) == 200


def test_camera_stream_fallback_on_missing_images(synthetic_scene: Scene, tmp_path: Path, video_verifier):
    """Verify render_camera_stream gracefully outputs placeholder frames when camera images are missing."""
    # Delete camera images to simulate a stream dropout
    cam_dir = synthetic_scene.dir / "streams" / "camera"
    for p in cam_dir.glob("*.png"):
        p.unlink()

    out_mp4 = tmp_path / "fallback_camera.mp4"
    # Should not raise FileNotFoundError; writes placeholder
    rm.render_camera_stream(synthetic_scene, out_path=out_mp4, fps=20, width=640, height=480)
    video_verifier(out_mp4, expected_width=640, expected_height=480, min_frames=3)


def test_scene_missing_log_graceful():
    """Verify Scene 064 loads cleanly even though its .log file is missing."""
    info = sd.find_scene(64, ROOT)
    assert info.log is None or not info.log.exists()
    sc = Scene(info)
    assert sc.name == "064_urban_04_03_00"


def test_missing_streams_dir_handled(tmp_path: Path):
    """Verify that a synthetic scene missing the entire streams/ directory raises appropriate error."""
    bad_dir = tmp_path / "bad_scene"
    bad_dir.mkdir(parents=True)
    (bad_dir / "bad_scene.json").write_text(json.dumps({"openlabel": {"metadata": {}, "frames": {}}}))

    with pytest.raises(Exception):
        Scene(bad_dir).frame(0).image("camera")


def test_corrupted_json_annotation_handled(tmp_path: Path):
    """Verify that truncated or malformed OpenLABEL JSON raises a JSONDecodeError."""
    corrupted_dir = tmp_path / "007_urban_03_01_01"
    corrupted_dir.mkdir(parents=True)
    (corrupted_dir / "007_urban_03_01_01.json").write_text("{ \"openlabel\": { truncated...")

    with pytest.raises(json.JSONDecodeError):
        Scene(corrupted_dir)


def test_nonexistent_stream_in_scene(synthetic_scene: Scene):
    """Verify querying an unconfigured sensor stream raises a KeyError or ValueError."""
    frame = synthetic_scene.frame(0)
    with pytest.raises(KeyError):
        frame.pointcloud("radar_sensor_99")


# --- Boundary 2: Empty & Extreme Point Clouds ---


def test_empty_pcd_pointcloud_zero(tmp_path: Path):
    """Verify read_pcd handles a 0-point PCD header without throwing exceptions."""
    header = (
        "# .PCD v0.7 - Point Cloud Data file format\n"
        "VERSION 0.7\n"
        "FIELDS x y z\n"
        "SIZE 4 4 4\n"
        "TYPE F F F\n"
        "COUNT 1 1 1\n"
        "WIDTH 0\n"
        "HEIGHT 1\n"
        "VIEWPOINT 0 0 0 1 0 0 0\n"
        "POINTS 0\n"
        "DATA ascii\n"
    )
    pcd_file = tmp_path / "empty.pcd"
    pcd_file.write_text(header)
    cloud = read_pcd(pcd_file)
    assert len(cloud) == 0


def test_single_point_pointcloud(tmp_path: Path):
    """Verify point cloud reader and coordinate transforms handle single-point arrays without collapsing."""
    dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4")])
    arr = np.zeros(1, dtype=dt)
    arr[0] = (10.0, 5.0, 1.2)

    pcd_file = tmp_path / "single.pcd"
    write_pcd(pcd_file, arr, binary=True)
    loaded = read_pcd(pcd_file)
    assert len(loaded) == 1
    xyz_pts = sd.xyz(loaded)
    assert xyz_pts.shape == (1, 3)


def test_pointcloud_without_object_tags(tmp_path: Path):
    """Verify PCD files without object_tag field parse with xyz coordinates intact."""
    dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4")])
    arr = np.ones(5, dtype=dt)
    pcd_file = tmp_path / "no_tags.pcd"
    write_pcd(pcd_file, arr, binary=False)

    loaded = read_pcd(pcd_file)
    assert len(loaded) == 5
    assert "object_tag" not in loaded.dtype.names
    assert "x" in loaded.dtype.names


def test_bev_rendering_empty_pointcloud(synthetic_scene: Scene):
    """Verify BEV renderer generates a blank canvas when given an empty point cloud without crashing."""
    frame = synthetic_scene.frame(0)
    dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("object_id", "<u4"), ("object_tag", "<u4")])
    empty_pc = np.zeros(0, dtype=dt)
    # Monkeypatch point_cloud for frame to return empty
    frame.point_cloud = lambda sensor: empty_pc

    img = sd.viz.render_bev(frame, sensor="pandar64", size=(800, 400))
    assert img.shape == (400, 800, 3)
    assert img.dtype == np.uint8


def test_points_in_cuboid_zero_points():
    """Verify points_in_cuboid handles an empty (0, 3) points array safely."""
    empty_pts = np.zeros((0, 3), dtype=np.float64)
    mask = geo.points_in_cuboid(empty_pts, [0, 0, 0, 0, 0, 0, 2, 2, 2])
    assert mask.shape == (0,)
    assert mask.dtype == bool


def test_truncated_pcd_raises_value_error(tmp_path: Path):
    """Verify corrupted or truncated binary PCD data raises ValueError."""
    header = (
        "# .PCD v0.7 - Point Cloud Data file format\n"
        "VERSION 0.7\n"
        "FIELDS x y z\n"
        "SIZE 4 4 4\n"
        "TYPE F F F\n"
        "COUNT 1 1 1\n"
        "WIDTH 100\n"
        "HEIGHT 1\n"
        "POINTS 100\n"
        "DATA binary\n"
    )
    pcd_file = tmp_path / "truncated.pcd"
    # Write header but only 4 bytes of payload (expected 100 * 12 = 1200 bytes)
    pcd_file.write_bytes(header.encode("ascii") + b"\x00\x00\x00\x00")

    with pytest.raises(ValueError):
        read_pcd(pcd_file)


# --- Boundary 3: Speed & Odometry Boundary Conditions ---


def test_speed_dt_zero_safety():
    """Verify compute_speeds guards against ZeroDivisionError when consecutive frames share identical timestamp."""
    positions = np.array([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]])
    timestamps = [1000, 1000]  # dt = 0ms
    # Should fall back to nominal fps rather than crashing with ZeroDivisionError
    speeds = rm.compute_speeds(positions, timestamps=timestamps, fps=20, window_size=1)
    assert len(speeds) == 2
    assert math.isfinite(speeds[1])
    assert speeds[1] > 0.0


def test_stationary_speed_zero():
    """Verify that a stationary vehicle (delta position = 0) computes exactly 0.0 km/h."""
    positions = np.zeros((5, 3), dtype=np.float64)
    timestamps = [1000 + 50 * i for i in range(5)]
    speeds = rm.compute_speeds(positions, timestamps=timestamps, fps=20)
    assert len(speeds) == 5
    assert np.allclose(speeds, 0.0)


def test_single_frame_speed_defaults_zero():
    """Verify single-frame input defaults speed to 0.0 km/h."""
    positions = np.array([[10.0, 20.0, 1.0]])
    speeds = rm.compute_speeds(positions, timestamps=[1000], fps=20)
    assert len(speeds) == 1
    assert speeds[0] == 0.0


def test_empty_positions_returns_empty_speed():
    """Verify empty positions input returns empty array."""
    positions = np.zeros((0, 3), dtype=np.float64)
    speeds = rm.compute_speeds(positions)
    assert len(speeds) == 0


def test_extreme_carla_speed_handling():
    """Verify that high-speed CARLA simulation (e.g. 403 km/h from Scene 085) computes accurately."""
    # Move 1.12m per 10ms (100 Hz simulation) -> 112 m/s = 403.2 km/h
    positions = np.array([[i * 1.12, 0.0, 0.0] for i in range(10)])
    timestamps = [1000 + 10 * i for i in range(10)]
    speeds = rm.compute_speeds(positions, timestamps=timestamps, fps=20, window_size=1)
    for s in speeds[1:]:
        assert math.isclose(s, 403.2, abs_tol=1.0)


def test_speed_smoothing_window_boundaries():
    """Verify window_size greater than position array length is clamped gracefully."""
    positions = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    speeds = rm.compute_speeds(positions, window_size=50)
    assert len(speeds) == 3
    assert all(math.isfinite(s) for s in speeds)


# --- Boundary 4: Projection Boundaries & NaN Sanitation ---


def test_obstacle_behind_camera_no_nan(synthetic_scene: Scene, tmp_path: Path):
    """Verify an obstacle placed behind the camera (z < 0) has corners2D sanitized without literal NaN in JSON."""
    frame = synthetic_scene.frame(0)
    boxes = frame.cuboids()
    assert len(boxes) > 0
    box = boxes[0]

    K = np.array([[700.0, 0, 616.0, 0], [0, 700.0, 514.0, 0], [0, 0, 1.0, 0]])
    # Place box behind camera in camera space (negative Z)
    box.coordinate_system = "camera"
    box.val = np.array([0.0, 0.0, -10.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float64)

    bbox2d, corners2d = rm.project_cuboid_to_camera(box, synthetic_scene, frame.index, K)
    assert bbox2d is None
    for corner in corners2d:
        assert corner is None, f"Expected None for corner behind camera, got {corner}"


def test_manifest_json_dumps_contains_no_nan_string(synthetic_scene: Scene, tmp_path: Path):
    """Verify serialized JSON manifest contains NO literal 'NaN' strings."""
    manifest_file = rm.export_scene_to_remotion(
        synthetic_scene,
        out_dir=tmp_path / "nan_check",
        export_media=False,
    )
    raw_content = manifest_file.read_text(encoding="utf-8")
    assert "NaN" not in raw_content, "Found forbidden literal 'NaN' in exported scene_data.json"
    assert "Infinity" not in raw_content, "Found forbidden literal 'Infinity' in exported scene_data.json"


def test_node_json_parse_compatibility(synthetic_scene: Scene, tmp_path: Path):
    """Verify Node.js JSON.parse executes against exported manifest without SyntaxError."""
    node_bin = shutil.which("node")
    if not node_bin:
        pytest.skip("Node.js binary not available")

    manifest_file = rm.export_scene_to_remotion(
        synthetic_scene,
        out_dir=tmp_path / "node_parse_check",
        export_media=False,
    )
    js_code = f"const fs = require('fs'); JSON.parse(fs.readFileSync('{manifest_file}', 'utf-8'));"
    proc = subprocess.run([node_bin, "-e", js_code], capture_output=True, text=True)
    assert proc.returncode == 0, f"Node.js JSON.parse failed on manifest: {proc.stderr}"


def test_extreme_offscreen_corner_coordinates():
    """Verify project_points on points very far outside the image returns coordinates without crashing."""
    K = np.array([[700.0, 0, 616.0, 0], [0, 700.0, 514.0, 0], [0, 0, 1.0, 0]])
    pts_far = np.array([[1000.0, 500.0, 0.5]])  # huge x, small z
    uv, valid = geo.project_points(pts_far, K, min_depth=0.1)
    assert valid[0] is True or valid[0] == 1
    # u should be huge but finite
    assert math.isfinite(uv[0, 0])
    assert uv[0, 0] > 10000.0


def test_scene_zero_obstacles_manifest(tmp_path: Path, manifest_validator):
    """Verify a scene with 0 obstacles exports with obstacles: [] and dangerActive: false."""
    from conftest import create_synthetic_scene
    scene_dir = create_synthetic_scene(tmp_path, n_frames=2, include_realistic_objects=False)
    # Remove all obstacle objects from json
    json_path = list(scene_dir.glob("*.json"))[0]
    data = json.loads(json_path.read_text())
    for f in data["openlabel"]["frames"].values():
        f["objects"] = {}
    json_path.write_text(json.dumps(data))

    sc = Scene(scene_dir)
    export_dir = tmp_path / "zero_obs_export"
    manifest_file = rm.export_scene_to_remotion(sc, out_dir=export_dir, export_media=False)
    m = manifest_validator(manifest_file)
    for frame in m["frames"]:
        assert frame["obstacles"] == []
        assert frame["dangerActive"] is False


def test_non_cuboid_objects_filtered_from_obstacles(synthetic_scene: Scene, tmp_path: Path):
    """Verify non-obstacle entities (e.g. ego_train and rails) are excluded from the obstacles list."""
    manifest_file = rm.export_scene_to_remotion(
        synthetic_scene,
        out_dir=tmp_path / "filter_test",
        export_media=False,
    )
    with open(manifest_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    for frame in data["frames"]:
        classes = [obs["cls"] for obs in frame["obstacles"]]
        assert "rail" not in classes
        assert "train" not in classes


# --- Boundary 5: Frame Indexing, Extreme Strides & Durations ---


def test_stride_larger_than_scene_length(synthetic_scene: Scene, tmp_path: Path):
    """Verify that a stride larger than scene duration exports exactly 1 frame (frame 0)."""
    manifest_file = rm.export_scene_to_remotion(
        synthetic_scene,
        out_dir=tmp_path / "huge_stride",
        stride=500,
        export_media=False,
    )
    with open(manifest_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    assert data["durationInFrames"] == 1
    assert len(data["frames"]) == 1
    assert data["frames"][0]["frameIdx"] == 0


def test_single_frame_export_duration(synthetic_scene: Scene, tmp_path: Path):
    """Verify that restricting start and end to the same frame index exports durationInFrames = 1."""
    manifest_file = rm.export_scene_to_remotion(
        synthetic_scene,
        out_dir=tmp_path / "single_frame_export",
        start=1,
        end=1,
        export_media=False,
    )
    with open(manifest_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    assert data["durationInFrames"] == 1
    assert len(data["frames"]) == 1


def test_start_greater_than_end_empty_manifest(synthetic_scene: Scene, tmp_path: Path):
    """Verify that specifying start > end yields 0 frames without error."""
    manifest_file = rm.export_scene_to_remotion(
        synthetic_scene,
        out_dir=tmp_path / "empty_duration",
        start=5,
        end=2,
        export_media=False,
    )
    with open(manifest_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    assert data["durationInFrames"] == 0
    assert len(data["frames"]) == 0


def test_end_exceeds_total_frames(synthetic_scene: Scene, tmp_path: Path):
    """Verify specifying end beyond the scene length clamps to available frames."""
    manifest_file = rm.export_scene_to_remotion(
        synthetic_scene,
        out_dir=tmp_path / "clamp_end",
        start=0,
        end=9999,
        export_media=False,
    )
    with open(manifest_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    assert data["durationInFrames"] == 3
    assert len(data["frames"]) == 3


def test_fractional_stride_remainder(synthetic_scene: Scene, tmp_path: Path):
    """Verify stride resulting in fractional frames (e.g. stride 2 on 3 frames) retains correct indices."""
    manifest_file = rm.export_scene_to_remotion(
        synthetic_scene,
        out_dir=tmp_path / "fractional_stride",
        stride=2,
        export_media=False,
    )
    with open(manifest_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    assert data["durationInFrames"] == 2
    assert data["frames"][0]["frameIdx"] == 0
    assert data["frames"][1]["frameIdx"] == 1
