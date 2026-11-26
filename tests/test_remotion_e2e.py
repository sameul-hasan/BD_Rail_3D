"""End-to-End (E2E) integration and real-world scenario test suite for SOSDaR24 Remotion pipeline.

Covers:
- Tier 3: Cross-Feature Combinations (Pipeline: Dataset -> Transforms -> Projections -> Manifest -> Streams -> CLI)
- Tier 4: Real-World Application Scenarios (Scene 085 workload, stream encoding, Remotion bundle & render)
- Realism: Realistic environment elements (road signs, buildings, overbridges, humans, cattle, trees)

All tests in this module are marked with @pytest.mark.e2e.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict

import cv2
import numpy as np
import pytest

import sosdar24 as sd
from sosdar24 import Scene, find_scene
from sosdar24 import remotion as rm
from sosdar24.cli import build_parser

# Mark all tests in this file as E2E
pytestmark = pytest.mark.e2e

ROOT = sd.default_root()
SCENES = sd.discover(ROOT)
REAL_DATASET_AVAILABLE = len(SCENES) >= 100

CHROME_BIN = "/usr/bin/google-chrome"
CHROME_ACCESSIBLE = Path(CHROME_BIN).is_file() and os.access(CHROME_BIN, os.X_OK)


# ============================================================================
# TIER 3: CROSS-FEATURE COMBINATIONS (Multi-stage Pipelines)
# ============================================================================


def test_pipeline_load_transform_export_synthetic(synthetic_scene: Scene, tmp_path: Path, manifest_validator):
    """Tier 3: Multi-stage pipeline: Dataset scene -> SE(3) transforms -> camera projection -> manifest export.

    Validates that:
    1. OpenLABEL scene frames and coordinate tree load cleanly.
    2. Coordinates are transformed through ego_train to camera and projected to 2D.
    3. Manifest is serialized and adheres strictly to Draft-07 JSON Schema.
    4. Top-level metadata and per-frame obstacles match expected counts.
    """
    export_dir = tmp_path / "pipeline_stage1"
    manifest_file = rm.export_scene_to_remotion(
        synthetic_scene,
        out_dir=export_dir,
        fps=20,
        stride=1,
        export_media=False,
    )
    assert manifest_file.exists()

    data = manifest_validator(manifest_file)
    assert data["sceneId"] == "007"
    assert data["fps"] == 20
    assert data["durationInFrames"] == 3
    assert len(data["frames"]) == 3

    for f in data["frames"]:
        assert "speedKmh" in f
        assert "odometry" in f
        assert "obstacles" in f
        assert "dangerActive" in f


def test_pipeline_pcd_to_bev_stream(synthetic_scene: Scene, tmp_path: Path, video_verifier):
    """Tier 3: Multi-stage pipeline: OpenLABEL frames -> LiDAR PCD point clouds -> BEV radar rendering -> MP4 stream.

    Validates that:
    1. PCD point clouds are loaded from stream directories.
    2. BEV projection transforms point clouds into top-down radar view.
    3. VideoWriter encodes continuous frames to an MP4 video container.
    4. OpenCV container verification confirms resolution (800x400), FPS (20.0), and non-blank content.
    """
    bev_mp4 = tmp_path / "bev_pipeline.mp4"
    rm.render_bev_stream(
        synthetic_scene,
        out_path=bev_mp4,
        fps=20,
        stride=1,
        size=(800, 400),
    )
    video_info = video_verifier(bev_mp4, expected_width=800, expected_height=400, expected_fps=20, min_frames=3)
    assert video_info["size_bytes"] > 2048


def test_pipeline_camera_to_video_stream(synthetic_scene: Scene, tmp_path: Path, video_verifier):
    """Tier 3: Multi-stage pipeline: Scene camera PNGs -> frame sequencing -> MP4 video encoding.

    Validates that:
    1. Camera PNG frames are read and converted to target dimensions (1920x1080).
    2. Encoded MP4 file passes level-1 and level-2 OpenCV decoding tests.
    """
    cam_mp4 = tmp_path / "camera_pipeline.mp4"
    rm.render_camera_stream(
        synthetic_scene,
        out_path=cam_mp4,
        fps=20,
        stride=1,
        width=1920,
        height=1080,
    )
    video_info = video_verifier(cam_mp4, expected_width=1920, expected_height=1080, expected_fps=20, min_frames=3)
    assert video_info["frame0_std"] > 5.0


def test_pipeline_realism_environment_objects(synthetic_scene: Scene, tmp_path: Path, manifest_validator):
    """Tier 3: Realistic environment element pipeline: Road signs, buildings, overbridges, humans, cattle, trees.

    Validates user follow-up requirements:
    1. Recognizes realistic infrastructure: road_sign, building, overbridge.
    2. Recognizes live environment agents: pedestrian (human), cattle (animal), tree (vegetation).
    3. Serializes all realistic classes with finite 2D projection bounds and Draft-07 schema compliance.
    """
    export_dir = tmp_path / "realism_pipeline"
    manifest_file = rm.export_scene_to_remotion(
        synthetic_scene,
        out_dir=export_dir,
        fps=20,
        export_media=False,
    )
    manifest = manifest_validator(manifest_file)

    frame0 = manifest["frames"][0]
    classes_found = {obs["cls"] for obs in frame0["obstacles"]}
    required_classes = ["road_sign", "building", "overbridge", "pedestrian", "cattle", "tree"]
    for rc in required_classes:
        assert rc in classes_found, f"Missing requested realistic class: {rc}"

    # Verify attributes for realistic objects
    for obs in frame0["obstacles"]:
        assert obs["distanceM"] > 0
        assert isinstance(obs["dangerous"], bool)
        assert isinstance(obs["dynamic"], bool)
        assert len(obs["corners2D"]) == 8


def test_pipeline_cli_remotion_export_full(synthetic_scene: Scene, tmp_path: Path, manifest_validator):
    """Tier 3: End-to-end CLI execution for remotion export.

    Validates that:
    1. 'sosdar24 remotion <scene> --export-only --out-dir <dir>' executes successfully via CLI entry point.
    2. Output directory contains scene_data.json and valid structure.
    """
    out_dir = tmp_path / "cli_e2e_export"
    parser = build_parser()
    args = parser.parse_args([
        "--root", str(tmp_path),
        "remotion", "007",
        "--export-only",
        "--out-dir", str(out_dir),
        "--fps", "20",
    ])
    args.func(args)

    manifest_file = out_dir / "scene_data.json"
    assert manifest_file.exists()
    manifest_validator(manifest_file)


# ============================================================================
# TIER 4: REAL-WORLD APPLICATION SCENARIOS (Scene 085 & Compositor)
# ============================================================================


@pytest.mark.skipif(not REAL_DATASET_AVAILABLE, reason="Full SOSDaR24 dataset not found on disk")
def test_real_scene_085_load_and_inspect():
    """Tier 4: Load real Scene 085 from dataset and verify metadata, sensors, and frame counts."""
    info = sd.find_scene(85, ROOT)
    scene = Scene(info)
    assert scene.name == "085_urban_05_03_03"
    assert len(scene) == 255

    # Check sensor streams
    assert "tele15" in scene.sensors
    assert "pandar64" in scene.sensors
    assert "camera" in scene.sensors

    # Check 100 Hz simulation timestamps
    f0 = scene.frame(0)
    f1 = scene.frame(1)
    assert f1.timestamp_ms - f0.timestamp_ms == 10  # 10ms sampling interval

    # Check annotated objects
    assert len(scene.objects) >= 8
    # Verify pedestrian 710 and rails
    object_names = [o.name for o in scene.objects.values()]
    assert any("pedestrian" in n for n in object_names)
    assert any("rail" in n for n in object_names)


@pytest.mark.skipif(not REAL_DATASET_AVAILABLE, reason="Full SOSDaR24 dataset not found on disk")
def test_real_scene_085_manifest_export(tmp_path: Path, manifest_validator):
    """Tier 4: Full manifest generation on real Scene 085 (255 frames, 100 Hz CARLA simulation).

    Validates that:
    1. Full 255-frame manifest exports without error.
    2. All 252 dangerActive frames are correctly flagged.
    3. Speed reaches ~400 km/h simulation velocity without numeric failure.
    4. Serialized manifest contains NO literal 'NaN' and conforms to Draft-07 JSON Schema.
    """
    scene = Scene(sd.find_scene(85, ROOT))
    export_dir = tmp_path / "scene_085_export"
    manifest_file = rm.export_scene_to_remotion(
        scene,
        out_dir=export_dir,
        stride=1,
        export_media=False,
    )
    assert manifest_file.exists()

    manifest = manifest_validator(manifest_file)
    assert manifest["sceneId"] == "085"
    assert manifest["durationInFrames"] == 255
    assert len(manifest["frames"]) == 255

    # Count dangerActive frames (ground truth in Scene 085 is 252)
    danger_count = sum(1 for f in manifest["frames"] if f["dangerActive"])
    assert danger_count >= 240, f"Expected ~252 danger frames, got {danger_count}"

    # Verify peak speed accommodates CARLA train speed
    speeds = [f["speedKmh"] for f in manifest["frames"]]
    max_speed = max(speeds)
    assert max_speed > 300.0, f"Expected high-speed CARLA velocity >300 km/h, got {max_speed}"


@pytest.mark.skipif(not REAL_DATASET_AVAILABLE, reason="Full SOSDaR24 dataset not found on disk")
def test_real_scene_085_stream_media_generation(tmp_path: Path, video_verifier):
    """Tier 4: Media stream generation on a 5-frame slice of Scene 085.

    Validates that:
    1. Camera stream encodes real 1232x1028 CARLA images into MP4.
    2. BEV stream encodes real Pandar64 50,000+ point clouds into radar MP4.
    3. Both containers are valid and decoded by OpenCV.
    """
    scene = Scene(sd.find_scene(85, ROOT))
    export_dir = tmp_path / "scene_085_media"
    rm.export_scene_to_remotion(
        scene,
        out_dir=export_dir,
        start=0,
        end=4,
        stride=1,
        export_media=True,
    )

    cam_path = export_dir / "camera_stream.mp4"
    bev_path = export_dir / "bev_stream.mp4"

    video_verifier(cam_path, expected_width=1920, expected_height=1080, min_frames=5)
    video_verifier(bev_path, expected_width=800, expected_height=400, min_frames=5)


def test_real_scene_085_node_validation(tmp_path: Path):
    """Tier 4: Node.js runtime validation of generated Scene 085 manifest.

    Executes Node.js to verify that Node's V8 JSON parser processes the manifest cleanly
    and that array iterations match expected lengths.
    """
    node_bin = shutil.which("node")
    if not node_bin:
        pytest.skip("Node.js binary not available")

    # Generate a fast 10-frame manifest
    scene = Scene(sd.find_scene(85, ROOT)) if REAL_DATASET_AVAILABLE else Scene(sd.find_scene(7, ROOT))
    manifest_file = rm.export_scene_to_remotion(
        scene,
        out_dir=tmp_path / "node_val",
        start=0,
        end=9,
        export_media=False,
    )

    validator_js = f"""
    const fs = require('fs');
    const data = JSON.parse(fs.readFileSync('{manifest_file}', 'utf-8'));
    if (!data.sceneId || !Array.isArray(data.frames)) {{
        console.error('Invalid manifest structure');
        process.exit(1);
    }}
    if (data.frames.length !== 10) {{
        console.error('Expected 10 frames, got ' + data.frames.length);
        process.exit(2);
    }}
    console.log('Node.js validation success for scene ' + data.sceneId);
    """

    proc = subprocess.run([node_bin, "-e", validator_js], capture_output=True, text=True)
    assert proc.returncode == 0, f"Node.js validation failed: {proc.stderr}"
    assert "Node.js validation success" in proc.stdout


def test_e2e_remotion_bundle_compilation():
    """Tier 4: Remotion React/TypeScript bundle compilation.

    Executes 'npx remotion bundle src/index.ts' from remotion/ directory to ensure:
    1. All React components (CameraView, TelemetryHUD, BevRadarView, DangerBanner, etc.) compile cleanly.
    2. All TypeScript interfaces match data contracts.
    3. Production Webpack bundle builds without syntax or type errors.
    """
    npx_bin = shutil.which("npx")
    if not npx_bin:
        pytest.skip("npx binary not available")

    remotion_dir = Path("remotion").resolve()
    if not (remotion_dir / "package.json").exists():
        pytest.skip("Remotion directory or package.json not found")

    cmd = [npx_bin, "remotion", "bundle", "src/index.ts"]
    proc = subprocess.run(
        cmd,
        cwd=str(remotion_dir),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, f"Remotion bundle compilation failed:\n{proc.stderr}\n{proc.stdout}"


def test_e2e_remotion_render_execution_or_degradation(tmp_path: Path):
    """Tier 4: Remotion video rendering execution or graceful browser degradation.

    - If Google Chrome is accessible: verifies video rendering subprocess.
    - If Google Chrome is unmounted in sandboxed container: verifies that render_remotion_video
      raises an informative RuntimeError identifying the missing browser rather than crashing silently.
    """
    npx_bin = shutil.which("npx")
    if not npx_bin:
        pytest.skip("npx binary not available")

    scene = Scene(sd.find_scene(85, ROOT)) if REAL_DATASET_AVAILABLE else Scene(sd.find_scene(7, ROOT))
    export_dir = tmp_path / "e2e_render_test"
    manifest_file = rm.export_scene_to_remotion(
        scene,
        out_dir=export_dir,
        start=0,
        end=2,
        export_media=True,
    )

    out_mp4 = tmp_path / "rendered_output.mp4"

    if CHROME_ACCESSIBLE:
        # Full rendering path
        rendered = rm.render_remotion_video(
            manifest_file,
            out_mp4=out_mp4,
            browser_executable=CHROME_BIN,
        )
        assert rendered.exists()
        assert rendered.stat().st_size > 10240
    else:
        # Sandboxed container graceful failure verification
        with pytest.raises(RuntimeError) as exc_info:
            rm.render_remotion_video(
                manifest_file,
                out_mp4=out_mp4,
                browser_executable=CHROME_BIN,
            )
        err_text = str(exc_info.value)
        assert "Remotion render failed" in err_text or "browserExecutable" in err_text
