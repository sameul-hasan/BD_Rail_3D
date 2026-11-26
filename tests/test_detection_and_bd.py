"""Tests for interpretable detection and BD-Rail24 Bangladesh dataset generation."""

from collections import Counter

import numpy as np
import pytest

import sosdar24 as sd
from sosdar24.bd_gen import BDSceneSpec, build_bd100_catalog, generate_bd_scene, write_bd_info
from sosdar24.detection import detect_obstacles, evaluate_scenes, evaluate_scenes_breakdown, extract_track
from sosdar24.index import load_splits
from sosdar24.remotion import export_scene_to_remotion


def test_bd_scene_generation_and_detection(tmp_path):
    spec = BDSceneSpec(
        scene_id=1,
        env="dhaka",
        path_id=1,
        gauge_type="dual",
        curvature=0.001,
        n_frames=6,
        seed=7,
        static_obs=[("vendor_stall", 35.0, 2.5)],
        dynamic_obs=[("rickshaw", 42.0, 0.2, 0.0, 0.0)],
    )
    scene_dir = generate_bd_scene(spec, tmp_path)
    sc = sd.Scene(scene_dir)
    assert len(sc) == 6
    f = sc.frame(2)
    rails = f.rails()
    assert set(rails) == {"left_rail", "right_rail", "middle_rail"}
    # Broad gauge outer = 1.676 m
    np.testing.assert_allclose(
        np.linalg.norm(rails["left_rail"][:5] - rails["right_rail"][:5], axis=1),
        1.676,
        atol=0.02,
    )

    pc = f.pointcloud("pandar64")
    trk = extract_track(pc, expected_gauge=1.676)
    assert trk is not None
    assert abs(trk.gauge_m - 1.676) < 0.15

    res = detect_obstacles(pc, track=trk)
    assert len(res.obstacles) >= 1
    # Rickshaw on track (lat=0.2) should be flagged dangerous
    assert any(o.dangerous for o in res.obstacles)

    metrics = evaluate_scenes([sc], stride=2, expected_gauge=1.676)
    assert metrics["track_detection_rate"] == 1.0
    assert metrics["recall"] > 0.5
    assert metrics["dangerous_recall"] > 0.5


def test_bd100_catalog_stratification(tmp_path):
    specs = build_bd100_catalog()
    assert len(specs) == 100
    assert sum(s.n_frames for s in specs) == 12000
    assert Counter(s.part for s in specs) == {1: 20, 2: 20, 3: 20, 4: 20, 5: 20}
    assert set(Counter(s.env for s in specs)) == {"dhaka", "station", "crossing", "bridge", "junction", "floodplain"}
    assert Counter(s.gauge_type for s in specs) == {"broad": 36, "meter": 32, "dual": 32}
    assert Counter(s.weather for s in specs) == {
        "clear_day": 35,
        "overcast_haze": 15,
        "monsoon_rain": 20,
        "winter_fog": 15,
        "night": 15,
    }
    splits = Counter(s.split for s in specs)
    assert splits == {"train": 70, "val": 15, "test": 15}
    for sp_name in ("val", "test"):
        sub = [s for s in specs if s.split == sp_name]
        assert len({s.env for s in sub}) == 6
        assert all(c >= 4 for c in Counter(s.gauge_type for s in sub).values())
        assert all(c >= 2 for c in Counter(s.weather for s in sub).values())

    write_bd_info(specs, tmp_path)
    loaded = load_splits(tmp_path)
    assert len(loaded["train"]) == 70
    assert len(loaded["val"]) == 15
    assert len(loaded["test"]) == 15
    assert set(loaded["train"]).isdisjoint(loaded["val"])
    assert set(loaded["train"]).isdisjoint(loaded["test"])
    assert set(loaded["val"]).isdisjoint(loaded["test"])


@pytest.mark.parametrize(
    "env,weather,gauge,has_siding,obs_s,obs_d",
    [
        ("station", "clear_day", "broad", False, [("vendor_stall", 32.0, -3.2)], [("pedestrian", 40.0, 2.8, 0.0, 0.0)]),
        ("bridge", "night", "dual", False, [("handcart", 42.0, 0.2)], [("track_worker", 36.0, 0.4, -0.1, 0.0)]),
        ("junction", "winter_fog", "meter", True, [("parked_wagon", 46.0, 4.5)], [("easybike", 40.0, 0.1, 0.0, 0.0)]),
    ],
)
def test_bd_new_corridors_and_weather_schema(
    tmp_path, manifest_validator, env, weather, gauge, has_siding, obs_s, obs_d
):
    spec = BDSceneSpec(
        scene_id=50,
        env=env,
        path_id=5,
        gauge_type=gauge,
        curvature=0.001,
        n_frames=4,
        seed=99,
        static_obs=obs_s,
        dynamic_obs=obs_d,
        weather=weather,
        split="test",
        part=3,
        has_siding=has_siding,
    )
    scene_dir = generate_bd_scene(spec, tmp_path)
    assert scene_dir.parent.name == "BD_Rail24_part_03"
    sc = sd.Scene(scene_dir)
    assert len(sc) == 4
    assert sc.raw["metadata"]["weather"] == weather
    assert sc.raw["metadata"]["corridor"] == env

    f0 = sc.frame(0)
    assert f0.image().shape == (1028, 1232, 3)
    pc = f0.pointcloud("pandar64")
    assert len(pc) > 500
    assert len(f0.cuboids("pandar64")) == len(obs_s) + len(obs_d)

    manifest_file = export_scene_to_remotion(sc, out_dir=tmp_path / "remotion_out", export_media=False)
    manifest_validator(manifest_file)

    bd_metrics = evaluate_scenes_breakdown([sc], stride=2)
    assert env in bd_metrics["breakdown"]["corridor"]
    assert weather in bd_metrics["breakdown"]["weather"]
    assert gauge in bd_metrics["breakdown"]["gauge_type"]


def test_detection_video_and_cli_flags(tmp_path):
    from sosdar24.video import compose_detection_frame, render_scene_video

    spec = BDSceneSpec(
        scene_id=61,
        env="dhaka",
        path_id=1,
        gauge_type="broad",
        curvature=0.001,
        n_frames=3,
        seed=77,
        static_obs=[("vendor_stall", 32.0, 2.2)],
        dynamic_obs=[("pedestrian", 24.0, 0.2, -0.2, 0.0)],
        weather="clear_day",
    )
    scene_dir = generate_bd_scene(spec, tmp_path)
    sc = sd.Scene(scene_dir)

    det_img = compose_detection_frame(sc.frame(0), width=1280, height=720)
    assert det_img.shape == (720, 1280, 3)
    assert det_img.dtype.name == "uint8"

    mp4_out = tmp_path / "det.mp4"
    gif_out = tmp_path / "det.gif"
    render_scene_video(sc, mp4_out, fps=10, width=960, gif=gif_out, gif_width=480, detect=True, progress=False)
    assert mp4_out.is_file() and mp4_out.stat().st_size > 1000
    assert gif_out.is_file() and gif_out.stat().st_size > 1000



