"""OpenLABEL parsing on a synthetic, minimal scene that mimics the SOSDaR24 schema."""

import json

import numpy as np
import pytest

from sosdar24 import Scene, discover, find_scene
from sosdar24.pcd import write_pcd

I4 = np.eye(4).ravel().tolist()
CAM = [0, 0, 1, 0, -1, 0, 0, 0, 0, -1, 0, 0, 0, 0, 0, 1]  # camera(z fwd) -> ego(x fwd)


def _make_scene(root):
    name = "007_urban_03_01_01"
    d = root / "SOSDaR24_part_01" / name
    for s in ("tele15", "pandar64", "camera"):
        (d / "streams" / s).mkdir(parents=True)
    frames = {}
    dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("object_id", "<u4"), ("object_tag", "<u4")])
    for i in range(3):
        ts = 1000 + 10 * i
        ego = np.eye(4)
        ego[:3, 3] = [100 + i, 50, 1.7]
        pc = np.zeros(4, dt)
        pc["x"] = [20, 20.2, 50, 3]
        pc["object_id"] = [5, 5, 0, 0]
        pc["object_tag"] = [12, 12, 0, 32]
        for s in ("tele15", "pandar64"):
            write_pcd(d / "streams" / s / f"{ts}.pcd", pc)
        cub = [20 - i, 0, 0, 0, 0, 0, 1, 1, 2]
        frames[str(i)] = {
            "frame_properties": {
                "transforms": {"ego_train_to_odom": {
                    "src": "ego_train", "dst": "odom",
                    "transform_src_to_dst": {"matrix4x4": ego.ravel().tolist()},
                    "odometry_xyzypr": [100 + i, 50, 1.7, 0, 0, 0]}},
                "streams": {s: {"stream_properties": {"uri": f"streams/{s}/{ts}.{'png' if s == 'camera' else 'pcd'}"}}
                            for s in ("tele15", "pandar64", "camera")},
            },
            "objects": {
                "1": {"object_data": {"poly3d": [{"name": "rail_poly3d", "coordinate_system": "tele15",
                                                  "val": [0, 0.8, -1.33, 4, 0.8, -1.33, 8, 0.8, -1.33]}]}},
                "2": {"object_data": {"poly3d": [{"name": "rail_poly3d", "coordinate_system": "tele15",
                                                  "val": [0, -0.8, -1.33, 4, -0.8, -1.33, 8, -0.8, -1.33]}]}},
                "5": {"object_data": {
                    "text": [{"name": "class", "val": "pedestrian"}],
                    "cuboid": [{"name": "cuboid_3d_pandar64", "coordinate_system": "pandar64", "val": cub}],
                    "boolean": [{"name": "dynamic", "val": True}, {"name": "dangerous", "val": i > 0}]}},
            },
        }
    ol = {"openlabel": {
        "metadata": {"schema_version": "1.0.0", "rec_file": f"{name}.log"},
        "coordinate_systems": {
            "odom": {"type": "scene_cs", "parent": "", "children": ["ego_train"]},
            "ego_train": {"type": "local_cs", "parent": "odom", "children": ["tele15", "pandar64", "camera"],
                          "pose_wrt_parent": {"matrix4x4": I4}},
            "tele15": {"type": "sensor_cs", "parent": "ego_train", "pose_wrt_parent": {"matrix4x4": I4}},
            "pandar64": {"type": "sensor_cs", "parent": "ego_train", "pose_wrt_parent": {"matrix4x4": I4}},
            "camera": {"type": "sensor_cs", "parent": "ego_train", "pose_wrt_parent": {"matrix4x4": CAM}},
        },
        "objects": {
            "0": {"name": "ego_train", "type": "train"},
            "1": {"name": "left_rail", "type": "rail", "frame_intervals": [{"frame_start": 0, "frame_end": 2}]},
            "2": {"name": "right_rail", "type": "rail", "frame_intervals": [{"frame_start": 0, "frame_end": 2}]},
            "5": {"name": "pedestrian_5", "type": "pedestrian", "frame_intervals": [{"frame_start": 0, "frame_end": 2}]},
        },
        "streams": {
            "tele15": {"type": "lidar"}, "pandar64": {"type": "lidar"},
            "camera": {"type": "camera", "stream_properties": {"intrinsics_pinhole": {
                "width_px": 1232, "height_px": 1028,
                "camera_matrix_3x4": [700, 0, 616, 0, 0, 700, 514, 0, 0, 0, 1, 0]}}},
        },
        "frames": frames,
        "frame_intervals": [{"frame_start": 0, "frame_end": 2}],
    }}
    (d / f"{name}.json").write_text(json.dumps(ol))
    return d


@pytest.fixture
def scene(tmp_path):
    _make_scene(tmp_path)
    return Scene(find_scene(7, tmp_path))


def test_discover(tmp_path):
    _make_scene(tmp_path)
    s = discover(tmp_path)
    assert len(s) == 1
    info = s[0]
    assert (info.id, info.map, info.path, info.n_static, info.n_dynamic) == (7, "urban", 3, 1, 1)
    assert info.path_name == "urban_03"
    assert info.log is None


def test_scene_basics(scene):
    assert len(scene) == 3
    assert scene.lidars == ["tele15", "pandar64"]
    assert scene.cameras == ["camera"]
    assert scene.intrinsics().shape == (3, 4)
    assert scene.image_size() == (1232, 1028)
    assert [o.name for o in scene.obstacles] == ["pedestrian_5"]


def test_transforms(scene):
    f = scene.frame(2)
    np.testing.assert_allclose(f.ego_to_odom[:3, 3], [102, 50, 1.7])
    T = scene.transform("tele15", "camera")
    np.testing.assert_allclose(T[:3, :3] @ [1, 0, 0], [0, 0, 1], atol=1e-12)  # forward -> optical axis
    T2 = scene.transform("pandar64", "odom", 1)
    np.testing.assert_allclose(T2 @ [0, 0, 0, 1], [101, 50, 1.7, 1])


def test_frame_data(scene):
    f = scene.frame(1)
    assert f.timestamp_ms == 1010
    assert len(f.pointcloud("tele15")) == 4
    r = f.rails()
    assert set(r) == {"left_rail", "right_rail"}
    np.testing.assert_allclose(np.linalg.norm(r["left_rail"] - r["right_rail"], axis=1), 1.6)
    np.testing.assert_allclose(f.track_centerline()[:, 1], 0)


def test_cuboids(scene):
    f = scene.frame(1)
    boxes = f.cuboids("pandar64")
    assert len(boxes) == 1 and f.cuboids("tele15") == []
    a = boxes[0]
    assert (a.cls, a.dynamic, a.dangerous) == ("pedestrian", True, True)
    assert a.distance == pytest.approx(19)
    pc = scene.frame(0).pointcloud()
    from sosdar24.pcd import xyz
    m = scene.frame(0).cuboids("pandar64")[0].contains(xyz(pc))
    assert m.tolist() == [True, True, False, False]
    # re-expressed in odom
    b = f.cuboids("pandar64", cs="odom")[0]
    np.testing.assert_allclose(b.center, [101 + 19, 50, 1.7])


def test_frame_out_of_range(scene):
    with pytest.raises(IndexError):
        scene.frame(99)

