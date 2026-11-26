"""Integration tests against the real SOSDaR24 data (skipped when not available).

Set ``SOSDAR24_ROOT`` or run from the folder containing ``SOSDaR24_part_*``.
"""

import numpy as np
import pytest

import sosdar24 as sd
from sosdar24 import geometry as g

ROOT = sd.default_root()
SCENES = sd.discover(ROOT)
pytestmark = pytest.mark.skipif(len(SCENES) < 100, reason="SOSDaR24 dataset not found")


def test_all_scenes_found():
    assert [s.id for s in SCENES] == list(range(1, 101))


def test_paths():
    paths = sd.load_paths(ROOT)
    assert {f"urban_{i:02d}" for i in range(1, 11)} <= set(paths)
    sc = sd.Scene(sd.find_scene(1, ROOT))
    start = sc.frame(0).ego_to_odom[:3, 3]
    p = paths[sc.info.path_name]
    assert np.min(np.linalg.norm(p[:, :2] - start[:2], axis=1)) < 1.0  # odom-aligned after y flip


@pytest.mark.parametrize("sid,frames", [(1, 591), (85, 255)])
def test_scene_frames(sid, frames):
    sc = sd.Scene(sd.find_scene(sid, ROOT))
    assert len(sc) == frames
    for i in (0, frames // 2, frames - 1):
        f = sc.frame(i)
        for s in sc.sensors:
            assert f.uri(s).exists()


def test_rail_gauge_and_projection():
    sc = sd.Scene(sd.find_scene(85, ROOT))
    f = sc.frame(30)
    r = f.rails()
    np.testing.assert_allclose(np.linalg.norm(r["left_rail"] - r["right_rail"], axis=1)[:10], 1.6, atol=0.05)
    pts = g.transform_points(sc.transform("tele15", "camera"), r["left_rail"][1:6])
    uv, valid = g.project_points(pts, sc.intrinsics())
    w, h = sc.image_size()
    assert valid.all()
    assert np.all((uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] > h / 2) & (uv[:, 1] < h))


def test_cuboids_contain_their_points():
    sc = sd.Scene(sd.find_scene(85, ROOT))
    f = sc.frame(120)
    pc = f.pointcloud("pandar64")
    P = sd.xyz(pc)
    boxes = f.cuboids("pandar64")
    assert boxes
    for a in boxes:
        m = a.contains(P, margin=0.1)
        ids = set(pc["object_id"][m].tolist())
        assert int(a.uid) in ids, f"{a.name}: points inside box have ids {ids}"


def test_rail_tag_points_near_rails():
    sc = sd.Scene(sd.find_scene(85, ROOT))
    f = sc.frame(50)
    pc = f.pointcloud("pandar64")
    rail = pc[pc["object_tag"] == 32]
    rail = rail[rail["x"] < 30]
    lat = np.abs(rail["y"] - np.interp(rail["x"], *f.track_centerline()[:, :2].T))
    assert len(rail) > 50
    assert np.median(np.abs(lat - 0.8)) < 0.15

