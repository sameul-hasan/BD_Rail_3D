import numpy as np
import pytest

from sosdar24.pcd import read_pcd, write_pcd, xyz

DT = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("object_id", "<u4"), ("object_tag", "<u4")])


def _cloud(n=100, seed=0):
    rng = np.random.default_rng(seed)
    a = np.empty(n, DT)
    for k in "xyz":
        a[k] = rng.normal(size=n)
    a["object_id"] = rng.integers(0, 1000, n)
    a["object_tag"] = rng.integers(0, 34, n)
    return a


@pytest.mark.parametrize("binary", [True, False])
def test_roundtrip(tmp_path, binary):
    a = _cloud()
    p = tmp_path / "c.pcd"
    write_pcd(p, a, binary=binary)
    b = read_pcd(p)
    assert b.dtype.names == a.dtype.names
    np.testing.assert_allclose(xyz(b), xyz(a), rtol=1e-6)
    np.testing.assert_array_equal(b["object_tag"], a["object_tag"])
    np.testing.assert_array_equal(b["object_id"], a["object_id"])


def test_header_sosdar24_style(tmp_path):
    a = _cloud(5)
    p = tmp_path / "c.pcd"
    write_pcd(p, a)
    head = p.read_bytes().split(b"DATA binary\n")[0].decode()
    assert "FIELDS x y z object_id object_tag" in head
    assert "TYPE F F F U U" in head
    assert "POINTS 5" in head


def test_empty(tmp_path):
    p = tmp_path / "e.pcd"
    write_pcd(p, np.empty(0, DT))
    assert len(read_pcd(p)) == 0


def test_truncated(tmp_path):
    p = tmp_path / "t.pcd"
    write_pcd(p, _cloud(10))
    p.write_bytes(p.read_bytes()[:-8])
    with pytest.raises(ValueError):
        read_pcd(p)

