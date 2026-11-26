"""Minimal, dependency-free PCD (v0.7) reader/writer.

Supports ``DATA ascii`` and ``DATA binary`` with arbitrary FIELDS/SIZE/TYPE/COUNT.
SOSDaR24 point clouds are binary with fields ``x y z object_id object_tag``.
"""

from __future__ import annotations

import io
import os
from pathlib import Path
from typing import Dict, List, Union

import numpy as np

_TYPES = {
    ("F", 4): "f4", ("F", 8): "f8",
    ("U", 1): "u1", ("U", 2): "u2", ("U", 4): "u4", ("U", 8): "u8",
    ("I", 1): "i1", ("I", 2): "i2", ("I", 4): "i4", ("I", 8): "i8",
}
_REV = {np.dtype("<" + v).str: k for k, v in _TYPES.items()}


def _parse_header(f) -> Dict[str, List[str]]:
    header: Dict[str, List[str]] = {}
    while True:
        line = f.readline()
        if not line:
            raise ValueError("Unexpected end of file while reading PCD header")
        s = line.decode("ascii", errors="replace").strip()
        if not s or s.startswith("#"):
            continue
        key, *vals = s.split()
        header[key.upper()] = vals
        if key.upper() == "DATA":
            return header


def _dtype_from_header(h: Dict[str, List[str]]) -> np.dtype:
    fields = h["FIELDS"]
    sizes = [int(x) for x in h["SIZE"]]
    types = [t.upper() for t in h["TYPE"]]
    counts = [int(x) for x in h.get("COUNT", ["1"] * len(fields))]
    desc = []
    for name, sz, t, c in zip(fields, sizes, types, counts):
        base = "<" + _TYPES[(t, sz)]
        desc.append((name, base, (c,)) if c > 1 else (name, base))
    return np.dtype(desc)


def read_pcd(path: Union[str, os.PathLike]) -> np.ndarray:
    """Read a PCD file into a numpy structured array (one record per point)."""
    with open(path, "rb") as f:
        h = _parse_header(f)
        data = f.read()
    dtype = _dtype_from_header(h)
    n = int(h["POINTS"][0]) if "POINTS" in h else int(h["WIDTH"][0]) * int(h.get("HEIGHT", ["1"])[0])
    kind = h["DATA"][0].lower()
    if kind == "binary":
        if len(data) < n * dtype.itemsize:
            raise ValueError(f"{path}: truncated PCD ({len(data)} bytes, expected {n * dtype.itemsize})")
        return np.frombuffer(data, dtype=dtype, count=n).copy()
    if kind == "ascii":
        out = np.empty(n, dtype=dtype)
        if n == 0:
            return out
        table = np.loadtxt(io.BytesIO(data), ndmin=2)
        col = 0
        for name in dtype.names:
            c = int(np.prod(dtype[name].shape)) or 1
            vals = table[:, col:col + c]
            out[name] = vals.reshape(out[name].shape)
            col += c
        return out
    raise NotImplementedError(f"PCD DATA type {kind!r} is not supported")


def write_pcd(path: Union[str, os.PathLike], arr: np.ndarray, binary: bool = True) -> None:
    """Write a structured array as PCD v0.7."""
    arr = np.ascontiguousarray(arr)
    fields, sizes, types, counts = [], [], [], []
    desc = []
    for name in arr.dtype.names:
        sub = arr.dtype[name]
        base = sub.base.newbyteorder("<")
        t, sz = _REV[base.str]
        fields.append(name); sizes.append(str(sz)); types.append(t)
        counts.append(str(int(np.prod(sub.shape)) if sub.shape else 1))
        desc.append((name, base.str, sub.shape) if sub.shape else (name, base.str))
    le = arr.astype(np.dtype(desc))
    header = (
        "# .PCD v0.7 - Point Cloud Data file format\n"
        "VERSION 0.7\n"
        f"FIELDS {' '.join(fields)}\n"
        f"SIZE {' '.join(sizes)}\n"
        f"TYPE {' '.join(types)}\n"
        f"COUNT {' '.join(counts)}\n"
        f"WIDTH {len(arr)}\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\n"
        f"POINTS {len(arr)}\nDATA {'binary' if binary else 'ascii'}\n"
    )
    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        if binary:
            f.write(le.tobytes())
        else:
            flat = [le[n].reshape(len(le), -1).astype(np.float64) for n in le.dtype.names]
            np.savetxt(f, np.hstack(flat) if flat else np.empty((0, 0)), fmt="%.9g")


def xyz(arr: np.ndarray) -> np.ndarray:
    """(N, 3) float array of point coordinates."""
    return np.stack([arr["x"], arr["y"], arr["z"]], axis=1)

