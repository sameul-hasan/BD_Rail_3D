"""Scene discovery for the SOSDaR24 folder layout.

Scene folders are named ``ID_map_path_static_dynamic``, e.g. ``085_urban_05_03_03``:

* ``ID``      scene id (001-100)
* ``map``     map name (``urban``)
* ``path``    path id inside the map -> ``info/paths/<map>_<path>.npy``
* ``static``  number of static obstacles
* ``dynamic`` number of dynamic obstacles

The dataset is distributed in several parts (``SOSDaR24_part_01`` ...), so scenes
are searched both directly under the root and one level below it.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Union

import numpy as np

SCENE_RE = re.compile(r"^(?P<id>\d{3})_(?P<map>[a-z][a-z0-9]*)_(?P<path>\d{2})_(?P<static>\d{2})_(?P<dynamic>\d{2})$")

PathLike = Union[str, os.PathLike]


def default_root() -> Path:
    """Dataset root: ``$SOSDAR24_ROOT`` if set, else the current directory."""
    return Path(os.environ.get("SOSDAR24_ROOT", ".")).expanduser().resolve()


@dataclass(frozen=True)
class SceneInfo:
    id: int
    map: str
    path: int
    n_static: int
    n_dynamic: int
    dir: Path

    @property
    def name(self) -> str:
        return self.dir.name

    @property
    def path_name(self) -> str:
        """Key of the train path in ``info/paths`` (e.g. ``urban_05``)."""
        return f"{self.map}_{self.path:02d}"

    @property
    def json(self) -> Path:
        return self.dir / f"{self.name}.json"

    @property
    def log(self) -> Optional[Path]:
        p = self.dir / f"{self.name}.log"
        return p if p.exists() else None

    @property
    def streams_dir(self) -> Path:
        return self.dir / "streams"

    @classmethod
    def from_dir(cls, d: PathLike) -> "SceneInfo":
        d = Path(d)
        m = SCENE_RE.match(d.name)
        if not m:
            raise ValueError(f"Not a SOSDaR24 scene folder name: {d.name!r}")
        return cls(
            id=int(m["id"]), map=m["map"], path=int(m["path"]),
            n_static=int(m["static"]), n_dynamic=int(m["dynamic"]), dir=d.resolve(),
        )


def _candidate_dirs(root: Path):
    has_sosdar = any(p.is_dir() and p.name.startswith("SOSDaR24_part_") for p in root.iterdir())
    for p in root.iterdir():
        if has_sosdar and p.name.startswith("BD_Rail24"):
            continue
        yield p
        if p.is_dir():
            yield from p.iterdir()


def load_splits(root: Optional[PathLike] = None) -> Dict[str, List[int]]:
    """Load ``info/splits.json`` if present (returns ``{"train": [...], "val": [...], "test": [...]}``)."""
    root_p = Path(root) if root is not None else default_root()
    candidates = [root_p / "info" / "splits.json"] + [d / "splits.json" for d in find_info_dirs(root_p)]
    for c in candidates:
        if c.is_file():
            data = json.loads(c.read_text())
            return {k: [int(x) for x in v] for k, v in data.items() if isinstance(v, list)}
    return {}


def discover(root: Optional[PathLike] = None, split: Optional[str] = None) -> List[SceneInfo]:
    """Return all scenes under ``root`` sorted by id, optionally filtered by ``split``."""
    root_p = Path(root) if root is not None else default_root()
    if SCENE_RE.match(root_p.name):  # root is itself a scene
        return [SceneInfo.from_dir(root_p)]
    scenes = {}
    for d in _candidate_dirs(root_p):
        if d.is_dir() and SCENE_RE.match(d.name):
            info = SceneInfo.from_dir(d)
            scenes.setdefault(info.id, info)
    out = [scenes[k] for k in sorted(scenes)]
    if split is not None:
        splits = load_splits(root_p)
        allowed = set(splits.get(split, []))
        out = [s for s in out if s.id in allowed]
    return out


def find_scene(key: Union[int, str, PathLike], root: Optional[PathLike] = None) -> SceneInfo:
    """Resolve a scene by id (``85``/``"085"``), folder name, or path."""
    if isinstance(key, (str, os.PathLike)) and Path(key).is_dir() and SCENE_RE.match(Path(key).name):
        return SceneInfo.from_dir(key)
    scenes = discover(root)
    key_s = str(key)
    for s in scenes:
        if key_s.isdigit() and s.id == int(key_s):
            return s
        if s.name == key_s:
            return s
    raise KeyError(f"Scene {key!r} not found under {Path(root) if root else default_root()}")


def find_info_dirs(root: Optional[PathLike] = None) -> List[Path]:
    root = Path(root) if root is not None else default_root()
    return [c for c in [root / "info", *sorted(root.glob("*/info"))] if (c / "paths").is_dir()]


def find_info_dir(root: Optional[PathLike] = None) -> Optional[Path]:
    dirs = find_info_dirs(root)
    return dirs[0] if dirs else None


def load_paths(root: Optional[PathLike] = None, carla_frame: bool = False) -> Dict[str, np.ndarray]:
    """Load the train paths from ``info/paths/*.npy``.

    The arrays are stored in CARLA's left-handed frame. By default the y axis is
    negated so the paths are expressed in the same right-handed ``odom`` frame
    used by the OpenLABEL odometry. Pass ``carla_frame=True`` to get the raw data.
    """
    dirs = find_info_dirs(root)
    if not dirs:
        return {}
    out = {}
    for info in dirs:
        for f in sorted((info / "paths").glob("*.npy")):
            a = np.load(f).astype(np.float64)
            if not carla_frame:
                a = a.copy()
                a[:, 1] *= -1.0
            out[f.stem] = a
    return out

