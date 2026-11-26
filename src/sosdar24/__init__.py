"""Toolkit for the Synthetic Open Sensor Data for Rail 2024 (SOSDaR24) dataset."""

from .index import SceneInfo, discover, find_scene, load_paths, default_root
from .pcd import read_pcd, write_pcd, xyz
from .openlabel import Scene, Frame, Annotation, ObjectMeta
from . import geometry, tags

__all__ = [
    "SceneInfo", "discover", "find_scene", "load_paths", "default_root",
    "read_pcd", "write_pcd", "xyz",
    "Scene", "Frame", "Annotation", "ObjectMeta",
    "geometry", "tags",
]
__version__ = "0.1.0"

