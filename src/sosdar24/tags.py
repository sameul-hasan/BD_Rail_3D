"""Semantic tags stored in the ``object_tag`` field of SOSDaR24 point clouds.

IDs 0-28 follow the CARLA 0.9.14 semantic segmentation table. IDs 30-33 are
custom railway classes added by the dataset authors; they are **not documented**
upstream and their names below were inferred empirically from their geometry
relative to the annotated rail polylines (standard gauge, 1.6 m between rails):

=====  =============  ===========================================================
 tag    name           evidence (median over several scenes, ego frame)
=====  =============  ===========================================================
 32     rail           ~0.80 m from track centre, z ≈ -1.35 (rail head, z=-1.33)
 31     fastening      ~0.73 m from centre (just inside rails), z ≈ -1.49
 33     sleeper        up to ~1.35 m from centre, z ≈ -1.54
 30     ballast        ~2.0-2.5 m from centre, z ≈ -1.70 (track-bed shoulder)
=====  =============  ===========================================================
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

# id -> (name, RGB 0-255)
TAGS: Dict[int, Tuple[str, Tuple[int, int, int]]] = {
    0: ("unlabeled", (110, 110, 110)),
    1: ("road", (128, 64, 128)),
    2: ("sidewalk", (244, 35, 232)),
    3: ("building", (70, 70, 70)),
    4: ("wall", (102, 102, 156)),
    5: ("fence", (190, 153, 153)),
    6: ("pole", (153, 153, 153)),
    7: ("traffic_light", (250, 170, 30)),
    8: ("traffic_sign", (220, 220, 0)),
    9: ("vegetation", (107, 142, 35)),
    10: ("terrain", (152, 251, 152)),
    11: ("sky", (70, 130, 180)),
    12: ("pedestrian", (220, 20, 60)),
    13: ("rider", (255, 0, 0)),
    14: ("car", (0, 0, 142)),
    15: ("truck", (0, 0, 70)),
    16: ("bus", (0, 60, 100)),
    17: ("train", (0, 80, 100)),
    18: ("motorcycle", (0, 0, 230)),
    19: ("bicycle", (119, 11, 32)),
    20: ("static", (110, 190, 160)),
    21: ("dynamic", (170, 120, 50)),
    22: ("other", (55, 90, 80)),
    23: ("water", (45, 60, 150)),
    24: ("road_line", (157, 234, 50)),
    25: ("ground", (81, 0, 81)),
    26: ("bridge", (150, 100, 100)),
    27: ("rail_track", (230, 150, 140)),
    28: ("guard_rail", (180, 165, 180)),
    # Custom SOSDaR24 railway classes (inferred, see module docstring)
    30: ("ballast", (160, 120, 80)),
    31: ("fastening", (0, 255, 255)),
    32: ("rail", (255, 255, 0)),
    33: ("sleeper", (255, 140, 0)),
}

INFERRED_TAGS = frozenset({30, 31, 32, 33})
RAIL_TAGS = frozenset({31, 32, 33})  # points belonging to the track itself

_LUT = np.full((256, 3), 255, dtype=np.uint8)
for _k, (_n, _c) in TAGS.items():
    _LUT[_k] = _c


def name(tag: int) -> str:
    return TAGS.get(int(tag), (f"tag_{int(tag)}", None))[0]


def colors(tag_array: np.ndarray) -> np.ndarray:
    """(N, 3) uint8 RGB colors for an array of tag ids."""
    return _LUT[np.clip(np.asarray(tag_array, dtype=np.int64), 0, 255)]

