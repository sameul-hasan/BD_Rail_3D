"""Procedural seamless PBR texture and sky-dome synthesis for BD-Rail24 v3.0.

All textures are strictly periodic (tile-seamless) and return ``uint8`` RGB
albedo and tangent-space normal maps calibrated to SOSDaR24 CARLA tones.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Tuple

import cv2
import numpy as np


def _periodic_fbm(size: int, base_freq: int = 4, octaves: int = 4, seed: int = 0) -> np.ndarray:
    """Fast tileable periodic 2D FBM noise in [0, 1] via FFT-friendly bilinear harmonics."""
    rng = np.random.default_rng(seed)
    out = np.zeros((size, size), dtype=np.float32)
    amp = 1.0
    norm = 0.0
    for o in range(octaves):
        freq = max(2, base_freq * (2 ** o))
        grid = rng.random((freq, freq), dtype=np.float32)
        # Tile-aware periodic upsampling by padding 1 wrap row/col
        padded = np.pad(grid, ((0, 1), (0, 1)), mode="wrap")
        up = cv2.resize(padded, (size + 1, size + 1), interpolation=cv2.INTER_CUBIC)[:size, :size]
        out += amp * up
        norm += amp
        amp *= 0.5
    out /= max(1e-6, norm)
    return np.clip(out, 0.0, 1.0)


def _height_to_normal(height: np.ndarray, strength: float = 3.5) -> np.ndarray:
    """Convert periodic [0, 1] heightfield to tangent-space RGB normal map."""
    h = height.astype(np.float32)
    gx = (np.roll(h, -1, axis=1) - np.roll(h, 1, axis=1)) * 0.5 * strength
    gy = (np.roll(h, -1, axis=0) - np.roll(h, 1, axis=0)) * 0.5 * strength
    nz = np.ones_like(h)
    nx = -gx
    ny = -gy
    inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-8)
    rgb = np.stack([
        (nx * inv_len * 0.5 + 0.5) * 255.0,
        (ny * inv_len * 0.5 + 0.5) * 255.0,
        (nz * inv_len * 0.5 + 0.5) * 255.0,
    ], axis=-1)
    return np.clip(rgb, 0, 255).astype(np.uint8)


@lru_cache(maxsize=8)
def ballast_pbr(size: int = 512) -> Tuple[np.ndarray, np.ndarray]:
    """Periodic rounded river-stone ballast pebble albedo + normal map matching SOSDaR24."""
    rng = np.random.default_rng(101)
    cells = 14  # 14x14 pebbles per 2m x 2m tile (~14 cm stone size)
    # Jittered grid of stone centers in [0, 1)^2
    gx, gy = np.meshgrid(np.arange(cells), np.arange(cells), indexing="ij")
    pts_x = (gx + 0.15 + 0.70 * rng.random((cells, cells))) / cells
    pts_y = (gy + 0.15 + 0.70 * rng.random((cells, cells))) / cells
    stone_shade = 0.72 + 0.28 * rng.random((cells, cells))
    stone_warm = rng.uniform(-0.06, 0.08, (cells, cells))
    stone_scale = rng.uniform(0.85, 1.18, (cells, cells))

    # Evaluate periodic F1/F2 Worley distance vectorized per pixel
    coords = np.linspace(0.0, 1.0, size, endpoint=False, dtype=np.float32)
    yy, xx = np.meshgrid(coords, coords, indexing="ij")

    d1 = np.full((size, size), 1e9, dtype=np.float32)
    d2 = np.full((size, size), 1e9, dtype=np.float32)
    id_x = np.zeros((size, size), dtype=np.int32)
    id_y = np.zeros((size, size), dtype=np.int32)

    # Check only neighboring 3x3 cells per pixel by iterating 9 offsets!
    cx_idx = np.floor(xx * cells).astype(np.int32)
    cy_idx = np.floor(yy * cells).astype(np.int32)
    for ox in (-1, 0, 1):
        for oy in (-1, 0, 1):
            nx = (cx_idx + ox) % cells
            ny = (cy_idx + oy) % cells
            px = pts_x[nx, ny]
            py = pts_y[nx, ny]
            dx = np.abs(xx - px)
            dy = np.abs(yy - py)
            dx = np.minimum(dx, 1.0 - dx)
            dy = np.minimum(dy, 1.0 - dy)
            dist = np.sqrt(dx * dx + dy * dy) * stone_scale[nx, ny]
            closer1 = dist < d1
            d2 = np.where(closer1, d1, np.minimum(d2, dist))
            d1 = np.where(closer1, dist, d1)
            id_x = np.where(closer1, nx, id_x)
            id_y = np.where(closer1, ny, id_y)

    # Rounded dome profile per pebble + dark AO crevice in valleys
    edge = np.clip((d2 - d1) * cells * 1.9, 0.0, 1.0)
    dome = np.sqrt(np.clip(edge, 0.0, 1.0))
    grain = _periodic_fbm(size, base_freq=16, octaves=3, seed=102)
    height = np.clip(dome * (0.82 + 0.18 * grain), 0.0, 1.0)

    shade = stone_shade[id_x, id_y] * (0.35 + 0.65 * dome) + 0.10 * (grain - 0.5)
    warm = stone_warm[id_x, id_y]
    # Cream/tan/grey river stones with dark crevices ([42,37,32] -> [215,206,192])
    r = np.clip((196.0 + warm * 180.0) * shade, 32, 238)
    g = np.clip((187.0 + warm * 100.0) * shade, 28, 228)
    b = np.clip((172.0 - warm * 90.0) * shade, 24, 212)
    albedo = np.stack([r, g, b], axis=-1).astype(np.uint8)
    normal = _height_to_normal(height, strength=6.5)
    return albedo, normal


@lru_cache(maxsize=4)
def sleeper_pbr(concrete: bool = False, size: int = 256) -> Tuple[np.ndarray, np.ndarray]:
    """Weathered timber or prestressed concrete sleeper albedo + normal map."""
    if concrete:
        n1 = _periodic_fbm(size, base_freq=10, octaves=4, seed=201)
        speck = _periodic_fbm(size, base_freq=32, octaves=2, seed=202)
        base = 166.0 + (n1 - 0.5) * 32.0 + (speck - 0.5) * 20.0
        albedo = np.stack([base + 3, base + 1, base - 4], axis=-1)
        return np.clip(albedo, 90, 220).astype(np.uint8), _height_to_normal(0.5 * n1 + 0.5 * speck, strength=2.4)

    # Anisotropic longitudinal timber grain along X (column axis)
    rng = np.random.default_rng(203)
    coarse = _periodic_fbm(size, base_freq=4, octaves=4, seed=204)
    # Stretch horizontally by sampling a 1D-biased multi-row noise
    streak_src = _periodic_fbm(size, base_freq=16, octaves=3, seed=205)
    streak = cv2.blur(streak_src, (25, 1))
    rings = np.sin((np.linspace(0, 18 * np.pi, size)[:, None] + coarse * 6.0)) * 0.5 + 0.5
    grain = 0.50 * streak + 0.30 * rings + 0.20 * coarse
    # End-weathering darkening near borders
    u = np.linspace(0, 1, size)[None, :]
    end_fade = 0.78 + 0.22 * np.sin(np.pi * u) ** 0.35
    r = (146.0 * (0.62 + 0.45 * grain)) * end_fade
    g = (112.0 * (0.60 + 0.45 * grain)) * end_fade
    b = (78.0 * (0.58 + 0.45 * grain)) * end_fade
    albedo = np.clip(np.stack([r, g, b], axis=-1) + rng.normal(0, 2, (size, size, 3)), 40, 195).astype(np.uint8)
    return albedo, _height_to_normal(grain, strength=3.2)


@lru_cache(maxsize=4)
def walkway_concrete_pbr(size: int = 512) -> Tuple[np.ndarray, np.ndarray]:
    """Brushed light-grey concrete slab albedo + normal map matching SOSDaR24 walkways."""
    n_macro = _periodic_fbm(size, base_freq=4, octaves=4, seed=301)
    n_fine = _periodic_fbm(size, base_freq=24, octaves=3, seed=302)
    h = 0.65 * n_macro + 0.35 * n_fine
    # Subtle expansion-joint seam around tile borders
    border = np.ones((size, size), dtype=np.float32)
    border[:3, :] = 0.68
    border[-3:, :] = 0.68
    border[:, :3] = 0.72
    border[:, -3:] = 0.72
    h *= border
    v = (188.0 + (h - 0.5) * 44.0) * border
    albedo = np.clip(np.stack([v + 4, v + 1, v - 5], axis=-1), 95, 232).astype(np.uint8)
    return albedo, _height_to_normal(h, strength=2.2)


@lru_cache(maxsize=8)
def terrain_grass_pbr(env: str = "dhaka", size: int = 512) -> Tuple[np.ndarray, np.ndarray]:
    """Multi-octave periodic embankment grass/soil texture calibrated to SOSDaR24."""
    n1 = _periodic_fbm(size, base_freq=5, octaves=4, seed=401)
    n2 = _periodic_fbm(size, base_freq=22, octaves=3, seed=402)
    h = 0.65 * n1 + 0.35 * n2
    if env in ("floodplain", "monsoon"):
        # Rich wet Bengal floodplain greens
        r = 72.0 + h * 48.0
        g = 114.0 + h * 58.0
        b = 48.0 + h * 30.0
    else:
        # Warm olive/earth grass matching SOSDaR24 hillsides
        soil_mix = np.clip((n1 - 0.50) * 2.4, 0.0, 1.0)
        r = (92.0 + h * 44.0) * (1 - 0.25 * soil_mix) + 154.0 * (0.25 * soil_mix)
        g = (118.0 + h * 46.0) * (1 - 0.25 * soil_mix) + 132.0 * (0.25 * soil_mix)
        b = 62.0 + h * 28.0
    albedo = np.clip(np.stack([r, g, b], axis=-1), 30, 225).astype(np.uint8)
    return albedo, _height_to_normal(h, strength=3.0)


@lru_cache(maxsize=12)
def building_facade_pbr(variant: int = 0, night: bool = False, size: int = 512) -> Tuple[np.ndarray, np.ndarray]:
    """Architectural multi-story building facade with recessed windows, sills, and plaster/brick."""
    n = _periodic_fbm(size, base_freq=8, octaves=4, seed=500 + variant)
    palettes = [
        np.array([218.0, 212.0, 204.0]),  # bright concrete / plaster (tints cleanly via vertex_colors)
        np.array([204.0, 178.0, 162.0]),  # light terracotta plaster
        np.array([196.0, 202.0, 208.0]),  # urban grey-blue cement
        np.array([214.0, 202.0, 180.0]),  # warm sandstone / stucco
    ]
    base_col = palettes[variant % len(palettes)]
    img = np.clip(base_col[None, None, :] * (0.85 + 0.28 * n[:, :, None]), 40, 235).astype(np.uint8)
    height = 0.72 + 0.18 * n

    # 4 floors x 4 window bays per tile
    floors, bays = 4, 4
    fh, bw = size // floors, size // bays
    rng = np.random.default_rng(550 + variant)
    for fi in range(floors):
        y0 = fi * fh
        # Concrete floor slab ledge
        img[y0:y0 + 8, :] = np.clip(img[y0:y0 + 8, :].astype(np.int32) - 24, 30, 230).astype(np.uint8)
        height[y0:y0 + 8, :] = 0.92
        for bi in range(bays):
            x0 = bi * bw
            wy0, wy1 = y0 + int(fh * 0.22), y0 + int(fh * 0.76)
            wx0, wx1 = x0 + int(bw * 0.20), x0 + int(bw * 0.80)
            # Window frame
            img[wy0 - 3:wy1 + 3, wx0 - 3:wx1 + 3] = [85, 86, 90]
            height[wy0:wy1, wx0:wx1] = 0.18
            if night and rng.random() < 0.65:
                img[wy0:wy1, wx0:wx1] = [255, 214, 128]  # warm lit window
            else:
                # Reflective glass pane gradient
                img[wy0:wy1, wx0:wx1] = [56, 68, 82]
                img[wy0:wy0 + (wy1 - wy0) // 2, wx0:wx1] = [74, 88, 104]
            # Mullion bar
            mx = (wx0 + wx1) // 2
            img[wy0:wy1, mx - 1:mx + 1] = [95, 96, 100]

    return img, _height_to_normal(height, strength=4.0)


@lru_cache(maxsize=4)
def asphalt_pbr(size: int = 512) -> Tuple[np.ndarray, np.ndarray]:
    """Coarse dark asphalt road surface with weathered white lane markings."""
    n1 = _periodic_fbm(size, base_freq=12, octaves=4, seed=601)
    n2 = _periodic_fbm(size, base_freq=40, octaves=2, seed=602)
    h = 0.55 * n1 + 0.45 * n2
    v = 56.0 + h * 34.0
    albedo = np.stack([v, v + 1, v + 3], axis=-1)
    # Subtle dashed white center stripe
    albedo[size // 2 - 6:size // 2 + 6, 30:size // 2 - 20] = [218, 216, 210]
    albedo[size // 2 - 6:size // 2 + 6, size // 2 + 20:size - 30] = [218, 216, 210]
    return np.clip(albedo, 25, 235).astype(np.uint8), _height_to_normal(h, strength=2.8)


@lru_cache(maxsize=4)
def water_pbr(size: int = 512) -> Tuple[np.ndarray, np.ndarray]:
    """River/haor water surface albedo + directional ripple normal map."""
    u = np.linspace(0, 2 * np.pi, size, endpoint=False)[None, :]
    v = np.linspace(0, 2 * np.pi, size, endpoint=False)[:, None]
    wave = (
        0.4 * np.sin(6 * u + 2 * v)
        + 0.3 * np.cos(10 * u - 5 * v)
        + 0.3 * _periodic_fbm(size, base_freq=12, octaves=3, seed=701)
    )
    wave = (wave - wave.min()) / max(1e-6, wave.max() - wave.min())
    r = 58.0 + wave * 24.0
    g = 86.0 + wave * 28.0
    b = 82.0 + wave * 26.0
    albedo = np.clip(np.stack([r, g, b], axis=-1), 30, 145).astype(np.uint8)
    return albedo, _height_to_normal(wave, strength=2.6)


@lru_cache(maxsize=8)
def skydome_texture(weather: str = "clear_day", width: int = 1024, height: int = 512) -> np.ndarray:
    """Equirectangular hemisphere sky texture (row 0 = zenith, row H-1 = horizon)."""
    elev = np.linspace(1.0, 0.0, height, dtype=np.float32)[:, None]  # 1=zenith, 0=horizon
    # Periodic horizontal FBM clouds
    cloud_src = _periodic_fbm(512, base_freq=4, octaves=4, seed=801)
    clouds = cv2.resize(cloud_src, (width, height), interpolation=cv2.INTER_LINEAR)
    cloud_mask = np.clip((clouds - 0.45) * 2.2, 0.0, 1.0) * np.clip(1.0 - elev * 0.4, 0.25, 1.0)

    if weather == "clear_day":
        zen = np.array([138.0, 180.0, 224.0])
        hor = np.array([228.0, 232.0, 236.0])
        c_col = np.array([252.0, 252.0, 254.0])
        sky = hor + (zen - hor) * (elev[:, :, None] ** 0.55)
        out = sky * (1.0 - 0.55 * cloud_mask[:, :, None]) + c_col * (0.55 * cloud_mask[:, :, None])
    elif weather == "overcast_haze":
        zen = np.array([164.0, 176.0, 190.0])
        hor = np.array([212.0, 214.0, 218.0])
        c_col = np.array([224.0, 226.0, 228.0])
        sky = hor + (zen - hor) * (elev[:, :, None] ** 0.65)
        out = sky * (1.0 - 0.35 * cloud_mask[:, :, None]) + c_col * (0.35 * cloud_mask[:, :, None])
    elif weather == "monsoon_rain":
        zen = np.array([76.0, 84.0, 94.0])
        hor = np.array([142.0, 148.0, 156.0])
        c_col = np.array([108.0, 114.0, 122.0])
        sky = hor + (zen - hor) * (elev[:, :, None] ** 0.6)
        out = sky * (1.0 - 0.55 * cloud_mask[:, :, None]) + c_col * (0.55 * cloud_mask[:, :, None])
    elif weather == "winter_fog":
        zen = np.array([192.0, 198.0, 202.0])
        hor = np.array([214.0, 218.0, 220.0])
        out = hor + (zen - hor) * (elev[:, :, None] ** 0.8) + np.zeros((1, width, 1))
    else:  # night
        zen = np.array([10.0, 14.0, 24.0])
        hor = np.array([24.0, 28.0, 40.0])
        out = hor + (zen - hor) * (elev[:, :, None] ** 0.6) + np.zeros((1, width, 1))

    return np.clip(out, 0, 255).astype(np.uint8)
