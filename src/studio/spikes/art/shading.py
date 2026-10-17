"""Cel shadow mask from camera-space normals, and a deterministic 600 dpi screentone (SD-01-05)."""

from collections.abc import Collection
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from studio.contracts.v0 import Vec3

SHADOW_RGB = (0x8C, 0x82, 0xA0)
CORE_RGB = (0x6E, 0x64, 0x88)
# ADR-08: manga is monochrome, so its shadows are greys of the same luma.
MANGA_SHADOW_RGB = (0x88, 0x88, 0x88)
MANGA_CORE_RGB = (0x6B, 0x6B, 0x6B)
CORE_NDL = -0.4
DOT_AREA = 0.30
CORE_DOT_AREA = 0.50


def shade(
    normal_cam: NDArray[np.float32],
    light_cam: Vec3,
    label_map: NDArray[np.uint16],
    shade_ids: Collection[int],
    steps: Literal[1, 2] = 1,
) -> NDArray[np.uint8]:
    """(h, w) uint8: 1 = shadow, 2 = core shadow; only inside labels in shade_ids.

    light_cam points toward the light, in camera space.
    """
    light = np.asarray(light_cam, dtype=np.float32)
    light /= np.linalg.norm(light)
    ndl = normal_cam @ light
    mask = np.zeros(ndl.shape, np.uint8)
    mask[ndl < 0] = 1
    if steps == 2:
        mask[ndl < CORE_NDL] = 2
    mask[~np.isin(label_map, list(shade_ids))] = 0
    return mask


def shadows_layer(
    mask: NDArray[np.uint8], target: Literal["manga", "webtoon"] = "webtoon"
) -> NDArray[np.uint8]:
    """(h, w, 4) RGBA Shadows layer: fully opaque colour inside the mask, transparent elsewhere."""
    shadow, core = (
        (MANGA_SHADOW_RGB, MANGA_CORE_RGB) if target == "manga" else (SHADOW_RGB, CORE_RGB)
    )
    out = np.zeros((*mask.shape, 4), np.uint8)
    out[mask == 1] = (*shadow, 255)
    out[mask == 2] = (*core, 255)
    return out


def screentone(
    mask: NDArray[np.uint8], dpi: int = 600, lpi: float = 60.0, angle_deg: float = 45.0
) -> NDArray[np.uint8]:
    """(h, w, 4) black dot screen gated by mask (1 -> 30 % dots, 2 -> 50 %), at the mask's own resolution."""
    h, w = mask.shape
    pitch = dpi / lpi
    a = np.radians(angle_deg)
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float64) + 0.5
    u = xs * np.cos(a) + ys * np.sin(a)
    v = ys * np.cos(a) - xs * np.sin(a)
    d2 = (np.mod(u, pitch) - pitch / 2) ** 2 + (np.mod(v, pitch) - pitch / 2) ** 2
    r2 = np.where(mask == 2, CORE_DOT_AREA, DOT_AREA) * pitch**2 / np.pi
    out = np.zeros((h, w, 4), np.uint8)
    out[(d2 <= r2) & (mask > 0), 3] = 255
    return out
