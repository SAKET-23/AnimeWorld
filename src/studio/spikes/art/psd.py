# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false, reportMissingTypeStubs=false
"""Layered PSD writer and read-back for the art spike (SD-01-06)."""

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from PIL import Image
from psd_tools import PSDImage
from psd_tools.api.layers import PixelLayer
from psd_tools.constants import BlendMode, Resource
from psd_tools.psd.image_resources import ImageResource, ResoulutionInfo

from studio.psdcheck import LayerSpec

LAYER_ORDER_MANGA: tuple[str, ...] = (
    "Text JA", "Text EN", "Lines", "Light FX", "Highlights", "Screentone", "Shadows", "Flats", "Background",
)  # fmt: skip
LAYER_ORDER_WEBTOON: tuple[str, ...] = tuple(n for n in LAYER_ORDER_MANGA if n != "Screentone")


@dataclass(frozen=True)
class PsdLayer:
    name: str
    rgba: NDArray[np.uint8]
    blend: Literal["normal", "multiply"] = "normal"
    visible: bool = True


def expected_specs(order: Sequence[str], size: tuple[int, int]) -> list[LayerSpec]:
    """Specs for verify_layers, bottom-to-top (C7). Text JA hidden, the rest visible."""
    return [LayerSpec(n, n != "Text JA", *size) for n in reversed(order)]


def write_psd(path: Path, layers: Sequence[PsdLayer], size: tuple[int, int], dpi: int) -> None:
    """Write `layers` (top to bottom) as an 8-bit RGB PSD with per-layer alpha; no resampling."""
    names = tuple(layer.name for layer in layers)
    if names not in (LAYER_ORDER_MANGA, LAYER_ORDER_WEBTOON):
        raise ValueError(f"layer names/order must match the manga or webtoon order, got {names}")
    # "RGBA" doc mode: with "RGB", psd-tools stores layer alpha as a pixel mask, not layer transparency
    psd = PSDImage.new("RGBA", size)
    for layer in reversed(layers):  # psd-tools appends bottom-to-top
        # C31: every layer name is ASCII, including "Text JA", so no unicode-name handling is needed.
        pl = PixelLayer.frompil(Image.fromarray(layer.rgba, "RGBA"), psd, layer.name, 0, 0)
        pl.visible = layer.visible
        if layer.blend == "multiply":
            pl.blend_mode = BlendMode.MULTIPLY
        psd.append(pl)
    # units 1 = pixels per inch / inches
    psd.image_resources[Resource.RESOLUTION_INFO] = ImageResource(
        key=Resource.RESOLUTION_INFO,
        data=ResoulutionInfo(dpi, 1, 1, dpi, 1, 1),  # pyright: ignore[reportArgumentType]
    )
    psd.save(path)


def read_back(path: Path) -> list[tuple[str, str, bool, str]]:
    """(name, blend, visible, sha256 of full-canvas alpha) per layer, top to bottom."""
    psd = PSDImage.open(path)
    out: list[tuple[str, str, bool, str]] = []
    for layer in reversed(list(psd)):
        img = layer.topil()
        if img is None:
            raise ValueError(f"{path}: layer {layer.name!r} has no pixels")
        alpha = np.asarray(img.convert("RGBA"))[..., 3]
        blend = "multiply" if layer.blend_mode == BlendMode.MULTIPLY else "normal"
        out.append(
            (
                layer.name,
                blend,
                layer.visible,
                hashlib.sha256(np.ascontiguousarray(alpha).tobytes()).hexdigest(),
            )
        )
    return out
