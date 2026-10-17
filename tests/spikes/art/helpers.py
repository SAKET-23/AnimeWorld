"""Shared test helpers for the art spike (Task 5). Later tasks import these; do not edit per task."""

import ast
import hashlib
import importlib
import importlib.util
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw
from scipy import ndimage

from studio.config import Config, load_config
from studio.spikes.art.data import COCO18, GEN_BUCKETS
from studio.spikes.art.staging import PlaceCharacter, RenderPasses, StageScript

__all__ = ["COCO18", "GEN_BUCKETS"]  # defined once in studio.spikes.art.data (ruling D6)

_PER_TARGET = ("depth", "normal", "partmask", "grey")
# I§7 layout/ files, plus the per-target renders of depth, normal, partmask and grey.
LAYOUT_FILES: tuple[str, ...] = (
    "depth.png",
    "normal.png",
    "pose.json",
    "pose.png",
    "outline.png",
    "grey.png",
    "partmask.png",
    "partmask_labels.json",
    "camera.json",
    "scene.json",
    *(f"{n}@{t}.png" for n in _PER_TARGET for t in ("out_webtoon", "out_manga")),
)


def make_cfg(tmp_path: Path) -> Config:
    """load_config() with paths.var_dir = tmp_path/"var"; register and prices stay absolute."""
    cfg = load_config()
    return cfg.model_copy(
        update={"paths": cfg.paths.model_copy(update={"var_dir": tmp_path / "var"})}
    )


def place(script: StageScript, cid: str) -> PlaceCharacter:
    """The PlaceCharacter command for character id `cid` (StopIteration if absent)."""
    return next(
        c for c in script.commands if isinstance(c, PlaceCharacter) and c.character_id == cid
    )


def rp(script: StageScript) -> RenderPasses:
    """The script's RenderPasses command."""
    return next(c for c in script.commands if isinstance(c, RenderPasses))


def make_layers(order: Sequence[str], size: tuple[int, int]) -> list[Any]:
    """PsdLayer list in `order`, size = (w, h); RGBA uint8 (h, w, 4), one distinct alpha per layer
    (20 + 10*i, solid red); "Text JA" hidden, "Shadows" multiply. Needs studio.spikes.art.psd."""
    psd = importlib.import_module("studio.spikes.art.psd")
    w, h = size
    out: list[Any] = []
    for i, name in enumerate(order):
        rgba = np.zeros((h, w, 4), np.uint8)
        rgba[..., 0] = 255
        rgba[..., 3] = 20 + 10 * i
        out.append(
            psd.PsdLayer(
                name,
                rgba,
                blend="multiply" if name == "Shadows" else "normal",
                visible=name != "Text JA",
            )
        )
    return out


def alpha_sha(layer: Any) -> str:
    """Hex sha256 of a PsdLayer's alpha channel (layer.rgba[..., 3])."""
    return hashlib.sha256(np.ascontiguousarray(layer.rgba[..., 3]).tobytes()).hexdigest()


def white(w: int, h: int) -> Image.Image:
    """White 'L' image of size w x h."""
    return Image.new("L", (w, h), 255)


def blob(img: Image.Image, n: int) -> Image.Image:
    """Draws (in place, returns img) a black filled disc of diameter n px at the centre of 'L' img."""
    cx, cy = img.width // 2, img.height // 2
    ImageDraw.Draw(img).ellipse((cx - n // 2, cy - n // 2, cx + n // 2, cy + n // 2), fill=0)
    return img


def stroke(img: Image.Image, n: int) -> Image.Image:
    """Draws (in place, returns img) a black horizontal line n px thick across the middle of 'L' img."""
    y = img.height // 2 - n // 2
    ImageDraw.Draw(img).rectangle((0, y, img.width - 1, y + n - 1), fill=0)
    return img


def outline_of(mask: NDArray[np.bool_]) -> NDArray[np.bool_]:
    """1-px inner outline of a 2-D bool mask (mask minus its 4-connected erosion); bool, same shape."""
    return mask & ~np.asarray(ndimage.binary_erosion(mask), dtype=bool)


def _figure_mask() -> NDArray[np.bool_]:
    img = Image.new("L", (1024, 1024), 0)
    d = ImageDraw.Draw(img)
    d.ellipse((442, 180, 582, 320), fill=255)  # head
    d.rectangle((432, 330, 592, 640), fill=255)  # torso
    d.rectangle((432, 640, 502, 900), fill=255)  # legs
    d.rectangle((522, 640, 592, 900), fill=255)
    d.rectangle((352, 340, 422, 600), fill=255)  # arms
    d.rectangle((602, 340, 672, 600), fill=255)
    return np.asarray(img) > 0


def outline_figure() -> NDArray[np.bool_]:
    """(1024, 1024) bool: a figure drawn as a closed 2-px outline, interior empty."""
    m = _figure_mask()
    return m & ~np.asarray(ndimage.binary_erosion(m, iterations=2), dtype=bool)


def hatched_figure() -> NDArray[np.bool_]:
    """(1024, 1024) bool: the same figure with its interior filled solid (every part > 9 px wide)."""
    return _figure_mask()


def sphere_normals(n: int) -> NDArray[np.float32]:
    """(n, n, 3) float32 camera-space unit normals of a sphere facing +Z; outside it (0, 0, 1)."""
    c = (np.arange(n, dtype=np.float32) + 0.5) / n * 2 - 1
    x, y = np.meshgrid(c, -c)
    r2 = x * x + y * y
    z = np.sqrt(np.clip(1 - r2, 0, None))
    out = np.stack([x, y, z], axis=-1).astype(np.float32)
    out[r2 > 1] = (0, 0, 1)
    return out


def sphere_mask(n: int) -> NDArray[np.bool_]:
    """(n, n) bool: the disc covered by sphere_normals(n)."""
    c = (np.arange(n, dtype=np.float32) + 0.5) / n * 2 - 1
    x, y = np.meshgrid(c, c)
    return (x * x + y * y) <= 1


def bbox_within(layer: Any, box: tuple[int, int, int, int], slack: float) -> bool:
    """True if the bbox of layer.rgba pixels with alpha > 0 lies inside box (x0, y0, x1, y1 px)
    grown by slack x box width/height on each side; False for an empty layer."""
    ys, xs = np.nonzero(layer.rgba[..., 3])
    if xs.size == 0:
        return False
    x0, y0, x1, y1 = box
    dx, dy = slack * (x1 - x0), slack * (y1 - y0)
    return bool(
        xs.min() >= x0 - dx and xs.max() <= x1 + dx and ys.min() >= y0 - dy and ys.max() <= y1 + dy
    )


def imports_of(*modules: str) -> set[str]:
    """Transitive set of top-level import names (e.g. {"numpy", "studio"}) of the given dotted
    modules; follows imports that resolve inside the `studio` package only."""
    seen: set[str] = set()
    tops: set[str] = set()
    todo = list(modules)
    while todo:
        mod = todo.pop()
        if mod in seen:
            continue
        seen.add(mod)
        try:
            spec = importlib.util.find_spec(mod)
        except ModuleNotFoundError:  # "pkg.mod.name" from a from-import of a non-module
            continue
        if spec is None or spec.origin is None or not spec.origin.endswith(".py"):
            continue
        for node in ast.walk(ast.parse(Path(spec.origin).read_text(encoding="utf-8"))):
            names: list[str] = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names = [node.module] + [f"{node.module}.{a.name}" for a in node.names]
            for name in names:
                tops.add(name.split(".")[0])
                if name.split(".")[0] == "studio":
                    todo.append(name)
    return tops
