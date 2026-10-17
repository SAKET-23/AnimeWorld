"""Background pass: light posterise of the grey render (4 greys for manga, 6 tinted tones for webtoon)."""

from typing import Literal

import numpy as np
from numpy.typing import NDArray
from PIL import Image

_LEVELS = {"manga": 4, "webtoon": 6}
_TINT = np.array([1.0, 0.96, 0.9])  # warm tint for webtoon tones


def make_background(
    grey_out: Image.Image, target: Literal["manga", "webtoon"]
) -> NDArray[np.uint8]:
    n = _LEVELS[target]
    grey = np.asarray(grey_out.convert("L"))
    idx = np.digitize(grey, np.linspace(0, 256, n + 1)[1:-1])
    tone = (idx * (255 / (n - 1)))[..., None]
    rgb = tone * (_TINT if target == "webtoon" else 1.0)
    out = np.empty((*grey.shape, 4), np.uint8)
    out[..., :3] = np.round(np.broadcast_to(rgb, (*grey.shape, 3))).astype(np.uint8)
    out[..., 3] = 255
    return out
