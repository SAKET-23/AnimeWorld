# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false, reportMissingTypeStubs=false
"""Line extraction, upscale, silhouette IoU and shading detector (SD-01-07). No torch here."""

from collections.abc import Mapping

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image
from skimage.filters import threshold_sauvola

_MIN_COMPONENT_PX = 12


def _disc(r: int) -> NDArray[np.uint8]:
    return np.asarray(
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)), np.uint8
    )


def extract_lines(img: Image.Image) -> NDArray[np.bool_]:
    """Greyscale -> Sauvola (window 25) -> drop connected components under 12 px."""
    grey = np.asarray(img.convert("L"))
    ink = grey < threshold_sauvola(grey, window_size=25)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    keep = stats[:, cv2.CC_STAT_AREA] >= _MIN_COMPONENT_PX
    keep[0] = False  # background
    return keep[labels]


def upscale_lines(lines: NDArray[np.bool_], size: tuple[int, int]) -> NDArray[np.bool_]:
    """Lanczos resize to size = (w, h), Gaussian sigma 0.6, threshold at 50 %."""
    f = cv2.resize(lines.astype(np.float32), size, interpolation=cv2.INTER_LANCZOS4)
    return cv2.GaussianBlur(f, (0, 0), 0.6) >= 0.5


def silhouette_iou(
    lines: NDArray[np.bool_], labels: NDArray[np.uint16], table: Mapping[int, str]
) -> float:
    """IoU between the region enclosed by `lines` and the non-set 3D labels; 0.0 if both empty."""
    closed = cv2.morphologyEx(lines.astype(np.uint8), cv2.MORPH_CLOSE, _disc(2)) > 0
    _, regions = cv2.connectedComponents((~closed).astype(np.uint8), connectivity=4)
    border = np.unique(np.concatenate([regions[0], regions[-1], regions[:, 0], regions[:, -1]]))
    sil = ~np.isin(regions, border[border > 0])  # line pixels (label 0) count as inside
    set_ids = [i for i, name in table.items() if name.startswith("set/")]
    ref = (labels != 0) & ~np.isin(labels, set_ids)
    union = int((sil | ref).sum())
    return float((sil & ref).sum()) / union if union else 0.0


def shading_blob_ratio(lines: NDArray[np.bool_]) -> float:
    """Share of line pixels thicker than 9 px (opening with a r=4 disc); 0.0 with no lines."""
    total = int(lines.sum())
    if total == 0:
        return 0.0
    opened = cv2.morphologyEx(lines.astype(np.uint8), cv2.MORPH_OPEN, _disc(4))
    return float(opened.sum()) / total
