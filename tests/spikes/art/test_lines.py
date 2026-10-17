import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import ImageDraw

from studio.spikes.art.lines import (
    extract_lines,
    shading_blob_ratio,
    silhouette_iou,
    upscale_lines,
)

from .helpers import hatched_figure, outline_figure, outline_of, stroke, white

MASK = np.zeros((100, 100), bool)
MASK[20:80, 30:70] = True
LABELS = np.full((100, 100), 32, np.uint16)  # set/wall everywhere ...
LABELS[MASK] = 16  # ... except the character
TABLE = {16: "char_aiko/skin", 32: "set/wall"}
FAR_LINES = np.zeros((100, 100), bool)
FAR_LINES[2:8, 2:8] = True  # far from the silhouette
TWO_PX_LINE = np.zeros((120, 120), bool)
TWO_PX_LINE[59:61, 10:110] = True


def test_extract_removes_specks():
    img = white(100, 100)
    stroke(img, 6)
    ImageDraw.Draw(img).rectangle((5, 5, 7, 7), fill=0)  # 9 px speck, below the 12 px floor
    out = extract_lines(img)
    assert not out[5:8, 5:8].any()
    # Sauvola moves stroke edges by a pixel or so: assert survival within a tolerance, not a count.
    assert 0.6 * 6 * 100 <= out.sum() <= 1.4 * 6 * 100
    assert out[47:53, 10:90].mean() > 0.8


def test_iou_identical():
    assert silhouette_iou(outline_of(MASK), LABELS, TABLE) >= 0.98


def test_iou_disjoint():
    assert silhouette_iou(FAR_LINES, LABELS, TABLE) == 0.0


def test_upscale_keeps_strokes():
    up = upscale_lines(TWO_PX_LINE, (240, 240))
    assert up.shape == (240, 240)
    assert cv2.connectedComponents(up.astype(np.uint8))[0] - 1 == 1  # minus background


def test_blob_ratio_outline():
    assert shading_blob_ratio(outline_figure()) < 0.05


def test_blob_ratio_hatched():
    assert shading_blob_ratio(hatched_figure()) > 0.5


def test_blob_ratio_no_lines():
    empty: NDArray[np.bool_] = np.zeros((10, 10), bool)
    assert shading_blob_ratio(empty) == 0.0
