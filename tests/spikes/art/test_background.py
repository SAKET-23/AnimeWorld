import numpy as np
from PIL import Image

from studio.spikes.art.background import make_background


def _gradient() -> Image.Image:
    row = np.linspace(0, 255, 256).astype(np.uint8)
    return Image.fromarray(np.tile(row, (32, 1)), "L")


def test_background_size_and_opaque():
    a = make_background(Image.new("L", (160, 120), 128), "manga")
    assert a.shape == (120, 160, 4) and (a[..., 3] == 255).all()


def test_manga_has_at_most_four_grey_levels():
    a = make_background(_gradient(), "manga")
    assert (a[..., 0] == a[..., 1]).all() and (a[..., 1] == a[..., 2]).all()
    assert len(np.unique(a[..., 0])) == 4


def test_webtoon_has_at_most_six_tones_tinted_by_grey():
    a = make_background(_gradient(), "webtoon")
    assert len(np.unique(a.reshape(-1, 4), axis=0)) == 6
    assert (a[..., 3] == 255).all()
    assert not (a[..., 0] == a[..., 2]).all()  # tinted, not neutral grey


def test_background_is_deterministic():
    g = _gradient()
    assert make_background(g, "webtoon").tobytes() == make_background(g, "webtoon").tobytes()
