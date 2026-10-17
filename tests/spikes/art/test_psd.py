import dataclasses
import hashlib
import time
from pathlib import Path

import numpy as np
import pytest
from psd_tools import PSDImage
from psd_tools.constants import BlendMode

from studio.psdcheck import LayerSpec, PsdLayerMismatch, verify_layers
from studio.spikes.art.psd import (
    LAYER_ORDER_MANGA,
    LAYER_ORDER_WEBTOON,
    expected_specs,
    read_back,
    write_psd,
)

from .helpers import alpha_sha, make_layers

SIZE = (200, 140)


def test_roundtrip_manga(tmp_path: Path):
    layers = make_layers(LAYER_ORDER_MANGA, SIZE)
    p = tmp_path / "m.psd"
    write_psd(p, layers, SIZE, 600)
    rb = read_back(p)
    assert [r[0] for r in rb] == list(LAYER_ORDER_MANGA)
    assert {r[0]: r[1] for r in rb}["Shadows"] == "multiply"
    assert {r[0]: r[2] for r in rb}["Text JA"] is False
    assert [r[3] for r in rb] == [alpha_sha(layer) for layer in layers]
    # Review Focus #5: flags survive in the file itself, not just in read_back
    psd = PSDImage.open(p)
    by_name = {layer.name: layer for layer in psd}
    assert by_name["Shadows"].blend_mode == BlendMode.MULTIPLY
    assert by_name["Text JA"].visible is False and by_name["Text EN"].visible is True


def test_roundtrip_webtoon(tmp_path: Path):
    p = tmp_path / "w.psd"
    write_psd(p, make_layers(LAYER_ORDER_WEBTOON, SIZE), SIZE, 72)
    names = [r[0] for r in read_back(p)]
    assert len(names) == 8 and "Screentone" not in names


def test_empty_layers_written(tmp_path: Path):
    layers = [
        dataclasses.replace(layer, rgba=np.zeros_like(layer.rgba))
        if layer.name in ("Highlights", "Light FX")
        else layer
        for layer in make_layers(LAYER_ORDER_MANGA, SIZE)
    ]
    p = tmp_path / "e.psd"
    write_psd(p, layers, SIZE, 600)
    zero = hashlib.sha256(np.zeros((140, 200), np.uint8).tobytes()).hexdigest()
    got = {r[0]: r[3] for r in read_back(p)}
    assert got["Highlights"] == zero and got["Light FX"] == zero
    verify_layers(p, expected_specs(LAYER_ORDER_MANGA, SIZE))  # empty layers keep full bbox


def test_bad_order_raises(tmp_path: Path):
    layers = make_layers(LAYER_ORDER_MANGA, SIZE)[::-1]
    with pytest.raises(ValueError):
        write_psd(tmp_path / "b.psd", layers, SIZE, 72)


def test_verify_layers_shared_checker(tmp_path: Path):
    p = tmp_path / "m.psd"
    write_psd(p, make_layers(LAYER_ORDER_MANGA, SIZE), SIZE, 600)
    specs = expected_specs(LAYER_ORDER_MANGA, SIZE)
    verify_layers(p, specs)
    with pytest.raises(PsdLayerMismatch):
        verify_layers(p, list(reversed(specs)))
    bad = [LayerSpec(s.name, True, s.width, s.height) if s.name == "Text JA" else s for s in specs]
    with pytest.raises(PsdLayerMismatch):
        verify_layers(p, bad)


def test_dpi(tmp_path: Path):
    p = tmp_path / "d.psd"
    write_psd(p, make_layers(LAYER_ORDER_MANGA, SIZE), SIZE, 600)
    assert PSDImage.open(p).image_resources.get_data(1005).horizontal == 600


def test_manga_psd_size_budget(tmp_path: Path):
    big = (2835, 2008)
    p = tmp_path / "big.psd"
    write_psd(p, make_layers(LAYER_ORDER_MANGA, big), big, 600)
    assert p.stat().st_size < 200_000_000


@pytest.mark.manual
def test_manga_psd_write_time(tmp_path: Path):
    big = (2835, 2008)
    layers = make_layers(LAYER_ORDER_MANGA, big)
    t0 = time.time()
    write_psd(tmp_path / "big.psd", layers, big, 600)
    assert time.time() - t0 < 60


def test_read_back_layer_without_pixels_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from psd_tools.api.layers import PixelLayer

    p = tmp_path / "w.psd"
    write_psd(p, make_layers(LAYER_ORDER_WEBTOON, SIZE), SIZE, 72)
    monkeypatch.setattr(PixelLayer, "topil", lambda self, *a, **k: None)
    with pytest.raises(ValueError, match="no pixels"):
        read_back(p)
