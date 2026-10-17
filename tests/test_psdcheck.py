from pathlib import Path

import pytest
from PIL import Image
from psd_tools import PSDImage
from psd_tools.api.layers import PixelLayer

from studio.psdcheck import LayerSpec, PsdLayerMismatch, verify_layers


def S(name: str, visible: bool = True) -> LayerSpec:
    return LayerSpec(name, visible, 64, 64)


def make_psd(tmp_path: Path, specs: list[LayerSpec]) -> Path:
    psd = PSDImage.new("RGB", (64, 64))
    for s in specs:
        layer = PixelLayer.frompil(
            Image.new("RGBA", (s.width, s.height), (255, 0, 0, 255)), psd, "x"
        )
        layer.name = s.name  # setter writes the unicode name block; frompil(name=) would fail on JA
        layer.visible = s.visible
        psd.append(layer)
    path = tmp_path / "t.psd"
    psd.save(path)
    return path


def test_roundtrip_ok(tmp_path):
    specs = [S("Lines"), S("Flats"), S("Text EN"), S("Text JA", False)]
    verify_layers(make_psd(tmp_path, specs), specs)


def test_non_ascii_name_ok(tmp_path):
    specs = [S("テキスト 日本語", False)]
    verify_layers(make_psd(tmp_path, specs), specs)


def test_wrong_order_raises(tmp_path):
    with pytest.raises(PsdLayerMismatch):
        verify_layers(make_psd(tmp_path, [S("Flats"), S("Lines")]), [S("Lines"), S("Flats")])


def test_reversed_list_raises(tmp_path):
    specs = [S("Lines"), S("Flats")]
    with pytest.raises(PsdLayerMismatch):
        verify_layers(make_psd(tmp_path, specs), list(reversed(specs)))


def test_missing_layer_raises(tmp_path):
    with pytest.raises(PsdLayerMismatch):
        verify_layers(make_psd(tmp_path, [S("Lines")]), [S("Lines"), S("Flats")])


def test_hidden_ja_visibility_mismatch_raises(tmp_path):
    with pytest.raises(PsdLayerMismatch) as e:
        verify_layers(make_psd(tmp_path, [S("Text JA")]), [S("Text JA", False)])
    assert "Text JA" in str(e.value)


def test_size_mismatch_raises(tmp_path):
    with pytest.raises(PsdLayerMismatch):
        verify_layers(make_psd(tmp_path, [S("Lines")]), [LayerSpec("Lines", True, 128, 128)])


def test_actual_size_mismatch_raises(tmp_path):
    path = make_psd(tmp_path, [LayerSpec("Lines", True, 32, 32)])
    with pytest.raises(PsdLayerMismatch):
        verify_layers(path, [S("Lines")])
