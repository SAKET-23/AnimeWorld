from pathlib import Path

import pytest
from PIL import Image

from studio import safety
from studio.licence import LicenceError, UnregisteredWeightsError
from studio.safety import classify


def test_classify_requires_registered(tmp_path):
    d = tmp_path / "model"
    d.mkdir()
    (d / "w.safetensors").write_bytes(b"not registered")
    img = tmp_path / "i.png"
    Image.new("RGB", (8, 8)).save(img)
    with pytest.raises(UnregisteredWeightsError):
        classify(img, model_dir=d)


@pytest.mark.weights("safety_classifier")
def test_classify_real_image():
    v = classify(Path("tests/fixtures/images/red_circle_4071.png"))
    assert 0.0 <= v.score <= 1.0 and v.label and v.model_hash.startswith("sha256:")


def _img(tmp_path):
    img = tmp_path / "i.png"
    Image.new("RGB", (8, 8)).save(img)
    return img


def test_default_path_rejects_stray_weight_file(tmp_path, tmp_config, monkeypatch):
    from test_licence import _verified_setup  # pyright: ignore[reportPrivateUsage]

    snap, _ = _verified_setup(tmp_path, tmp_config)
    (snap / "pytorch_model.bin").write_bytes(b"stray")
    monkeypatch.setattr(safety, "ENTRY_ID", "m1")
    with pytest.raises(UnregisteredWeightsError):
        classify(_img(tmp_path))


def test_default_path_not_downloaded(tmp_path, tmp_config):
    tmp_config(
        f'[paths]\nvar_dir = "{tmp_path}"\nlicence_register = "r.toml"\nprices = "p.toml"\n'
        '[router]\nbackend = "replay"\nmodel = "s"\nimage_mode = "path"\n'
        'timeout_s = 1\nmax_turns = 1\nreplay_dir = "r"\n'
    )
    with pytest.raises(LicenceError):
        classify(_img(tmp_path))
