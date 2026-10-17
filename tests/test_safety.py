from pathlib import Path

import pytest
from PIL import Image

from studio.licence import UnregisteredWeightsError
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
