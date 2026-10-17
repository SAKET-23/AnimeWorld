import os
import re
import subprocess
import sys
from pathlib import Path


def test_spike_imports():
    import cv2  # noqa: F401
    import diffusers
    import psd_tools  # noqa: F401
    import skimage  # noqa: F401
    from packaging.version import Version

    assert Version(diffusers.__version__) >= Version("0.32")


def test_no_cuda_apis():
    bad = [
        f
        for f in Path("src/studio/spikes/art").rglob("*.py")
        if re.search(r"cuda|xformers|bitsandbytes", f.read_text())
    ]
    assert bad == []


def test_device_sets_env_before_torch():
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in {"HF_HUB_OFFLINE", "PYTORCH_ENABLE_MPS_FALLBACK"}
    }
    env["HF_HUB_OFFLINE"] = "0"  # forced back to offline: licence.fetch is the only download path
    code = (
        "import os, sys; import studio.spikes.art.device as d;"
        "assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] == '1';"
        "assert os.environ['HF_HUB_OFFLINE'] == '1';"
        "assert 'torch' not in sys.modules;"
        "assert d.device() in {'mps', 'cpu'}"
    )
    r = subprocess.run(
        [sys.executable, "-c", code], check=False, env=env, capture_output=True, text=True
    )
    assert r.returncode == 0, r.stderr
