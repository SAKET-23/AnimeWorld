import subprocess
import sys
from pathlib import Path

CONFTEST = (Path(__file__).parent / "conftest.py").read_text(encoding="utf-8")


def test_markers_registered():
    # subprocess in the repo root: pytester's temp dir has no pyproject.toml
    out = subprocess.run(
        [sys.executable, "-m", "pytest", "--markers"],
        capture_output=True,
        check=False,
        text=True,
        encoding="utf-8",
    ).stdout
    for m in ("weights", "blender", "max", "manual"):
        assert f"@pytest.mark.{m}" in out


def test_max_skipped_by_default(pytester):
    pytester.makeconftest(CONFTEST)
    pytester.makepyprojecttoml(MARKERS)
    pytester.makepyfile("import pytest\n@pytest.mark.max\ndef test_m(): assert True")
    pytester.runpytest().assert_outcomes(skipped=1)
    pytester.runpytest("--run-max").assert_outcomes(passed=1)


def test_blender_autoskip(pytester, monkeypatch):
    monkeypatch.setenv("PATH", "/nonexistent")
    pytester.makeconftest(CONFTEST)
    pytester.makepyprojecttoml(MARKERS)
    pytester.makepyfile("import pytest\n@pytest.mark.blender\ndef test_b(): assert True")
    pytester.runpytest_subprocess().assert_outcomes(skipped=1)


MARKERS = """
[tool.pytest.ini_options]
addopts = "--strict-markers"
markers = ["weights", "blender", "max", "manual"]
"""
