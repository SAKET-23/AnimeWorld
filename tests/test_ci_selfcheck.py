import subprocess
import sys
from pathlib import Path

import pytest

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


WEIGHTS_TEST = "import pytest\n@pytest.mark.weights('x')\ndef test_w(): assert True"


def _weights_run(pytester, tmp_path, tmp_config, record: str | None):
    from test_licence import var_dir_toml  # pyright: ignore[reportPrivateUsage]

    tmp_config(var_dir_toml(tmp_path))
    if record is not None:
        (tmp_path / "cache").mkdir()
        (tmp_path / "cache" / "downloaded.json").write_text(record, encoding="utf-8")
    pytester.makeconftest(CONFTEST)
    pytester.makepyprojecttoml(MARKERS)
    pytester.makepyfile(WEIGHTS_TEST)
    return pytester.runpytest("-rs")  # cwd is pytester's dir, which has no var/


def test_weights_hook_reads_config_var_dir(pytester, tmp_path, tmp_config):
    _weights_run(pytester, tmp_path, tmp_config, '{"x": {"root": "/r"}}').assert_outcomes(passed=1)


def test_weights_hook_skips_on_missing_record(pytester, tmp_path, tmp_config):
    r = _weights_run(pytester, tmp_path, tmp_config, None)
    r.assert_outcomes(skipped=1)
    r.stdout.fnmatch_lines(["*downloaded.json missing*"])


@pytest.mark.parametrize("record", ["{not json", "[1, 2]"])
def test_weights_hook_treats_corrupt_record_as_missing(pytester, tmp_path, tmp_config, record):
    r = _weights_run(pytester, tmp_path, tmp_config, record)
    r.assert_outcomes(skipped=1)
    r.stdout.fnmatch_lines(["*downloaded.json*treated as missing*"])
