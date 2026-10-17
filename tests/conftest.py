import json
import os
import shutil
from pathlib import Path

import pytest

pytest_plugins = ["pytester"]

DOWNLOADED = Path("var/cache/downloaded.json")


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption("--run-max", action="store_true", help="run tests marked max")
    parser.addoption("--run-manual", action="store_true", help="run tests marked manual")


def pytest_configure(config: pytest.Config) -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"  # C11: the only download path is studio.licence fetch


def _downloaded_ids() -> set[str] | None:
    if not DOWNLOADED.exists():
        return None
    return set(json.loads(DOWNLOADED.read_text(encoding="utf-8")))


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    for item in items:
        if "max" in item.keywords and not config.getoption("--run-max"):
            item.add_marker(pytest.mark.skip(reason="needs --run-max"))
        if "manual" in item.keywords and not config.getoption("--run-manual"):
            item.add_marker(pytest.mark.skip(reason="needs --run-manual"))
        if "blender" in item.keywords and shutil.which("blender") is None:
            item.add_marker(pytest.mark.skip(reason="blender not on PATH"))
        marker = item.get_closest_marker("weights")
        if marker is not None:
            # presence check only; hash verification happens when the test loads the weights
            ids = _downloaded_ids()
            if ids is None:
                reason = f"{DOWNLOADED} missing"
            elif marker.args and marker.args[0] not in ids:
                reason = f"weights {marker.args[0]!r} not downloaded"
            else:
                continue
            item.add_marker(pytest.mark.skip(reason=reason))


@pytest.fixture
def tmp_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Write TOML text to a temp file and point STUDIO_CONFIG at it."""

    def write(text: str) -> Path:
        p = tmp_path / "studio.toml"
        p.write_text(text, encoding="utf-8")
        monkeypatch.setenv("STUDIO_CONFIG", str(p))
        return p

    return write
