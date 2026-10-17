from pathlib import Path

import pytest
from pydantic import ValidationError

from studio.config import load_config

DEFAULT_TOML = (Path(__file__).parent.parent / "config" / "studio.toml").read_text(encoding="utf-8")


def test_load_default(monkeypatch):
    monkeypatch.delenv("STUDIO_CONFIG", raising=False)
    cfg = load_config()
    assert cfg.router.backend == "claude_cli"
    assert cfg.paths.var_dir.is_absolute() and cfg.paths.var_dir == cfg.root / "var"


def test_env_override(monkeypatch):
    monkeypatch.setenv("STUDIO_CONFIG", "tests/fixtures/config/ci.toml")
    cfg = load_config()
    assert cfg.router.backend == "replay"
    assert cfg.router.replay_dir == cfg.root / "tests/fixtures/replay"


def test_unknown_key_rejected(tmp_config):
    with pytest.raises(ValidationError):
        load_config(tmp_config(DEFAULT_TOML + "\nbogus = 1\n"))  # appended under [router]


def test_bad_backend_rejected(tmp_config):
    with pytest.raises(ValidationError):
        load_config(tmp_config(DEFAULT_TOML.replace('"claude_cli"', '"openai"')))
