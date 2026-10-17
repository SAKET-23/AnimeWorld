"""Config loading (I§8). Precedence: arg > $STUDIO_CONFIG > <repo>/config/studio.toml."""

import os
import tomllib
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict


def _repo_root() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").is_file():
            return parent
    raise RuntimeError("pyproject.toml not found above config.py")


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class PathsConfig(_Model):
    var_dir: Path
    licence_register: Path
    prices: Path


class RouterConfig(_Model):
    backend: Literal["claude_cli", "replay", "record"]
    model: str
    image_mode: Literal["path", "stream_json"]
    timeout_s: int
    max_turns: int
    replay_dir: Path


class Config(_Model):
    paths: PathsConfig
    router: RouterConfig
    root: Path


def load_config(path: Path | None = None) -> Config:
    root = _repo_root()
    if path is None:
        env = os.environ.get("STUDIO_CONFIG")
        path = Path(env) if env else Path("config/studio.toml")
    path = root / path  # absolute paths are left as-is
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    data["root"] = root
    cfg = Config.model_validate(data)
    for section in (cfg.paths, cfg.router):
        for name, value in section:
            if isinstance(value, Path):
                setattr(section, name, root / value)
    return cfg
