"""Licence register (I§3, I§10.4): refuse any weights not registered and signed off."""

import hashlib
import json
import os
import re
import tempfile
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Literal, cast

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from studio.config import load_config

WEIGHT_SUFFIXES = frozenset(
    [
        ".safetensors",
        ".bin",
        ".pt",
        ".pth",
        ".ckpt",
        ".gguf",
        ".onnx",
        ".npz",
        ".ttf",
        ".otf",
        ".blend",
        ".obj",
        ".fbx",
        ".pkl",
        ".pickle",
        ".msgpack",
        ".h5",
    ]
)
_CHUNK = 8 * 1024 * 1024
_HEX64 = re.compile(r"^[0-9a-f]{64}$")


class LicenceError(Exception): ...


class UnregisteredWeightsError(LicenceError): ...  # hash not in register


class NotSignedOffError(LicenceError): ...  # hash registered, signoff missing


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


def _safe_relative(value: str) -> str:
    parts = value.replace("\\", "/").split("/")
    if (
        not value
        or "\\" in value
        or PurePosixPath(value).is_absolute()
        or PureWindowsPath(value).anchor
        or ".." in parts
    ):
        raise ValueError(f"{value!r} must be a relative path without '..' or backslashes")
    return value


class RegisteredFile(_Model):
    name: str
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    _name = field_validator("name")(_safe_relative)


class SignOff(_Model):
    by: str
    date: date


class LicenceEntry(_Model):
    id: str = Field(pattern=r"^[a-z0-9_]+$")
    kind: Literal["model", "adapter", "embedder", "classifier", "asset", "font", "service"]
    name: str
    source_url: str
    licence: str
    licence_url: str | None = None
    commercial_use: bool
    training_data_provenance: str
    notes: str = ""
    files: list[RegisteredFile]
    signoff: SignOff | None = None
    source: str | None = None  # "repo:<path relative to repo_root()>" for committed files
    revision: str | None = None  # pinned Hugging Face revision

    @field_validator("source")
    @classmethod
    def _source(cls, v: str | None) -> str | None:
        if v is not None:
            if not v.startswith("repo:"):
                raise ValueError("source must be 'repo:<path relative to the repo root>'")
            _safe_relative(v.removeprefix("repo:"))
        return v

    @model_validator(mode="after")
    def _check(self) -> "LicenceEntry":
        if self.kind == "service" and self.files:
            raise ValueError("service entries have files = []")
        if self.source is None and self.kind != "service" and self.files and not self.revision:
            raise ValueError("revision is required for Hugging Face entries")
        return self


@dataclass(frozen=True)
class VerifiedWeights:
    entry: LicenceEntry
    file_sha256: dict[Path, str]
    hash_ref: str


@dataclass(frozen=True)
class VerifiedEntry:
    id: str
    root: Path
    files: Mapping[str, Path]
    hash_ref: str


def repo_root() -> Path:
    return load_config().root


def _is_weight(name: str) -> bool:
    return PurePosixPath(name).suffix.lower() in WEIGHT_SUFFIXES


def _hash_ref(pairs: list[tuple[str, str]]) -> str:
    lines = "\n".join(sorted(f"{name}:{h}" for name, h in pairs))
    return "sha256:" + hashlib.sha256(lines.encode()).hexdigest()


def load_register(path: Path | None = None) -> list[LicenceEntry]:
    path = path or load_config().paths.licence_register
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as exc:
        raise LicenceError(f"{path} is not valid TOML: {exc}") from exc
    entries: list[LicenceEntry] = []
    ids: set[str] = set()
    hashes: set[str] = set()
    for raw in data.get("entry", []):
        try:
            e = LicenceEntry.model_validate(raw)
        except ValidationError as exc:
            raise LicenceError(f"bad register entry {raw.get('id')!r}: {exc}") from exc
        if e.id in ids:
            raise LicenceError(f"duplicate id {e.id!r}")
        ids.add(e.id)
        for f in e.files:
            # C27: entries from one snapshot share configs/tokenizers; only weights must be unique
            if not _is_weight(f.name):
                continue
            if f.sha256 in hashes:
                raise LicenceError(f"duplicate file hash {f.sha256} (entry {e.id!r})")
            hashes.add(f.sha256)
        entries.append(e)
    return entries


def _valid_record(v: object) -> bool:
    if not isinstance(v, dict):
        return False
    d = cast(dict[object, object], v)
    path, digest = d.get("path"), d.get("sha256")
    return isinstance(path, str) and isinstance(digest, str) and bool(_HEX64.match(digest))


def sha256_cached(path: Path, cache_file: Path | None = None) -> str:
    if cache_file is None:
        cache_file = load_config().paths.var_dir / "cache" / "sha256.json"
    # shortcut: the cache trusts (path, size, mtime_ns) and files are verified before, not while,
    # they are loaded; the threat model is accidental change, not a local attacker. Upgrade by
    # hashing at load time if that changes.
    real = path.resolve()
    try:
        st = real.stat()
    except OSError as exc:
        raise LicenceError(f"cannot read {path}: {exc}") from exc
    key = f"{real}|{st.st_size}|{st.st_mtime_ns}"
    cache: dict[str, dict[str, str]] = {}
    try:
        loaded = json.loads(cache_file.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            for k, v in cast(dict[object, object], loaded).items():
                if isinstance(k, str) and _valid_record(v):
                    cache[k] = cast(dict[str, str], v)
    except (OSError, ValueError):
        pass  # missing or corrupt: discard
    hit = cache.get(key)
    if hit is not None and hit["path"] == str(real):
        return hit["sha256"]
    h = hashlib.sha256()
    with real.open("rb") as fh:
        while chunk := fh.read(_CHUNK):
            h.update(chunk)
    digest = h.hexdigest()
    # drop stale records for this path so the cache doesn't grow per edit
    cache = {k: v for k, v in cache.items() if v["path"] != str(real)}
    cache[key] = {"path": str(real), "sha256": digest}
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=cache_file.parent, delete=False, suffix=".tmp"
    ) as tmp:
        json.dump(cache, tmp)
    os.replace(tmp.name, cache_file)
    return digest


def _check_signed(entry: LicenceEntry) -> None:
    if entry.signoff is None:
        raise NotSignedOffError(f"entry {entry.id!r} is registered but not signed off")


def verify_weights(
    path: Path, *, register: list[LicenceEntry] | None = None, entry_id: str | None = None
) -> VerifiedWeights:
    reg = load_register() if register is None else register
    # (name, file) pairs to hash; name is relative to `path` (or the file name)
    if entry_id is not None:
        entry = next((e for e in reg if e.id == entry_id), None)
        if entry is None:
            raise LicenceError(f"unknown register id {entry_id!r}")
        if not entry.files:
            raise LicenceError(f"entry {entry_id!r} has no files to verify")
        _check_signed(entry)
        hashes: dict[Path, str] = {}
        pairs: list[tuple[str, str]] = []
        for rf in entry.files:
            if path.is_dir():
                p = path / rf.name
            elif len(entry.files) == 1:
                p = path
            else:
                raise LicenceError(f"{entry_id!r} has several files; pass its snapshot directory")
            if not p.is_file():
                raise UnregisteredWeightsError(f"{p} is missing (entry {entry_id!r})")
            digest = sha256_cached(p)
            if digest != rf.sha256:
                raise UnregisteredWeightsError(f"{p} hash does not match entry {entry_id!r}")
            hashes[p.resolve()] = digest
            pairs.append((rf.name, digest))
        return VerifiedWeights(entry, hashes, _hash_ref(pairs))

    if path.is_dir():
        found: list[Path] = []
        for root, dirs, files in os.walk(path, followlinks=False):
            for d in dirs:
                if (Path(root) / d).is_symlink():
                    raise UnregisteredWeightsError(f"{Path(root) / d} is a symlinked directory")
            found += [Path(root) / f for f in files if _is_weight(f)]
        if not found:
            raise UnregisteredWeightsError("no weight files found")
        named = sorted((p.relative_to(path).as_posix(), p) for p in found)
    else:
        named = [(path.name, path)]
    by_hash = {f.sha256: e for e in reg for f in e.files}
    hashes = {}
    pairs = []
    owners: dict[str, LicenceEntry] = {}
    for name, p in named:
        digest = sha256_cached(p)
        owner = by_hash.get(digest)
        if owner is None:
            raise UnregisteredWeightsError(f"{p} (sha256 {digest}) is not in the register")
        _check_signed(owner)
        owners[owner.id] = owner
        hashes[p.resolve()] = digest
        pairs.append((name, digest))
    if len(owners) != 1:
        raise LicenceError(f"files map to several entries {sorted(owners)}; pass entry_id")
    return VerifiedWeights(next(iter(owners.values())), hashes, _hash_ref(pairs))


def verified(entry_id: str) -> VerifiedEntry:
    downloaded = load_config().paths.var_dir / "cache" / "downloaded.json"
    try:
        record = json.loads(downloaded.read_text(encoding="utf-8"))[entry_id]
        root = Path(record["root"]).absolute()
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise LicenceError(f"{entry_id!r} is not downloaded (see {downloaded})") from exc
    v = verify_weights(root, entry_id=entry_id)
    files = {rf.name: (root / rf.name).resolve() for rf in v.entry.files}
    return VerifiedEntry(entry_id, root, files, v.hash_ref)


def resolve_weights(entry_id: str) -> Path:
    return verified(entry_id).root
