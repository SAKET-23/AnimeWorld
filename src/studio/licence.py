"""Licence register (I§3, I§10.4): refuse any weights not registered and signed off."""

import hashlib
import json
import os
import re
import tempfile
import tomllib
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Literal, cast
from urllib.parse import urlparse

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


def _walk_error(exc: OSError) -> None:
    raise LicenceError(f"cannot read {exc.filename}: {exc}") from exc


def _weight_files(path: Path) -> list[Path]:
    """Weight-like files under `path`; symlinked subdirectories and unreadable dirs raise."""
    found: list[Path] = []
    for root, dirs, files in os.walk(path, onerror=_walk_error, followlinks=False):
        for d in dirs:
            if (Path(root) / d).is_symlink():
                raise UnregisteredWeightsError(f"{Path(root) / d} is a symlinked directory")
        found += [Path(root) / f for f in files if _is_weight(f)]
    return found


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
        found = _weight_files(path)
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


def verified_dir(entry_id: str, subfolder: str = "") -> Path:
    """`verified(entry_id).root / subfolder`, once every weight-like file in it is this entry's.

    For loaders that take a directory (C26). Unlike every-file `verify_weights`, files of
    other entries elsewhere in a shared snapshot (C27) don't matter; only this directory does.
    """
    ve = verified(entry_id)
    if subfolder:
        try:
            _safe_relative(subfolder)
        except ValueError as exc:
            raise LicenceError(str(exc)) from exc
    path = ve.root / subfolder
    if path.is_symlink():
        raise UnregisteredWeightsError(f"{path} is a symlinked directory")
    if not path.resolve().is_relative_to(ve.root.resolve()):  # a symlinked parent
        raise UnregisteredWeightsError(f"{path} resolves outside {ve.root}")
    entry = next(e for e in load_register() if e.id == entry_id)
    allowed = {rf.sha256 for rf in entry.files}
    found = _weight_files(path)
    if not found:
        raise UnregisteredWeightsError(f"no weight files found in {path}")
    for p in found:
        if sha256_cached(p) not in allowed:
            raise UnregisteredWeightsError(f"{p} is not a registered file of entry {entry_id!r}")
    return path


def resolve_weights(entry_id: str) -> Path:
    return verified(entry_id).root


# ---- download paths (C11): the only way weights reach disk ----


@contextmanager
def _hub_online() -> Generator[None]:
    """HF_HUB_OFFLINE=0 for the duration of a download; huggingface_hub reads it at import."""
    old = os.environ.get("HF_HUB_OFFLINE")
    os.environ["HF_HUB_OFFLINE"] = "0"
    consts = None
    was = False
    try:
        from huggingface_hub import constants as consts

        was = consts.HF_HUB_OFFLINE
        consts.HF_HUB_OFFLINE = False  # already imported offline: the module constant is stale
        yield
    finally:
        if consts is not None:
            consts.HF_HUB_OFFLINE = was
        if old is None:
            os.environ.pop("HF_HUB_OFFLINE", None)
        else:
            os.environ["HF_HUB_OFFLINE"] = old


def hf_download(repo: str, revision: str, name: str, dest: Path) -> Path:
    with _hub_online():
        from huggingface_hub import hf_hub_download  # pyright: ignore[reportUnknownVariableType]

        return Path(str(hf_hub_download(repo, name, revision=revision, cache_dir=dest)))


def hf_list_files(repo: str, revision: str) -> list[str]:
    with _hub_online():
        from huggingface_hub import list_repo_files

        return list(list_repo_files(repo, revision=revision))


Downloader = Callable[[str, str, str, Path], Path]


def _hf_dest() -> Path:
    return load_config().paths.var_dir / "hf_cache"


def _hf_repo(source_url: str) -> str:
    return urlparse(source_url).path.strip("/")


def _root_of(path: Path, name: str) -> Path:
    return path.parents[len(PurePosixPath(name).parts) - 1]


def fetch(
    entry_id: str,
    *,
    register: list[LicenceEntry] | None = None,
    download: Downloader = hf_download,
) -> Path:
    reg = load_register() if register is None else register
    entry = next((e for e in reg if e.id == entry_id), None)
    if entry is None:
        raise LicenceError(f"unknown register id {entry_id!r}")
    if not entry.files:
        raise LicenceError(f"entry {entry_id!r} has no files to fetch")
    if entry.source is not None:
        # source names files[0]; the entry's other files sit beside it under the same root
        local = repo_root() / entry.source.removeprefix("repo:")
        base = _root_of(local, entry.files[0].name)
        paths = [(f.name, base / f.name) for f in entry.files]
    else:
        assert entry.revision is not None  # nosec B101
        repo, dest = _hf_repo(entry.source_url), _hf_dest()
        paths = [(f.name, download(repo, entry.revision, f.name, dest)) for f in entry.files]
    roots = {_root_of(p, n) for n, p in paths}
    if len(roots) != 1:
        raise LicenceError(f"{entry_id!r} files must share one common root, got {sorted(roots)}")
    root = roots.pop()
    verify_weights(root, register=reg, entry_id=entry_id)
    record = load_config().paths.var_dir / "cache" / "downloaded.json"
    current: dict[str, object] = {}
    if record.exists():
        try:
            loaded = json.loads(record.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise LicenceError(f"{record} is unreadable; fix or delete it: {exc}") from exc
        if not isinstance(loaded, dict):
            raise LicenceError(f"{record} is not a JSON object; fix or delete it")
        current = cast(dict[str, object], loaded)
    current[entry_id] = {"root": str(root)}
    record.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=record.parent, delete=False, suffix=".tmp"
    ) as tmp:
        json.dump(current, tmp, indent=2)
    os.replace(tmp.name, record)
    return root


def print_hashes(
    repo: str,
    revision: str,
    files: Sequence[str],
    *,
    list_files: Callable[[str, str], list[str]] = hf_list_files,
    download: Downloader = hf_download,
) -> dict[str, str]:
    names: list[str] = []
    for f in files:
        if f.endswith("/"):
            names += [n for n in list_files(repo, revision) if n.startswith(f)]
        else:
            names.append(f)
    # separate cache: probe downloads must never land in fetch's snapshot dir (C26)
    dest = load_config().paths.var_dir / "hf_probe"
    return {n: sha256_cached(download(repo, revision, n, dest)) for n in names}


def main(argv: Sequence[str] | None = None, *, download: Downloader = hf_download) -> None:
    import argparse

    ap = argparse.ArgumentParser(prog="python -m studio.licence")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fetch").add_argument("entry_id")
    ph = sub.add_parser("print-hashes")
    ph.add_argument("--repo", required=True)
    ph.add_argument("--revision", required=True)
    ph.add_argument("--file", action="append", required=True, dest="files")
    args = ap.parse_args(argv)
    if args.cmd == "fetch":
        print(fetch(args.entry_id, download=download))
    else:
        for name, digest in print_hashes(
            args.repo, args.revision, args.files, download=download
        ).items():
            print(f'  {{ name = "{name}", sha256 = "{digest}" }},')


if __name__ == "__main__":
    main()
