import hashlib
import json
import os
import sys
from pathlib import Path

import pytest

from studio import licence
from studio.config import load_config
from studio.licence import (
    LicenceEntry,
    LicenceError,
    NotSignedOffError,
    RegisteredFile,
    UnregisteredWeightsError,
    VerifiedEntry,
    fetch,
    load_register,
    print_hashes,
    resolve_weights,
    sha256_cached,
    verified,
    verified_dir,
    verify_weights,
)

BASE = {
    "kind": "model",
    "name": "n",
    "source_url": "https://example.com",
    "licence": "MIT",
    "commercial_use": True,
    "training_data_provenance": "unknown",
}


def make_register(tmp_path: Path, entries: list[dict]) -> list[LicenceEntry]:
    out = []
    for e in entries:
        files = []
        for name, data in e["files"].items():
            p = tmp_path / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(data)
            files.append({"name": name, "sha256": hashlib.sha256(data).hexdigest()})
        signoff = {"by": "saket", "date": "2026-10-20"} if e.get("signed", True) else None
        out.append(
            LicenceEntry.model_validate(
                {
                    **BASE,
                    "id": e["id"],
                    "revision": e["revision"],
                    "source": e.get("source"),
                    "files": files,
                    "signoff": signoff,
                }
            )
        )
    return out


def one_entry(tmp_path, files, signed=True, *, id="dummy", source=None, revision="main"):
    return make_register(
        tmp_path,
        [{"id": id, "revision": revision, "files": files, "source": source, "signed": signed}],
    )


def href(pairs: list[tuple[str, str]]) -> str:
    lines = sorted(f"{n}:{h}" for n, h in pairs)
    return "sha256:" + hashlib.sha256("\n".join(lines).encode()).hexdigest()


def test_registered_signed_file_loads(tmp_path):
    f = tmp_path / "w.safetensors"
    f.write_bytes(os.urandom(1024))
    reg = one_entry(tmp_path, {"w.safetensors": f.read_bytes()}, signed=True)
    v = verify_weights(f, register=reg)
    assert v.entry.id == reg[0].id
    assert v.hash_ref == href([("w.safetensors", hashlib.sha256(f.read_bytes()).hexdigest())])


def test_unregistered_raises(tmp_path):  # G0.3 CI proof
    reg = one_entry(tmp_path, {"a.safetensors": b"a" * 1024}, signed=True)
    other = tmp_path / "b.safetensors"
    other.write_bytes(b"b" * 1024)
    with pytest.raises(UnregisteredWeightsError):
        verify_weights(other, register=reg)


def test_unsigned_raises(tmp_path):
    reg = one_entry(tmp_path, {"w.safetensors": b"w" * 1024}, signed=False)
    with pytest.raises(NotSignedOffError):
        verify_weights(tmp_path / "w.safetensors", register=reg)


def test_symlink_resolved(tmp_path):
    reg = one_entry(tmp_path, {"blobs/w.safetensors": b"w" * 1024})
    link = tmp_path / "link.safetensors"
    link.symlink_to(tmp_path / "blobs/w.safetensors")
    assert verify_weights(link, register=reg).entry.id == "dummy"


def test_dir_all_files_must_register(tmp_path):
    reg = one_entry(tmp_path, {"a.safetensors": b"a" * 1024})
    (tmp_path / "b.safetensors").write_bytes(b"b" * 1024)
    with pytest.raises(UnregisteredWeightsError):
        verify_weights(tmp_path, register=reg)


def test_two_entries_share_one_snapshot_dir(tmp_path):
    reg = make_register(
        tmp_path,
        [
            {"id": "a", "revision": "r", "files": {"a.safetensors": b"a" * 1024}},
            {"id": "b", "revision": "r", "files": {"b.safetensors": b"b" * 1024}},
        ],
    )
    v = verify_weights(tmp_path, register=reg, entry_id="a")
    assert v.entry.id == "a"
    assert list(v.file_sha256) == [(tmp_path / "a.safetensors").resolve()]
    (tmp_path / "extra.safetensors").write_bytes(b"x" * 1024)
    assert verify_weights(tmp_path, register=reg, entry_id="a").entry.id == "a"
    with pytest.raises(LicenceError):  # without entry_id: extra unregistered, and A+B mix
        verify_weights(tmp_path, register=reg)


def test_entry_id_unsigned_and_service_rejected(tmp_path):
    reg = one_entry(tmp_path, {"w.safetensors": b"w" * 1024}, signed=False)
    with pytest.raises(NotSignedOffError):
        verify_weights(tmp_path, register=reg, entry_id="dummy")
    with pytest.raises(LicenceError):
        verify_weights(tmp_path, register=reg, entry_id="nope")


def _toml(entries: list[str]) -> str:
    return "\n".join(entries)


ENTRY = """[[entry]]
id = "{id}"
kind = "model"
name = "n"
source_url = "https://example.com"
licence = "MIT"
commercial_use = true
training_data_provenance = "unknown"
{extra}
files = [ {{ name = "w.safetensors", sha256 = "{sha}" }} ]
"""


def test_source_and_revision_parse(tmp_path):
    sha = "a" * 64
    ok = tmp_path / "ok.toml"
    ok.write_text(ENTRY.format(id="x", extra='source = "repo:x"', sha=sha), encoding="utf-8")
    assert load_register(ok)[0].source == "repo:x"
    bad = tmp_path / "bad.toml"
    bad.write_text(ENTRY.format(id="x", extra="", sha=sha), encoding="utf-8")
    with pytest.raises(LicenceError):
        load_register(bad)


def test_dir_without_weight_files_raises(tmp_path):
    reg = one_entry(tmp_path, {"w.safetensors": b"w" * 1024})
    empty = tmp_path / "empty"
    empty.mkdir()
    (empty / "README.md").write_text("hi", encoding="utf-8")
    (empty / "config.json").write_text("{}", encoding="utf-8")
    with pytest.raises(UnregisteredWeightsError, match="no weight files found"):
        verify_weights(empty, register=reg)


def test_dir_ignores_non_weight_files(tmp_path):
    reg = one_entry(tmp_path, {"w.safetensors": b"w" * 1024})
    (tmp_path / "README.md").write_text("hi", encoding="utf-8")
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    assert verify_weights(tmp_path, register=reg).entry.id == "dummy"


def test_pickle_suffixes_are_weight_like(tmp_path):
    reg = one_entry(tmp_path, {"w.safetensors": b"w" * 1024})
    (tmp_path / "evil.pkl").write_bytes(b"p" * 16)
    with pytest.raises(UnregisteredWeightsError):
        verify_weights(tmp_path, register=reg)


def test_dir_hash_ref(tmp_path):
    files = {"a.safetensors": b"a" * 1024, "sub/b.bin": b"b" * 1024}
    reg = one_entry(tmp_path, files)
    v = verify_weights(tmp_path, register=reg)
    assert v.hash_ref == href([(n, hashlib.sha256(d).hexdigest()) for n, d in files.items()])


def test_hash_cache_hit(tmp_path, monkeypatch):
    f = tmp_path / "w.bin"
    f.write_bytes(b"x" * 2048)
    cache = tmp_path / "c.json"
    first = sha256_cached(f, cache)
    monkeypatch.setattr(
        hashlib, "sha256", lambda *a, **k: (_ for _ in ()).throw(AssertionError("rehashed"))
    )
    assert sha256_cached(f, cache) == first


def test_hash_cache_invalidates_on_mtime(tmp_path):
    f = tmp_path / "w.bin"
    f.write_bytes(b"x" * 2048)
    cache = tmp_path / "c.json"
    first = sha256_cached(f, cache)
    f.write_bytes(b"y" * 2048)
    os.utime(f, ns=(1, f.stat().st_mtime_ns + 10**9))
    assert sha256_cached(f, cache) != first


def test_corrupt_cache_ignored(tmp_path):
    f = tmp_path / "w.bin"
    f.write_bytes(b"x" * 2048)
    cache = tmp_path / "c.json"
    cache.write_bytes(b"\x00garbage")
    assert sha256_cached(f, cache) == hashlib.sha256(b"x" * 2048).hexdigest()


def test_cache_entry_for_other_path_ignored(tmp_path):
    a = tmp_path / "a.bin"
    b = tmp_path / "b.bin"
    a.write_bytes(b"a" * 64)
    b.write_bytes(b"b" * 64)
    cache = tmp_path / "c.json"
    sha256_cached(a, cache)
    data = json.loads(cache.read_text(encoding="utf-8"))
    (rec,) = data.values()
    st = b.stat()
    key = f"{b.resolve()}|{st.st_size}|{st.st_mtime_ns}"
    cache.write_text(json.dumps({key: rec}), encoding="utf-8")  # a's hash under b's key
    assert sha256_cached(b, cache) == hashlib.sha256(b"b" * 64).hexdigest()


def test_duplicate_ids_rejected(tmp_path):
    p = tmp_path / "dup.toml"
    p.write_text(
        _toml(
            [
                ENTRY.format(id="same", extra='revision = "main"', sha="a" * 64),
                ENTRY.format(id="same", extra='revision = "main"', sha="b" * 64),
            ]
        ),
        encoding="utf-8",
    )
    with pytest.raises(LicenceError, match="same"):
        load_register(p)


def test_duplicate_hashes_rejected(tmp_path):
    p = tmp_path / "dup.toml"
    p.write_text(
        _toml(
            [
                ENTRY.format(id="one", extra='revision = "main"', sha="a" * 64),
                ENTRY.format(id="two", extra='revision = "main"', sha="a" * 64),
            ]
        ),
        encoding="utf-8",
    )
    with pytest.raises(LicenceError, match="duplicate"):
        load_register(p)


def test_real_register_parses():
    assert load_register()


def _verified_setup(tmp_path, tmp_config):
    snap = tmp_path / "snap"
    reg = one_entry(snap, {"unet/w.safetensors": b"w" * 1024, "config.json": b"{}"}, id="m1")
    reg_file = tmp_path / "register.toml"
    e = reg[0]
    files = ", ".join(f'{{ name = "{f.name}", sha256 = "{f.sha256}" }}' for f in e.files)
    text = ENTRY.format(id="m1", extra='revision = "main"', sha="0" * 64)
    text = text.replace('{ name = "w.safetensors", sha256 = "' + "0" * 64 + '" }', files)
    reg_file.write_text(text + 'signoff = { by = "saket", date = 2026-10-20 }\n', encoding="utf-8")
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "downloaded.json").write_text(
        json.dumps({"m1": {"root": str(snap)}}), encoding="utf-8"
    )
    tmp_config(
        f'[paths]\nvar_dir = "{tmp_path}"\nlicence_register = "{reg_file}"\nprices = "p.toml"\n'
        '[router]\nbackend = "replay"\nmodel = "s"\nimage_mode = "path"\n'
        'timeout_s = 1\nmax_turns = 1\nreplay_dir = "r"\n'
    )
    return snap, e


def test_verified_returns_root_and_files(tmp_path, tmp_config):
    snap, e = _verified_setup(tmp_path, tmp_config)
    v = verified("m1")
    assert v.root == snap
    assert set(v.files) == {"unet/w.safetensors", "config.json"}
    assert all(p.exists() and p.is_absolute() for p in v.files.values())
    assert v.hash_ref == href([(f.name, f.sha256) for f in e.files])
    with pytest.raises(LicenceError):
        verified("absent")


def test_resolve_weights_is_verified_root(tmp_path, tmp_config):
    snap, _ = _verified_setup(tmp_path, tmp_config)
    assert resolve_weights("m1") == verified("m1").root == snap


def test_downloaded_json_is_keyed_by_entry_id(tmp_path, tmp_config):
    import conftest  # the weights skip hook iterates downloaded.json expecting ids

    _verified_setup(tmp_path, tmp_config)
    assert conftest._downloaded_ids() == ({"m1"}, "")
    assert licence.verified("m1").id == "m1"


def test_symlinked_subdir_rejected(tmp_path):
    snap = tmp_path / "snap"
    reg = one_entry(snap, {"w.safetensors": b"w" * 1024})
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "evil.safetensors").write_bytes(b"e" * 1024)
    (snap / "sub").symlink_to(outside, target_is_directory=True)
    with pytest.raises(UnregisteredWeightsError):
        verify_weights(snap, register=reg)


@pytest.mark.parametrize(
    "record",
    [1, {}, {"path": "x"}, {"path": "x", "sha256": "nothex"}, {"path": 5, "sha256": "a" * 64}],
)
def test_structurally_corrupt_cache_ignored(tmp_path, record):
    f = tmp_path / "w.bin"
    f.write_bytes(b"x" * 64)
    cache = tmp_path / "c.json"
    st = f.stat()
    key = f"{f.resolve()}|{st.st_size}|{st.st_mtime_ns}"
    cache.write_text(json.dumps({key: record, "other": 1}), encoding="utf-8")
    assert sha256_cached(f, cache) == hashlib.sha256(b"x" * 64).hexdigest()
    cache.write_text("[1, 2]", encoding="utf-8")
    assert sha256_cached(f, cache) == hashlib.sha256(b"x" * 64).hexdigest()


@pytest.mark.parametrize("name", ["/abs/w.bin", "../w.bin", "a/../w.bin", "a\\w.bin"])
def test_registered_file_name_validated(name):
    with pytest.raises(ValueError):
        RegisteredFile(name=name, sha256="a" * 64)


@pytest.mark.parametrize("src", ["repo:/abs/x", "repo:../x", "repo:a/../x", "/abs/x", "x", "repo:"])
def test_source_validated(tmp_path, src):
    with pytest.raises(ValueError):
        LicenceEntry.model_validate({**BASE, "id": "x", "files": [], "source": src, "kind": "font"})


def test_shared_nonweight_hash_accepted_duplicate_weight_rejected(tmp_path):
    def entry(id, weight_sha, shared_sha="c" * 64):
        return ENTRY.format(id=id, extra='revision = "main"', sha=weight_sha).replace(
            '" } ]\n', '" }, { name = "model_index.json", sha256 = "' + shared_sha + '" } ]\n'
        )

    ok = tmp_path / "ok.toml"
    ok.write_text(_toml([entry("one", "a" * 64), entry("two", "b" * 64)]), encoding="utf-8")
    assert len(load_register(ok)) == 2
    bad = tmp_path / "bad.toml"
    bad.write_text(_toml([entry("one", "a" * 64), entry("two", "a" * 64)]), encoding="utf-8")
    with pytest.raises(LicenceError, match="duplicate"):
        load_register(bad)


def test_bad_toml_wrapped(tmp_path):
    p = tmp_path / "x.toml"
    p.write_text("[[entry", encoding="utf-8")
    with pytest.raises(LicenceError):
        load_register(p)


def test_broken_symlink_in_dir_is_licence_error(tmp_path):
    reg = one_entry(tmp_path, {"w.safetensors": b"w" * 1024})
    (tmp_path / "gone.safetensors").symlink_to(tmp_path / "nope")
    with pytest.raises(LicenceError):
        verify_weights(tmp_path, register=reg)


def test_verified_files_are_resolved(tmp_path, tmp_config):
    _verified_setup(tmp_path, tmp_config)
    assert all(p == p.resolve() for p in verified("m1").files.values())


def _shared_snapshot(tmp_path, tmp_config, monkeypatch) -> Path:
    """Entries a and b downloaded into one snapshot, sharing config.json (C27)."""
    snap = tmp_path / "snap"
    shared = {"config.json": b"{}"}
    reg = make_register(
        snap,
        [
            {"id": "a", "revision": "r", "files": {**shared, "a/w.safetensors": b"a" * 64}},
            {"id": "b", "revision": "r", "files": {**shared, "b/w.safetensors": b"b" * 64}},
        ],
    )
    monkeypatch.setattr(licence, "load_register", lambda path=None: reg)
    tmp_config(var_dir_toml(tmp_path))
    record = {"a": {"root": str(snap)}, "b": {"root": str(snap)}}
    _write(tmp_path / "cache" / "downloaded.json", json.dumps(record).encode())
    return snap


def test_verified_dir_on_shared_snapshot(tmp_path, tmp_config, monkeypatch):
    snap = _shared_snapshot(tmp_path, tmp_config, monkeypatch)
    assert verified_dir("a", "a") == snap / "a"
    assert verified_dir("b", "b") == snap / "b"
    with pytest.raises(UnregisteredWeightsError):  # root holds b's weights, not a's
        verified_dir("a")


def test_verified_dir_rejects_extra_weight(tmp_path, tmp_config, monkeypatch):
    snap = _shared_snapshot(tmp_path, tmp_config, monkeypatch)
    _write(snap / "a" / "nested" / "extra.bin", b"x" * 64)
    with pytest.raises(UnregisteredWeightsError):
        verified_dir("a", "a")


def test_verified_dir_rejects_symlinked_subdir(tmp_path, tmp_config, monkeypatch):
    snap = _shared_snapshot(tmp_path, tmp_config, monkeypatch)
    (snap / "a" / "link").symlink_to(snap / "b", target_is_directory=True)
    with pytest.raises(UnregisteredWeightsError):
        verified_dir("a", "a")


def test_verified_dir_rejects_symlinked_subfolder(tmp_path, tmp_config, monkeypatch):
    snap = _shared_snapshot(tmp_path, tmp_config, monkeypatch)
    (snap / "alink").symlink_to(snap / "a", target_is_directory=True)
    with pytest.raises(UnregisteredWeightsError, match="symlink"):
        verified_dir("a", "alink")


def test_verified_dir_rejects_symlinked_parent(tmp_path, tmp_config, monkeypatch):
    snap = _shared_snapshot(tmp_path, tmp_config, monkeypatch)
    _write(tmp_path / "outside" / "a" / "w.safetensors", b"a" * 64)  # a registered file, outside
    (snap / "ext").symlink_to(tmp_path / "outside", target_is_directory=True)
    with pytest.raises(UnregisteredWeightsError, match="outside"):
        verified_dir("a", "ext/a")


def test_verified_dir_rejects_weightless_dir(tmp_path, tmp_config, monkeypatch):
    snap = _shared_snapshot(tmp_path, tmp_config, monkeypatch)
    _write(snap / "cfg" / "config.json", b"{}")
    with pytest.raises(UnregisteredWeightsError, match="no weight files"):
        verified_dir("a", "cfg")


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads any directory")
def test_verified_dir_unreadable_subdir_raises(tmp_path, tmp_config, monkeypatch):
    snap = _shared_snapshot(tmp_path, tmp_config, monkeypatch)
    locked = snap / "a" / "locked"
    locked.mkdir()
    locked.chmod(0)
    try:
        with pytest.raises(LicenceError, match="cannot read"):
            verified_dir("a", "a")
    finally:
        locked.chmod(0o700)


@pytest.mark.parametrize("sub", ["../b", "/abs", "missing"])
def test_verified_dir_bad_subfolder_raises(tmp_path, tmp_config, monkeypatch, sub):
    _shared_snapshot(tmp_path, tmp_config, monkeypatch)
    with pytest.raises(LicenceError):
        verified_dir("a", sub)


# ---- Task 12: fetch / print-hashes / offline loaders ----


def var_dir_toml(tmp_path: Path) -> str:
    return (
        f'[paths]\nvar_dir = "{tmp_path}"\nlicence_register = "r.toml"\nprices = "p.toml"\n'
        '[router]\nbackend = "replay"\nmodel = "s"\nimage_mode = "path"\n'
        'timeout_s = 1\nmax_turns = 1\nreplay_dir = "r"\n'
    )


def _write(p: Path, data: bytes) -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    return p


def _recorded(tmp_path: Path, entry_id: str) -> str:
    text = (tmp_path / "cache" / "downloaded.json").read_text(encoding="utf-8")
    return json.loads(text)[entry_id]["root"]


def test_fetch_verifies_and_records(tmp_path, tmp_config):
    tmp_config(var_dir_toml(tmp_path))
    reg = one_entry(tmp_path, {"w.safetensors": b"w" * 1024}, signed=True)
    path = fetch(reg[0].id, register=reg, download=lambda repo, rev, name, dest: tmp_path / name)
    assert _recorded(tmp_path, reg[0].id) == str(path) == str(tmp_path)


def test_fetch_passes_pinned_revision(tmp_path, tmp_config):
    tmp_config(var_dir_toml(tmp_path))
    reg = one_entry(tmp_path, {"w.safetensors": b"w" * 8}, signed=True, revision="abc123")
    seen = []

    def dl(repo, rev, name, dest):
        seen.append((repo, rev, name))
        return tmp_path / name

    fetch(reg[0].id, register=reg, download=dl)
    assert seen[0][1:] == ("abc123", "w.safetensors")


def test_fetch_multi_file_records_snapshot_dir(tmp_path, tmp_config):
    tmp_config(var_dir_toml(tmp_path))
    reg = one_entry(
        tmp_path, {"snap/a.safetensors": b"a" * 1024, "snap/b.safetensors": b"b" * 1024}
    )
    path = fetch(reg[0].id, register=reg, download=lambda repo, rev, name, dest: tmp_path / name)
    assert path == tmp_path
    assert _recorded(tmp_path, reg[0].id) == str(tmp_path)


def test_fetch_skips_download_for_repo_sourced(tmp_path, tmp_config, monkeypatch):
    tmp_config(var_dir_toml(tmp_path))
    monkeypatch.setattr(licence, "repo_root", lambda: tmp_path)
    reg = one_entry(tmp_path, {"f.otf": b"o" * 64}, signed=True, source="repo:f.otf")
    fetch(reg[0].id, register=reg, download=lambda *a: pytest.fail("downloaded"))
    assert _recorded(tmp_path, reg[0].id) == str(tmp_path)


def test_fetch_repo_sourced_covers_every_file(tmp_path, tmp_config, monkeypatch):
    tmp_config(var_dir_toml(tmp_path))
    monkeypatch.setattr(licence, "repo_root", lambda: tmp_path)
    reg = one_entry(
        tmp_path / "fonts",
        {"a.otf": b"a" * 64, "b.otf": b"b" * 64},
        source="repo:fonts/a.otf",
    )
    (tmp_path / "fonts" / "b.otf").write_bytes(b"tampered")
    with pytest.raises(UnregisteredWeightsError, match="b.otf"):
        fetch(reg[0].id, register=reg, download=lambda *a: pytest.fail("downloaded"))


def test_fetch_keeps_other_records(tmp_path, tmp_config):
    tmp_config(var_dir_toml(tmp_path))
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "downloaded.json").write_text('{"other": {"root": "/x"}}', encoding="utf-8")
    reg = one_entry(tmp_path, {"w.safetensors": b"w" * 8})
    fetch(reg[0].id, register=reg, download=lambda repo, rev, name, dest: tmp_path / name)
    assert set(json.loads((cache / "downloaded.json").read_text(encoding="utf-8"))) == {
        "other",
        "dummy",
    }


def test_fetch_rejects_split_roots(tmp_path, tmp_config):
    tmp_config(var_dir_toml(tmp_path))
    reg = one_entry(tmp_path, {"a.safetensors": b"a" * 8, "b.safetensors": b"b" * 8})
    n = iter([tmp_path, tmp_path / "elsewhere"])
    with pytest.raises(LicenceError, match="one common root"):
        fetch(reg[0].id, register=reg, download=lambda r, v, name, d: next(n) / name)


def test_fetch_unknown_id(tmp_path, tmp_config):
    tmp_config(var_dir_toml(tmp_path))
    with pytest.raises(LicenceError):
        fetch("nope", register=[], download=lambda *a: tmp_path)


def test_print_hashes_needs_no_register(tmp_path):
    out = print_hashes(
        "org/repo",
        "main",
        ["w.safetensors"],
        download=lambda r, rev, n, d: _write(tmp_path / n, b"w" * 8),
    )
    assert out == {"w.safetensors": hashlib.sha256(b"w" * 8).hexdigest()}


def test_print_hashes_uses_probe_cache_not_fetch_cache(tmp_path, tmp_config):
    tmp_config(var_dir_toml(tmp_path))
    seen = []

    def dl(r, rev, n, dest):
        seen.append(dest)
        return _write(tmp_path / "probe" / n, b"w")

    print_hashes("org/repo", "main", ["w.safetensors"], download=dl)
    assert seen == [tmp_path / "hf_probe"]


def test_fetch_refuses_unregistered_hash(tmp_path, tmp_config):
    tmp_config(var_dir_toml(tmp_path))
    reg = one_entry(tmp_path, {"w.safetensors": b"w" * 1024}, signed=True)

    def bad(repo, rev, name, dest):
        return _write(tmp_path / name, b"x" * 1024)

    with pytest.raises(UnregisteredWeightsError):
        fetch(reg[0].id, register=reg, download=bad)


def test_print_hashes_expands_subfolder(tmp_path):
    out = print_hashes(
        "org/repo",
        "main",
        ["unet/"],
        list_files=lambda r, rev: ["unet/config.json", "unet/w.safetensors", "vae/config.json"],
        download=lambda r, rev, n, d: _write(tmp_path / n, n.encode()),
    )
    assert set(out) == {"unet/config.json", "unet/w.safetensors"}


def test_hf_download_scopes_offline_env(monkeypatch):
    import types

    seen = {}

    def fake(repo_id, filename, *, revision, cache_dir):
        seen["env"] = os.environ["HF_HUB_OFFLINE"]
        return "/tmp/x/" + filename

    fake_mod = types.ModuleType("huggingface_hub")
    fake_mod.hf_hub_download = fake  # type: ignore[attr-defined]
    fake_mod.constants = types.SimpleNamespace(HF_HUB_OFFLINE=True)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_mod)
    assert os.environ["HF_HUB_OFFLINE"] == "1"
    licence.hf_download("o/r", "main", "a.bin", Path("/tmp/d"))
    assert seen["env"] == "0" and os.environ["HF_HUB_OFFLINE"] == "1"
    assert fake_mod.constants.HF_HUB_OFFLINE is True  # type: ignore[attr-defined]


def test_hf_download_restores_env_and_constant_on_error(monkeypatch):
    import types

    def boom(repo_id, filename, *, revision, cache_dir):
        raise RuntimeError("network down")

    fake_mod = types.ModuleType("huggingface_hub")
    fake_mod.hf_hub_download = boom  # type: ignore[attr-defined]
    fake_mod.constants = types.SimpleNamespace(HF_HUB_OFFLINE=True)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_mod)
    old = os.environ["HF_HUB_OFFLINE"]
    assert old == "1"
    with pytest.raises(RuntimeError):
        licence.hf_download("o/r", "main", "a.bin", Path("/tmp/d"))
    assert os.environ["HF_HUB_OFFLINE"] == old
    assert fake_mod.constants.HF_HUB_OFFLINE is (old == "1")  # type: ignore[attr-defined]


@pytest.mark.parametrize("text", ["{not json", "[1, 2]"])
def test_fetch_corrupt_downloaded_json_raises(tmp_path, tmp_config, text):
    tmp_config(var_dir_toml(tmp_path))
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "downloaded.json").write_text(text, encoding="utf-8")
    reg = one_entry(tmp_path, {"w.safetensors": b"w" * 8})
    with pytest.raises(LicenceError, match="downloaded.json"):
        fetch(reg[0].id, register=reg, download=lambda r, v, n, d: tmp_path / n)
    assert (cache / "downloaded.json").read_text(encoding="utf-8") == text


def test_cli_print_hashes_emits_toml(tmp_path, capsys):
    licence.main(
        ["print-hashes", "--repo", "o/r", "--revision", "main", "--file", "w.bin"],
        download=lambda r, rev, n, d: _write(tmp_path / n, b"w" * 8),
    )
    digest = hashlib.sha256(b"w" * 8).hexdigest()
    assert f'{{ name = "w.bin", sha256 = "{digest}" }}' in capsys.readouterr().out


# Each loader takes the VerifiedEntry and imports its library inside the call (CI has no mac
# group, C27). File loaders use ve.files[<registered name>]; directory loaders load from
# verified_dir, which refuses any weight file in that directory that isn't this entry's (C26).
def _imp(module: str):
    import importlib

    return importlib.import_module(module)


def _hf(module: str, cls: str, subfolder: str = ""):
    def load(ve: VerifiedEntry):
        return getattr(_imp(module), cls).from_pretrained(
            verified_dir(ve.id, subfolder), local_files_only=True
        )

    return load


def _registered(ve: VerifiedEntry, suffix: str) -> Path:
    (name,) = [n for n in ve.files if n.endswith(suffix)]  # exactly one registered file
    return ve.files[name]


LOADERS = {
    "sdxl_base": _hf("diffusers", "StableDiffusionXLPipeline"),
    "sdxl_vae_fp32": _hf("diffusers", "AutoencoderKL"),
    "sdxl_union_controlnet": _hf("diffusers", "ControlNetUnionModel"),
    "ip_adapter_plus_sdxl": lambda ve: _imp("safetensors.torch").load_file(
        _registered(ve, ".safetensors")
    ),
    "ip_adapter_vit_h_encoder": _hf(
        "transformers", "CLIPVisionModelWithProjection", "models/image_encoder"
    ),
    "ccip_onnx": lambda ve: _imp("onnxruntime").InferenceSession(str(_registered(ve, ".onnx"))),
    "sam2_hiera_small": _hf("transformers", "Sam2Model"),
    "qwen3_embedding_0_6b": _hf("transformers", "AutoModel"),
    "qwen3_vl_8b_4bit": lambda ve: _imp("mlx_vlm").load(str(verified_dir(ve.id))),
    "safety_classifier": _hf("transformers", "AutoModelForImageClassification"),
}
HF_LOADABLE_IDS = [
    pytest.param(
        i,
        marks=[pytest.mark.weights(i)]
        + (
            [pytest.mark.skipif(sys.platform != "darwin", reason="mlx is mac-only")]
            if i == "qwen3_vl_8b_4bit"
            else []
        ),
    )
    for i in LOADERS
]


@pytest.mark.weights
@pytest.mark.parametrize("entry_id", HF_LOADABLE_IDS)
def test_offline_load_succeeds(entry_id):
    LOADERS[entry_id](verified(entry_id))  # HF_HUB_OFFLINE=1 is set by conftest


def test_offline_env_set_for_tests():
    assert os.environ["HF_HUB_OFFLINE"] == "1"


@pytest.mark.weights
def test_registered_weights_verify():
    record = load_config().paths.var_dir / "cache" / "downloaded.json"
    for entry_id in json.loads(record.read_text(encoding="utf-8")):
        assert verified(entry_id).files


EXPECTED_IDS = {
    "sdxl_base",
    "sdxl_vae_fp32",
    "sdxl_union_controlnet",
    "ip_adapter_plus_sdxl",
    "ip_adapter_vit_h_encoder",
    "ccip_onnx",
    "sam2_hiera_small",
    "qwen3_embedding_0_6b",
    "qwen3_vl_8b_4bit",
    "safety_classifier",
    "font_en_comic_neue_bold",
    "font_ja_noto_sans_cjk_jp_medium",
    "font_test_ofl",
}


@pytest.mark.manual  # un-mark after the founder licence step (Task 12 Step 4)
def test_register_has_exactly_the_ids():  # C10
    assert {e.id for e in load_register()} == EXPECTED_IDS | {"claude_cli"}
