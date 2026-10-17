import hashlib
import json
import os
from pathlib import Path

import pytest

from studio import licence
from studio.licence import (
    LicenceEntry,
    LicenceError,
    NotSignedOffError,
    RegisteredFile,
    UnregisteredWeightsError,
    load_register,
    resolve_weights,
    sha256_cached,
    verified,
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


def test_downloaded_json_is_keyed_by_entry_id(tmp_path, tmp_config, monkeypatch):
    import conftest  # the weights skip hook iterates downloaded.json expecting ids

    _verified_setup(tmp_path, tmp_config)
    monkeypatch.setattr(conftest, "DOWNLOADED", tmp_path / "cache" / "downloaded.json")
    assert conftest._downloaded_ids() == {"m1"}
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
