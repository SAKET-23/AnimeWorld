import re
import subprocess
import sys
import time
import types
from pathlib import Path

import pytest

from studio.config import load_config
from studio.runrec import LlmUsage, RunRecord, RunWriter, summarise

PRICES = """id = "t"
as_of = 2026-01-01
[llm.m]
input_per_mtok = 3.0
output_per_mtok = 15.0
cache_read_per_mtok = 0.30
cache_write_per_mtok = 3.75
source_url = "x"
[gpu]
provider = "p"
gpu = "g"
usd_per_hour = 1.80
source_url = "x"
note = "assumption: test"
"""


def usage(**kw: float) -> LlmUsage:
    base: dict[str, object] = {
        "model": "m",
        "input_tokens": 1000,
        "output_tokens": 500,
        "cache_read_tokens": 2000,
        "latency_ms": 10.0,
    }
    return LlmUsage.model_validate(base | kw)


@pytest.fixture
def writer(tmp_path: Path, tmp_config) -> RunWriter:
    (tmp_path / "prices.toml").write_text(PRICES, encoding="utf-8")
    tmp_config(
        f'[paths]\nvar_dir = "{tmp_path / "var"}"\nlicence_register = "l.toml"\n'
        f'prices = "{tmp_path / "prices.toml"}"\n'
        '[router]\nbackend = "replay"\nmodel = "sonnet"\nimage_mode = "path"\n'
        'timeout_s = 1\nmax_turns = 1\nreplay_dir = "r"\n'
    )
    return RunWriter.create("unit-test", cfg=load_config())


def read_records(w: RunWriter) -> list[RunRecord]:
    text = (w.run_dir / "records.jsonl").read_text()
    return [RunRecord.model_validate_json(x) for x in text.splitlines()]


def test_stage_writes_one_line(writer):
    with writer.stage("layout", "ch01_p01_s01"):
        pass
    lines = (writer.run_dir / "records.jsonl").read_text().splitlines()
    assert len(lines) == 1 and RunRecord.model_validate_json(lines[0]).status == "ok"


def test_error_stage_recorded_and_reraised(writer):
    with pytest.raises(RuntimeError), writer.stage("flats"):
        raise RuntimeError("boom")
    rec = read_records(writer)[0]
    assert rec.status == "error" and "boom" in (rec.error or "")


def test_cost_filled(writer):
    with writer.stage("critic.vqa") as d:
        d.add_llm(usage())
        d.gpu_sec = 120
    assert read_records(writer)[0].cost_usd == pytest.approx(0.0711)


def test_llm_latency_sum(writer):
    with writer.stage("x") as d:
        d.add_llm(usage(latency_ms=100))
        d.add_llm(usage(latency_ms=250))
    assert read_records(writer)[0].llm_latency_ms == 350


def test_duration_ms_recorded(writer):
    with writer.stage("x"):
        time.sleep(0.01)
    assert read_records(writer)[0].duration_ms >= 10


def test_time_gpu_syncs_mps_when_torch_present(writer, monkeypatch):
    calls: list[str] = []
    fake = types.SimpleNamespace(
        backends=types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: True)),
        mps=types.SimpleNamespace(synchronize=lambda: calls.append("sync")),
    )
    monkeypatch.setitem(sys.modules, "torch", fake)
    with writer.stage("x") as d, d.time_gpu():
        time.sleep(0.01)
    assert calls == ["sync"] and read_records(writer)[0].gpu_sec > 0


def test_time_gpu_without_torch(writer, monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)  # import raises ImportError
    with writer.stage("x") as d, d.time_gpu():
        time.sleep(0.01)
    assert read_records(writer)[0].gpu_sec > 0


def test_time_blender(writer):
    with writer.stage("x") as d, d.time_blender():
        time.sleep(0.01)
    assert read_records(writer)[0].blender_exec_ms >= 10


def test_run_id_format(writer):
    assert re.fullmatch(r"\d{8}-\d{6}-[a-z0-9-]+", writer.run_id)


def test_snapshot_files(writer):
    assert (writer.run_dir / "config_snapshot.toml").exists()
    assert (writer.run_dir / "versions.json").exists()


def test_summarise(writer):
    for s in ("a", "b", "c"):
        with writer.stage(s, "shot"):
            pass
    s = summarise(writer.run_dir)
    assert "\n" not in s and "records=3" in s and "cost_usd=" in s and "llm_calls=" in s
    assert s.startswith("records=3 ok=3 err=0 gpu_sec=")


def test_cli_summary(writer):
    with writer.stage("a"):
        pass
    r = subprocess.run(
        [sys.executable, "-m", "studio.runrec", str(writer.run_dir)],
        check=False,
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0 and "records=" in r.stdout
