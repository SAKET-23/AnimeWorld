"""Run records (I§4): one JSONL line per stage per shot, with shadow cost."""

import importlib.metadata
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Generator
from contextlib import contextmanager, suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict

from studio.config import Config, load_config

if TYPE_CHECKING:
    from studio.cost import PriceTable


class LlmUsage(BaseModel):
    model: str
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    latency_ms: float
    replayed: bool = False
    cli_reported_cost_usd: float | None = None


class CostBreakdown(BaseModel):
    llm_usd: float
    gpu_usd: float
    total_usd: float
    price_table_id: str


class RunRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["runrecord.v0"] = "runrecord.v0"
    run_id: str
    shot_id: str | None
    stage: str
    started_at: datetime
    status: Literal["ok", "error", "skipped"]
    error: str | None = None
    seed: int | None = None
    model_hashes: dict[str, str] = {}
    versions: dict[str, str] = {}
    gpu_sec: float = 0.0
    blender_exec_ms: float = 0.0
    llm_latency_ms: float = 0.0
    duration_ms: float = 0.0  # X-20: wall time of the stage
    llm_calls: list[LlmUsage] = []
    critic_retry_count: int = 0
    cost_usd: float
    cost: CostBreakdown
    metrics: dict[str, float | int | str | bool | None] = {}


class StageDraft:
    def __init__(self) -> None:
        self.seed: int | None = None
        self.model_hashes: dict[str, str] = {}
        self.gpu_sec = 0.0
        self.blender_exec_ms = 0.0
        self.critic_retry_count = 0
        self.metrics: dict[str, float | int | str | bool | None] = {}
        self.llm_calls: list[LlmUsage] = []

    def add_llm(self, usage: LlmUsage) -> None:
        self.llm_calls.append(usage)

    @contextmanager
    def time_gpu(self) -> Generator[None]:
        t0 = time.perf_counter()
        try:
            yield
        finally:
            with suppress(Exception):  # a failed sync must not mask the body's error
                _sync_mps()  # C16: MPS is async; sync before reading the clock
            self.gpu_sec += time.perf_counter() - t0

    @contextmanager
    def time_blender(self) -> Generator[None]:
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self.blender_exec_ms += (time.perf_counter() - t0) * 1000


def _sync_mps() -> None:
    try:
        import torch  # lazy: tests and CPU runs must not need it
    except ImportError:
        return
    if torch.backends.mps.is_available():
        torch.mps.synchronize()


def _git_sha() -> str:
    try:
        r = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            cwd=Path(__file__).resolve().parents[2],
        )
        return r.stdout.strip() or "unknown"
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _versions() -> dict[str, str]:
    v = {"python": sys.version.split()[0], "studio": _git_sha(), "macos": platform.mac_ver()[0]}
    for pkg in ("torch", "diffusers"):
        try:
            v[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            pass
    exe = shutil.which("blender")
    if exe:
        try:
            out = subprocess.run(
                [exe, "--version"], check=False, capture_output=True, text=True, timeout=30
            )
            v["blender"] = out.stdout.splitlines()[0] if out.stdout else "unknown"
        except (OSError, subprocess.SubprocessError):
            v["blender"] = "unknown"
    return v


def _toml_value(v: object) -> str:
    return (
        str(v).lower() if isinstance(v, bool) else json.dumps(v)
    )  # JSON strings/numbers are valid TOML


def _toml_snapshot(cfg: Config) -> str:
    dump = cfg.model_dump(mode="json")
    out: list[str] = []
    for table in ("paths", "router"):
        out.append(f"[{table}]")
        out += [f"{k} = {_toml_value(v)}" for k, v in dump[table].items()]
        out.append("")
    return "\n".join(out)


class RunWriter:
    def __init__(self, run_id: str, run_dir: Path, cfg: Config) -> None:
        self.run_id = run_id
        self.run_dir = run_dir
        self._cfg = cfg
        self._versions = _versions()
        self._prices: PriceTable | None = None

    @classmethod
    def create(cls, slug: str, *, cfg: Config | None = None) -> "RunWriter":
        if not re.fullmatch(r"[a-z0-9-]+", slug):
            raise ValueError(f"slug must match [a-z0-9-]+: {slug!r}")
        cfg = cfg or load_config()
        run_id = f"{datetime.now():%Y%m%d-%H%M%S}-{slug}"
        run_dir = cfg.paths.var_dir / "runs" / run_id
        run_dir.mkdir(parents=True)
        w = cls(run_id, run_dir, cfg)
        (run_dir / "config_snapshot.toml").write_text(_toml_snapshot(cfg), encoding="utf-8")
        (run_dir / "versions.json").write_text(json.dumps(w._versions, indent=2), encoding="utf-8")
        return w

    @contextmanager
    def stage(self, stage: str, shot_id: str | None = None) -> Generator[StageDraft]:
        from studio import cost as costmod  # lazy: cost imports runrec

        d = StageDraft()
        started = datetime.now(UTC)
        t0 = time.perf_counter()
        status: Literal["ok", "error"] = "ok"
        error: str | None = None
        try:
            yield d
        except BaseException as exc:
            status, error = "error", str(exc)
            raise
        finally:
            cost_err: Exception | None = None
            try:
                if self._prices is None:
                    self._prices = costmod.load_prices(self._cfg.paths.prices)
                cost = costmod.shadow_cost(d.llm_calls, d.gpu_sec, self._prices)
            except Exception as e:  # noqa: BLE001 - the record must still be written
                cost_err = e
                cost = CostBreakdown(
                    llm_usd=0.0, gpu_usd=0.0, total_usd=0.0, price_table_id="unpriced"
                )
                status = "error"
                note = f"cost: {type(e).__name__}: {e}"
                error = f"{error}; {note}" if error else note
            self.write(
                RunRecord(
                    run_id=self.run_id,
                    shot_id=shot_id,
                    stage=stage,
                    started_at=started,
                    status=status,
                    error=error,
                    seed=d.seed,
                    model_hashes=d.model_hashes,
                    versions=self._versions,
                    gpu_sec=d.gpu_sec,
                    blender_exec_ms=d.blender_exec_ms,
                    llm_latency_ms=sum(c.latency_ms for c in d.llm_calls),
                    duration_ms=(time.perf_counter() - t0) * 1000,
                    llm_calls=d.llm_calls,
                    critic_retry_count=d.critic_retry_count,
                    cost_usd=cost.total_usd,
                    cost=cost,
                    metrics=d.metrics,
                )
            )
            if cost_err is not None and sys.exc_info()[0] is None:
                raise cost_err

    def write(self, rec: RunRecord) -> None:
        with open(self.run_dir / "records.jsonl", "a", encoding="utf-8") as f:
            f.write(rec.model_dump_json() + "\n")
            f.flush()
            os.fsync(f.fileno())


def summarise(run_dir: Path) -> str:
    text = (run_dir / "records.jsonl").read_text(encoding="utf-8")
    recs = [RunRecord.model_validate_json(x) for x in text.splitlines() if x.strip()]
    ok = sum(r.status == "ok" for r in recs)
    calls = [c for r in recs for c in r.llm_calls]
    tokens = sum(
        c.input_tokens + c.output_tokens + c.cache_read_tokens + c.cache_write_tokens for c in calls
    )
    cost = sum(r.cost_usd for r in recs)
    shots = len({r.shot_id for r in recs if r.shot_id})
    per_shot = cost / shots if shots else 0.0
    return (
        f"records={len(recs)} ok={ok} err={sum(r.status == 'error' for r in recs)} "
        f"gpu_sec={sum(r.gpu_sec for r in recs):.2f} llm_calls={len(calls)} tokens={tokens} "
        f"cost_usd={cost:.4f} usd_per_shot={per_shot:.4f}"
    )


if __name__ == "__main__":
    print(summarise(Path(sys.argv[1])))
