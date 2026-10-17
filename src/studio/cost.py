"""Dated price table and shadow cost (I§4): tokens x list price + gpu_sec x assumed cloud rate."""

import tomllib
from collections.abc import Sequence
from datetime import date
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from studio.config import load_config
from studio.runrec import CostBreakdown, LlmUsage


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class LlmPrice(_Model):
    """USD per million tokens."""

    input: float
    output: float
    cache_read: float
    cache_write: float
    source_url: str


class GpuRate(_Model):
    usd_per_hour: float
    note: str
    source_url: str
    source: str = ""


class PriceTable(_Model):
    id: str
    as_of: date
    llm: dict[str, LlmPrice]
    gpu: GpuRate


class UnknownModelPriceError(Exception):
    pass


def load_prices(path: Path | None = None) -> PriceTable:
    if path is None:
        cfg = load_config()
        path = cfg.paths.prices if cfg.paths.prices.is_absolute() else cfg.root / cfg.paths.prices
    with open(path, "rb") as f:
        return PriceTable.model_validate(tomllib.load(f))


def shadow_cost(llm_calls: Sequence[LlmUsage], gpu_sec: float, prices: PriceTable) -> CostBreakdown:
    llm = 0.0
    for u in llm_calls:
        p = prices.llm.get(u.model)
        if p is None:
            raise UnknownModelPriceError(u.model)
        llm += (
            u.input_tokens * p.input
            + u.output_tokens * p.output
            + u.cache_read_tokens * p.cache_read
            + u.cache_write_tokens * p.cache_write
        ) / 1e6
    gpu = gpu_sec * prices.gpu.usd_per_hour / 3600
    return CostBreakdown(llm_usd=llm, gpu_usd=gpu, total_usd=llm + gpu, price_table_id=prices.id)
