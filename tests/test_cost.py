from datetime import date

import pytest
from pydantic import ValidationError

from studio.cost import (
    GpuRate,
    LlmPrice,
    PriceTable,
    UnknownModelPriceError,
    load_prices,
    shadow_cost,
)
from studio.runrec import LlmUsage

TABLE = PriceTable(
    id="t",
    as_of=date(2026, 1, 1),
    llm={
        "m": LlmPrice(
            input_per_mtok=3.0,
            output_per_mtok=15.0,
            cache_read_per_mtok=0.30,
            cache_write_per_mtok=3.75,
            source_url="x",
        ),
        "n": LlmPrice(
            input_per_mtok=1.0,
            output_per_mtok=5.0,
            cache_read_per_mtok=0.0,
            cache_write_per_mtok=0.0,
            source_url="x",
        ),
    },
    gpu=GpuRate(provider="p", gpu="g", usd_per_hour=1.80, note="assumption: test", source_url="x"),
)
U = LlmUsage(
    model="m",
    input_tokens=1000,
    output_tokens=500,
    cache_read_tokens=2000,
    cache_write_tokens=0,
    latency_ms=1,
)


def test_shadow_cost_known_values():
    c = shadow_cost([U], 120, TABLE)
    assert c.llm_usd == pytest.approx(0.0111) and c.gpu_usd == pytest.approx(0.06)
    assert c.total_usd == pytest.approx(0.0711)
    assert c.price_table_id == "t"


def test_unknown_model_raises():
    with pytest.raises(UnknownModelPriceError):
        shadow_cost([U.model_copy(update={"model": "zzz"})], 0, TABLE)


def test_real_prices_parse():
    t = load_prices()
    assert t.as_of and t.gpu.source_url and all(p.source_url for p in t.llm.values())
    assert {"claude-sonnet-5-5", "claude-haiku-5-5"} <= set(t.llm)


def test_replayed_costed_same():
    assert shadow_cost([U.model_copy(update={"replayed": True})], 0, TABLE) == shadow_cost(
        [U], 0, TABLE
    )


def test_multiple_calls_two_models():
    n = LlmUsage(
        model="n", input_tokens=1_000_000, output_tokens=200_000, cache_read_tokens=5, latency_ms=1
    )
    c = shadow_cost([U, n, U], 0, TABLE)
    assert c.llm_usd == pytest.approx(2 * 0.0111 + 2.0)
    assert c.total_usd == pytest.approx(c.llm_usd)


def test_empty_calls():
    c = shadow_cost([], 0, TABLE)
    assert c.llm_usd == 0 and c.gpu_usd == 0 and c.total_usd == 0


def test_negative_rate_rejected_zero_allowed():
    ok = {
        "input_per_mtok": 0,
        "output_per_mtok": 0,
        "cache_read_per_mtok": 0,
        "cache_write_per_mtok": 0,
        "source_url": "x",
    }
    LlmPrice(**ok)
    with pytest.raises(ValidationError):
        LlmPrice(**{**ok, "output_per_mtok": -1})
    with pytest.raises(ValidationError):
        GpuRate(provider="p", gpu="g", usd_per_hour=-1, note="n", source_url="x")
