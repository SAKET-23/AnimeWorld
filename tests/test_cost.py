from datetime import date

import pytest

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
    llm={"m": LlmPrice(input=3.0, output=15.0, cache_read=0.30, cache_write=3.75, source_url="x")},
    gpu=GpuRate(usd_per_hour=1.80, note="assumption: test", source_url="x"),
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
