"""Run records (I§4). Task 6 holds only the cost-related models; Task 7 extends this file."""

from pydantic import BaseModel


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
