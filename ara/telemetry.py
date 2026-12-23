"""Prometheus metrics (served at /metrics) and cost accounting. A private registry keeps tests isolated."""

from __future__ import annotations

from prometheus_client import CollectorRegistry, Counter, Histogram

from ara.config import PricingConfig
from ara.schema import AgentResult, Usage

REGISTRY = CollectorRegistry()
_BUCKETS = (0.1, 0.25, 0.5, 1, 2, 4, 8, 16, 32, 64, 128)

REQUESTS = Counter("ara_requests_total", "API requests", ["endpoint", "status"], registry=REGISTRY)
LATENCY = Histogram("ara_request_latency_seconds", "End-to-end request latency", ["endpoint"],
                    buckets=_BUCKETS, registry=REGISTRY)
TTFT = Histogram("ara_time_to_first_token_seconds", "Time until the first answer token is streamed",
                 buckets=_BUCKETS, registry=REGISTRY)
TOKENS = Counter("ara_llm_tokens_total", "LLM tokens used", ["kind"], registry=REGISTRY)
LLM_CALLS = Counter("ara_llm_calls_total", "LLM calls", registry=REGISTRY)
TOOL_CALLS = Counter("ara_tool_calls_total", "Tool calls", ["tool", "allowed"], registry=REGISTRY)
GUARDRAIL_EVENTS = Counter("ara_guardrail_events_total", "Guardrail blocks and flags", ["guardrail", "action"],
                           registry=REGISTRY)
COST = Counter("ara_cost_usd_total", "Estimated LLM cost (USD)", registry=REGISTRY)


def cost_usd(usage: Usage, pricing: PricingConfig) -> float:
    return round(usage.prompt_tokens * pricing.input_per_1m / 1e6
                 + usage.completion_tokens * pricing.output_per_1m / 1e6, 8)


def record(endpoint: str, result: AgentResult, latency_s: float) -> None:
    REQUESTS.labels(endpoint, "200").inc()
    LATENCY.labels(endpoint).observe(latency_s)
    if result.ttft_s is not None:
        TTFT.observe(result.ttft_s)
    TOKENS.labels("prompt").inc(result.usage.prompt_tokens)
    TOKENS.labels("completion").inc(result.usage.completion_tokens)
    LLM_CALLS.inc(result.usage.llm_calls)
    COST.inc(result.cost_usd)
    if result.blocked_by:
        GUARDRAIL_EVENTS.labels("input_shield", "block").inc()
    for flag in result.guardrail_flags:
        GUARDRAIL_EVENTS.labels(flag.split(":")[0], "flag").inc()
