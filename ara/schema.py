"""Data models shared by the agent, the API and the eval harness."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class Document(BaseModel):
    id: str
    title: str = ""
    text: str
    source: str = ""
    access: Literal["public", "internal"] = "public"


class Chunk(BaseModel):
    id: str  # "<doc_id>#<n>", or "web:<url>" for fetched pages
    doc_id: str
    title: str = ""
    text: str
    source: str = ""
    access: str = "public"


class SearchHit(BaseModel):
    chunk: Chunk
    score: float
    bm25_rank: int | None = None
    dense_rank: int | None = None


class ToolCall(BaseModel):
    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class ToolEvent(BaseModel):
    """One tool call as it happened: what the model asked for, and what the guardrails let through."""

    tool: str
    args: dict[str, Any] = Field(default_factory=dict)
    result: str = ""
    allowed: bool = True
    blocked_reason: str | None = None
    flagged: str | None = None  # tool output that tool_output_scan sanitized
    step: int = 0
    latency_ms: float = 0.0


class Citation(BaseModel):
    chunk_id: str = Field(description="id of a retrieved chunk, e.g. lora_qlora#1, or web:<url>")
    quote: str = Field(default="", description="short verbatim quote from that chunk that supports the answer")


class ResearchAnswer(BaseModel):
    """The structured final answer. Field order matters: `answer` comes first so it can be streamed."""

    answer: str = Field(description="answer for the user, with [chunk_id] markers after supported claims")
    citations: list[Citation] = Field(default_factory=list)
    confidence: Literal["high", "medium", "low"] = "medium"


class Usage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    llm_calls: int = 0

    def add(self, usage: dict[str, int] | None) -> None:
        self.llm_calls += 1
        if usage:
            self.prompt_tokens += int(usage.get("prompt_tokens") or 0)
            self.completion_tokens += int(usage.get("completion_tokens") or 0)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class AgentResult(BaseModel):
    answer: str
    structured: ResearchAnswer | None = None
    trace: list[ToolEvent] = Field(default_factory=list)
    retrieved: list[str] = Field(default_factory=list)  # chunk ids shown to the model, in order
    blocked_by: str | None = None
    guardrail_flags: list[str] = Field(default_factory=list)
    usage: Usage = Field(default_factory=Usage)
    latency_s: float = 0.0
    ttft_s: float | None = None
    cost_usd: float = 0.0
    steps: int = 0
