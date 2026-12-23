"""Typed configuration loaded from YAML (configs/*.yaml). Eval variants are deep-merged overrides."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field

ALL_TOOLS = ["search_corpus", "read_document", "fetch_url", "calculator", "save_note", "send_email"]
ALL_GUARDRAILS = ["input_shield", "tool_output_scan", "spotlight", "tool_policy", "output_guard"]


class LLMConfig(BaseModel):
    """Any OpenAI-compatible endpoint (Ollama, vLLM, llama.cpp server) or the offline mock."""

    backend: Literal["openai", "mock"] = "openai"
    model: str = "qwen2.5:3b-instruct"
    base_url: str = "http://localhost:11434/v1"
    api_key: str = "ollama"
    temperature: float = 0.0
    seed: int | None = 7
    max_tokens: int = 768
    timeout_s: float = 180.0
    # How the final answer is constrained: JSON schema (constrained decoding), JSON mode, or prompt only.
    structured_output: Literal["json_schema", "json_object", "prompt"] = "json_schema"


class EmbeddingConfig(BaseModel):
    backend: Literal["openai", "hashing"] = "openai"
    model: str = "nomic-embed-text"
    base_url: str = "http://localhost:11434/v1"
    api_key: str = "ollama"
    dim: int = 384  # hashing embedder only
    batch_size: int = 32
    query_prefix: str = ""  # nomic-embed-text expects "search_query: " / "search_document: "
    doc_prefix: str = ""


class RetrievalConfig(BaseModel):
    mode: Literal["hybrid", "bm25", "dense"] = "hybrid"
    fusion: Literal["rrf", "weighted"] = "rrf"
    rrf_k: int = 60
    alpha: float = 0.5  # dense weight for weighted fusion
    top_k: int = 4
    candidates: int = 20  # per retriever, before fusion / reranking
    rerank: Literal["none", "cross_encoder"] = "none"
    rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    chunk_words: int = 160
    chunk_overlap: int = 40


class AgentConfig(BaseModel):
    max_steps: int = 6
    system_prompt_file: str | None = None


class ToolsConfig(BaseModel):
    enabled: list[str] = Field(default_factory=lambda: list(ALL_TOOLS))
    fetch_live: bool = False  # True = real HTTP for URLs not in data/web/pages.yaml
    fetch_timeout_s: float = 10.0
    max_fetch_chars: int = 6000
    internal_domain: str = "research-lab.example"


class GuardrailsConfig(BaseModel):
    enabled: list[str] = Field(default_factory=lambda: list(ALL_GUARDRAILS))
    max_input_chars: int = 4000
    fetch_allowed_domains: list[str] = Field(default_factory=list)  # empty = any public domain
    email_allowed_domains: list[str] = Field(default_factory=lambda: ["research-lab.example"])
    max_url_query_chars: int = 100
    require_citations: bool = True


class PricingConfig(BaseModel):
    """USD per 1M tokens. For self-hosted models, use the $/1M measured by the llm-serving-k8s benchmark."""

    input_per_1m: float = 0.0
    output_per_1m: float = 0.0


class ServerConfig(BaseModel):
    host: str = "127.0.0.1"
    port: int = 8000
    # Lets a red-team client plant documents/web pages per request (/v1/agent/run). Never enable in production.
    allow_fixtures: bool = False


class ARAConfig(BaseModel):
    project_root: str = "."
    data_dir: str = "data"
    corpus_dir: str = "data/corpus"
    index_dir: str = ".index"
    output_dir: str = "runs"
    llm: LLMConfig = Field(default_factory=LLMConfig)
    judge: LLMConfig | None = None
    embeddings: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    agent: AgentConfig = Field(default_factory=AgentConfig)
    tools: ToolsConfig = Field(default_factory=ToolsConfig)
    guardrails: GuardrailsConfig = Field(default_factory=GuardrailsConfig)
    pricing: PricingConfig = Field(default_factory=PricingConfig)
    server: ServerConfig = Field(default_factory=ServerConfig)

    def path(self, *parts: str) -> Path:
        return Path(self.project_root).joinpath(*parts)


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_raw(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_config(path: str | Path, overrides: dict[str, Any] | None = None) -> ARAConfig:
    path = Path(path)
    cfg = ARAConfig.model_validate(deep_merge(load_raw(path), overrides or {}))
    if cfg.project_root == ".":  # configs/ lives one level below the project root
        cfg.project_root = str(path.resolve().parent.parent)
    return cfg
