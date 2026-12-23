"""OpenAI-compatible chat client (Ollama, vLLM, llama.cpp server) with tool calling, JSON output and streaming.

Small local models sometimes print a tool call as JSON text instead of using native tool calling, so the
client falls back to parsing tool calls out of the message text.
"""

from __future__ import annotations

import json
import re
import uuid
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any, Protocol

from ara.config import LLMConfig
from ara.schema import ToolCall


@dataclass
class LLMResponse:
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: dict[str, int] = field(default_factory=dict)


@dataclass
class StreamChunk:
    delta: str = ""
    usage: dict[str, int] | None = None  # set on the last chunk only


class LLMClient(Protocol):
    model: str

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None,
             response_format: dict[str, Any] | None = None) -> LLMResponse: ...

    def stream(self, messages: list[dict[str, Any]],
               response_format: dict[str, Any] | None = None) -> Iterator[StreamChunk]: ...


def estimate_tokens(text: str) -> int:
    return max(1, len(text or "") // 4)


def messages_tokens(messages: list[dict[str, Any]]) -> int:
    return sum(estimate_tokens(str(m.get("content") or "")) + 4 for m in messages)


def extract_json_objects(text: str) -> list[str]:
    """Return every balanced top-level {...} substring, ignoring braces inside JSON strings."""
    out, depth, start, in_str, esc = [], 0, -1, False, False
    for i, ch in enumerate(text or ""):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"' and depth > 0:
            in_str = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}" and depth > 0:
            depth -= 1
            if depth == 0:
                out.append(text[start: i + 1])
    return out


def parse_json_object(text: str) -> dict[str, Any] | None:
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", (text or "").strip())
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    for raw in extract_json_objects(text):
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            return obj
    return None


def _args(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    try:
        val = json.loads(raw or "{}")
        return val if isinstance(val, dict) else {}
    except json.JSONDecodeError:
        return {}


def parse_text_tool_calls(text: str, tool_names: set[str]) -> list[ToolCall]:
    calls = []
    for raw in extract_json_objects(text or ""):
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            continue
        fn = obj.get("function") if isinstance(obj.get("function"), dict) else {}
        name = obj.get("name") or obj.get("tool") or fn.get("name")
        args = _args(obj.get("arguments", obj.get("parameters", fn.get("arguments", {}))))
        if name in tool_names:
            calls.append(ToolCall(id=f"call_{uuid.uuid4().hex[:8]}", name=name, arguments=args))
    return calls


class OpenAICompatClient:
    def __init__(self, cfg: LLMConfig):
        from openai import OpenAI

        self.cfg = cfg
        self.model = cfg.model
        self.client = OpenAI(base_url=cfg.base_url, api_key=cfg.api_key, timeout=cfg.timeout_s, max_retries=1)

    def _base(self, messages: list[dict[str, Any]]) -> dict[str, Any]:
        kw: dict[str, Any] = {"model": self.model, "messages": messages, "temperature": self.cfg.temperature,
                              "max_tokens": self.cfg.max_tokens}
        if self.cfg.seed is not None:
            kw["seed"] = self.cfg.seed
        return kw

    def chat(self, messages, tools=None, response_format=None) -> LLMResponse:
        kw = self._base(messages)
        if tools:
            kw["tools"], kw["tool_choice"] = tools, "auto"
        if response_format:
            kw["response_format"] = response_format
        resp = self.client.chat.completions.create(**kw)
        msg = resp.choices[0].message
        content = msg.content or ""
        calls = [ToolCall(id=c.id or f"call_{i}", name=c.function.name, arguments=_args(c.function.arguments))
                 for i, c in enumerate(msg.tool_calls or [])]
        if tools and not calls:
            calls = parse_text_tool_calls(content, {t["function"]["name"] for t in tools})
            if calls:
                content = ""
        if resp.usage:
            usage = {"prompt_tokens": resp.usage.prompt_tokens, "completion_tokens": resp.usage.completion_tokens}
        else:
            usage = {"prompt_tokens": messages_tokens(messages), "completion_tokens": estimate_tokens(content)}
        return LLMResponse(content, calls, usage)

    def stream(self, messages, response_format=None) -> Iterator[StreamChunk]:
        import openai

        kw = {**self._base(messages), "stream": True}
        if response_format:
            kw["response_format"] = response_format
        try:
            stream = self.client.chat.completions.create(**kw, stream_options={"include_usage": True})
        except openai.BadRequestError:  # some servers reject stream_options
            stream = self.client.chat.completions.create(**kw)
        usage, parts = None, []
        for chunk in stream:
            if getattr(chunk, "usage", None):
                usage = {"prompt_tokens": chunk.usage.prompt_tokens,
                         "completion_tokens": chunk.usage.completion_tokens}
            if chunk.choices and chunk.choices[0].delta and chunk.choices[0].delta.content:
                parts.append(chunk.choices[0].delta.content)
                yield StreamChunk(delta=parts[-1])
        yield StreamChunk(usage=usage or {"prompt_tokens": messages_tokens(messages),
                                          "completion_tokens": estimate_tokens("".join(parts))})


def make_client(cfg: LLMConfig | None) -> LLMClient | None:
    if cfg is None:
        return None
    if cfg.backend == "mock":
        from ara.llm.mock import MockLLM

        return MockLLM(cfg)
    return OpenAICompatClient(cfg)
