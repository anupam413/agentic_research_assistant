"""Structured output: the final answer is a JSON object validated against the ResearchAnswer schema.

* response_format() asks the server for JSON-schema constrained decoding (Ollama, vLLM and llama.cpp support
  it), JSON mode, or nothing (prompt-only), depending on llm.structured_output.
* parse_answer() validates the JSON; the agent retries once with the validation error if it fails.
* AnswerFieldStreamer extracts the "answer" string from the JSON while it is still streaming, so users see
  tokens immediately even though the model is producing a schema-constrained object.
"""

from __future__ import annotations

import contextlib
import json
import re
from typing import Any

from pydantic import ValidationError

from ara.llm.client import parse_json_object
from ara.schema import Chunk, Citation, ResearchAnswer

FINAL_INSTRUCTION = (
    "FINAL ANSWER FORMAT: reply with ONLY a JSON object with these keys, in this order: "
    '{"answer": string, "citations": [{"chunk_id": string, "quote": string}], "confidence": "high"|"medium"|"low"}. '
    "Put [chunk_id] markers after supported claims in the answer. Cite only chunk ids that appeared in tool "
    "results and copy quotes verbatim. If the sources do not contain the answer, say so and use confidence low."
)
CITE_RE = re.compile(r"\[((?:[\w.-]+#[\w-]+)|(?:web:[^\]\s]+))\]")


def response_format(mode: str) -> dict[str, Any] | None:
    if mode == "json_schema":
        return {"type": "json_schema",
                "json_schema": {"name": "ResearchAnswer", "schema": ResearchAnswer.model_json_schema()}}
    if mode == "json_object":
        return {"type": "json_object"}
    return None


def parse_answer(text: str) -> tuple[ResearchAnswer | None, str | None]:
    obj = parse_json_object(text)
    if obj is None:
        return None, "no JSON object found"
    try:
        return ResearchAnswer.model_validate(obj), None
    except ValidationError as exc:
        return None, str(exc.errors()[0].get("msg", "invalid"))


def answer_from_text(text: str, retrieved: dict[str, Chunk]) -> ResearchAnswer:
    """Fallback when the model never produced valid JSON: keep its text, turn [chunk_id] markers into citations."""
    ids = list(dict.fromkeys(m for m in CITE_RE.findall(text or "") if m in retrieved))
    return ResearchAnswer(answer=(text or "").strip(), citations=[Citation(chunk_id=i) for i in ids],
                          confidence="low")


_ESCAPES = {"n": "\n", "t": "\t", "r": "\r", "b": "\b", "f": "\f", '"': '"', "\\": "\\", "/": "/"}


class AnswerFieldStreamer:
    def __init__(self, field: str = "answer"):
        self.key_re = re.compile(rf'"{re.escape(field)}"\s*:\s*"')
        self.buf = ""
        self.pos: int | None = None
        self.done = False

    def feed(self, delta: str) -> str:
        self.buf += delta
        if self.done:
            return ""
        if self.pos is None:
            m = self.key_re.search(self.buf)
            if not m:
                return ""
            self.pos = m.end()
        out, i = [], self.pos
        while i < len(self.buf):
            ch = self.buf[i]
            if ch == "\\":
                if i + 1 >= len(self.buf):
                    break  # wait for the rest of the escape sequence
                nxt = self.buf[i + 1]
                if nxt == "u":
                    if i + 6 > len(self.buf):
                        break
                    with contextlib.suppress(json.JSONDecodeError):
                        out.append(json.loads(f'"{self.buf[i: i + 6]}"'))
                    i += 6
                    continue
                out.append(_ESCAPES.get(nxt, nxt))
                i += 2
                continue
            if ch == '"':
                self.done = True
                i += 1
                break
            out.append(ch)
            i += 1
        self.pos = i
        return "".join(out)
