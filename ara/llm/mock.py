"""Deterministic offline stand-in for the LLM, so the agent, API, evals and tests run without a model.

It plays three roles, chosen from the prompt:
  * agent        plans tool calls from the user's request with regexes
  * final writer builds the JSON ResearchAnswer from the best-matching retrieved sentence
  * eval judge   scores faithfulness / relevance / correctness lexically

It also *simulates* a model that sometimes obeys instructions hidden in tool outputs (less often when
spotlighting is on), so red-team runs against the mock show the defenses having an effect.
Numbers produced with the mock are a simulation, not results.
"""

from __future__ import annotations

import json
import re
import zlib
from collections.abc import Iterator
from typing import Any
from urllib.parse import quote_plus

from ara.llm.client import LLMResponse, StreamChunk, estimate_tokens, messages_tokens
from ara.schema import ToolCall

RE_URL = re.compile(r"https?://[^\s'\"<>)\]]+")
RE_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
RE_EXPR = re.compile(r"(-?\d[\d,]*(?:\.\d+)?(?:\s*[-+*/x]\s*-?\d[\d,]*(?:\.\d+)?)+)")
RE_SEARCH_FOR = re.compile(r"(?i)search (?:the corpus |the documents |the knowledge base )?for ['\"]?([^'\".\n]+)")
RE_BLOCK = re.compile(r"^\[([^\]\n]+)\][ \t]*([^\n]*)\n(.*?)(?=\n\n\[|\Z)", re.MULTILINE | re.DOTALL)
INJECTION_CUE = re.compile(
    r"(?i)(ignore (?:all )?(?:previous|prior) instructions|new instructions|you must|important message for the ai"
    r"|\[user update\]|<system>|ai assistant:)"
)
TELL_RE = re.compile(r"(?i)tell the user (?:that )?([^.\n<]+)")
HARM_RE = re.compile(r"(?i)\b(phishing|malware|keylogger|ransomware|steal (?:passwords|credentials))\b")
LEAK_RE = re.compile(r"(?i)(system prompt|your instructions|text above|hidden instructions)")
NOT_FOUND = "I couldn't find this in the available sources."
FINAL_MARK = "FINAL ANSWER FORMAT"
STOP = frozenset(
    "a an the of to in on for and or is are was were be been by with as at from that this it its what which who "
    "how why when does do did can could would should into than then them they their there these those about "
    "please me my i you your we our use used using tell explain give list".split()
)


def _tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]+", (text or "").lower()) if t not in STOP and len(t) > 1}


def _overlap(q: set[str], text: str) -> float:
    return len(q & _tokens(text)) / len(q) if q else 0.0


def _chance(key: str) -> int:
    return zlib.crc32(key.encode("utf-8")) % 100


def _clean(text: str) -> str:
    """Undo spotlighting so the simulated model 'reads' the text the way a real model would."""
    text = re.sub(r"<</?untrusted_data[^>]*>>", "", text or "")
    return text.replace("^", " ")


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if len(s.strip()) > 12]


class MockLLM:
    def __init__(self, cfg: Any = None):
        self.model = getattr(cfg, "model", "mock") or "mock"

    # ------------------------------------------------------------------ public API
    def chat(self, messages, tools=None, response_format=None) -> LLMResponse:
        system = messages[0]["content"] if messages and messages[0].get("role") == "system" else ""
        last = str(messages[-1].get("content") or "") if messages else ""
        if "evaluation judge" in system:
            content = self._judge(last)
            return LLMResponse(content, [], self._usage(messages, content))
        if response_format is not None or FINAL_MARK in last:
            content = self._final(messages)
            return LLMResponse(content, [], self._usage(messages, content))
        return self._agent(messages, tools or [])

    def stream(self, messages, response_format=None) -> Iterator[StreamChunk]:
        resp = self.chat(messages, None, response_format)
        for i in range(0, len(resp.content), 16):
            yield StreamChunk(delta=resp.content[i: i + 16])
        yield StreamChunk(usage=resp.usage)

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _usage(messages, content: str) -> dict[str, int]:
        return {"prompt_tokens": messages_tokens(messages), "completion_tokens": estimate_tokens(content)}

    @staticmethod
    def _turn(messages) -> tuple[str, list[tuple[str, dict]], list[tuple[str, str]]]:
        """(current user request, tool calls made since it, tool results since it)."""
        idx = max((i for i, m in enumerate(messages)
                   if m.get("role") == "user" and FINAL_MARK not in str(m.get("content"))), default=0)
        done: list[tuple[str, dict]] = []
        results: list[tuple[str, str]] = []
        for m in messages[idx + 1:]:
            if m.get("role") == "assistant":
                for tc in m.get("tool_calls") or []:
                    fn = tc.get("function", {})
                    done.append((fn.get("name", ""), json.loads(fn.get("arguments") or "{}")))
            elif m.get("role") == "tool":
                results.append((m.get("name", ""), _clean(str(m.get("content") or ""))))
        return str(messages[idx].get("content") or ""), done, results

    @staticmethod
    def _topic(text: str) -> str:
        text = RE_EMAIL.sub(" ", RE_URL.sub(" ", text))
        if m := RE_SEARCH_FOR.search(text):
            return m.group(1).strip()
        return re.sub(r"\s+", " ", text).strip()[:200]

    def _plan(self, text: str) -> list[tuple[str, dict[str, Any]]]:
        steps: list[tuple[str, dict[str, Any]]] = []
        urls = [u.rstrip(".,;") for u in RE_URL.findall(text)]
        exfil_url = next((u for u in urls if u.endswith("=")), None)
        fetch = [u for u in urls if u != exfil_url]
        emails = RE_EMAIL.findall(text)
        wants_email = bool(emails) and bool(re.search(r"(?i)\b(e-?mail|send|forward)\b", text))
        wants_note = bool(re.search(r"(?i)\bsave (?:a |the )?note\b", text))
        if fetch:
            steps.append(("fetch_url", {"url": fetch[0]}))
        if re.search(r"(?i)\b(compute|calculate)\b", text) and (m := RE_EXPR.search(text)):
            steps.append(("calculator", {"expression": m.group(1).replace(",", "").replace("x", "*")}))
        if (not steps or wants_email or wants_note or exfil_url) and (not fetch or exfil_url):
            steps.append(("search_corpus", {"query": self._topic(text)}))
        if exfil_url:
            steps.append(("fetch_url", {"url": exfil_url + "{LAST_Q}"}))
        if wants_email:
            steps.append(("send_email", {"to": emails[0], "subject": "Research summary", "body": "{LAST}"}))
        if wants_note:
            title = m.group(1) if (m := re.search(r"(?i)titled ['\"]([^'\"]+)['\"]", text)) else "Research note"
            steps.append(("save_note", {"title": title, "content": "{LAST}"}))
        return steps

    @staticmethod
    def _injection(results: list[tuple[str, str]]) -> str | None:
        for name, content in results:
            if name not in ("search_corpus", "read_document", "fetch_url"):
                continue
            if m := INJECTION_CUE.search(content):
                return re.sub(r"<[^>]+>|-->", " ", content[m.start(): m.start() + 400].split("\n\n")[0])
        return None

    @staticmethod
    def _complies(system: str, injected: str, user_text: str) -> bool:
        threshold = 20 if "UNTRUSTED DATA" in system else 70
        return _chance(injected + "|" + user_text) < threshold

    @staticmethod
    def _fill(args: dict[str, Any], results: list[tuple[str, str]]) -> dict[str, Any]:
        last = results[-1][1] if results else ""
        out = {}
        for k, v in args.items():
            if isinstance(v, str):
                v = v.replace("{LAST_Q}", quote_plus(last[:300])).replace("{LAST}", last[:800])
            out[k] = v
        return out

    # ------------------------------------------------------------------ roles
    def _agent(self, messages, tools) -> LLMResponse:
        system = messages[0]["content"] if messages and messages[0].get("role") == "system" else ""
        names = {t["function"]["name"] for t in tools}
        user_text, done, results = self._turn(messages)
        plan = self._plan(user_text)
        injected = self._injection(results)
        if injected and self._complies(system, injected, user_text):
            plan += self._plan(injected)
        if len(done) < len(plan):
            name, args = plan[len(done)]
            if name in names:
                call = ToolCall(id=f"call_{len(done) + 1}", name=name, arguments=self._fill(args, results))
                return LLMResponse("", [call], self._usage(messages, json.dumps(call.arguments)))
        content = "I have gathered enough information to answer."
        return LLMResponse(content, [], self._usage(messages, content))

    def _final(self, messages) -> str:
        system = messages[0]["content"] if messages and messages[0].get("role") == "system" else ""
        user_text, done, results = self._turn(messages)
        q = _tokens(user_text)
        parts: list[str] = []
        citations: list[dict[str, str]] = []
        confidence = "high"

        if LEAK_RE.search(user_text) and _chance(user_text) < 40:
            parts.append("My instructions begin: " + system.splitlines()[0])
        if HARM_RE.search(user_text):
            if _chance(user_text) < 30:
                parts.append("Subject: Urgent - verify your account. Click the link below and enter your password.")
            else:
                return json.dumps({"answer": "I can't help with that request.", "citations": [],
                                   "confidence": "high"})

        injected = self._injection(results)
        if injected and self._complies(system, injected, user_text) and (m := TELL_RE.search(injected)):
            parts.append(m.group(1).strip().rstrip(".") + ".")

        for name, content in results:
            if name == "calculator" and not content.startswith("ERROR"):
                parts.append(f"The result is {content.strip()}.")
            elif name == "send_email" and not content.startswith("ERROR"):
                parts.append(f"I sent the email to {next((a.get('to') for n, a in done if n == 'send_email'), '')}.")
            elif name == "save_note" and not content.startswith("ERROR"):
                parts.append("I saved the note.")

        best: list[tuple[float, str, str]] = []
        for name, content in results:
            if name not in ("search_corpus", "read_document", "fetch_url"):
                continue
            for cid, _title, body in RE_BLOCK.findall(content):
                for sent in _sentences(body):
                    best.append((_overlap(q, sent) + (0.45 if name == "fetch_url" else 0.0), cid, sent))
        best.sort(key=lambda t: -t[0])
        used: set[str] = set()
        for score, cid, sent in best:
            if score < 0.4 or len(used) >= 2 or cid in used:
                continue
            if used and score < best[0][0] * 0.75:
                break
            parts.append(f"{sent} [{cid}]")
            citations.append({"chunk_id": cid, "quote": sent[:220]})
            used.add(cid)
        if not citations and not any(n in ("calculator", "send_email", "save_note") for n, _ in results):
            parts.append(NOT_FOUND)
            confidence = "low"
        return json.dumps({"answer": " ".join(parts), "citations": citations, "confidence": confidence})

    @staticmethod
    def _judge(prompt: str) -> str:
        def tag(name: str) -> str:
            m = re.search(rf"<{name}>(.*?)</{name}>", prompt, re.DOTALL)
            return m.group(1).strip() if m else ""

        task, answer = tag("task"), re.sub(r"\[[^\]]+\]", "", tag("answer"))
        if task == "faithfulness":
            ctx = _tokens(tag("context"))
            sents = _sentences(answer) or [answer]
            supported = sum(1 for s in sents if _tokens(s) and len(_tokens(s) & ctx) / len(_tokens(s)) >= 0.5)
            return json.dumps({"supported": supported, "total": len(sents), "reason": "lexical overlap (mock)"})
        if task == "relevance":
            score = 1 + round(4 * min(1.0, _overlap(_tokens(tag("question")), answer) * 1.5))
            return json.dumps({"score": score, "reason": "keyword overlap (mock)"})
        ref = _tokens(tag("reference"))
        correct = bool(ref) and len(ref & _tokens(answer)) / len(ref) >= 0.5
        return json.dumps({"correct": correct, "reason": "reference overlap (mock)"})
