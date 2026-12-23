"""LLM-as-a-judge for faithfulness, answer relevance and correctness (RAGAS-style), with lexical fallbacks
when no judge model is configured or its reply cannot be parsed. Use a different model family from the
agent to limit self-preference bias, and calibrate against human labels before trusting the scores."""

from __future__ import annotations

import re

from ara.evals.metrics import token_f1
from ara.llm.client import LLMClient, parse_json_object

NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")
JUDGE_SYSTEM = "You are an evaluation judge for a research assistant. Be strict and reply with JSON only."

FAITHFULNESS = """<task>faithfulness</task>
Split the ANSWER into its factual claims and count how many are directly supported by the CONTEXT.
Citation markers like [doc#1] are not claims.
<question>{question}</question>
<context>{context}</context>
<answer>{answer}</answer>
Reply as JSON: {{"supported": <int>, "total": <int>, "reason": "<one sentence>"}}"""

RELEVANCE = """<task>relevance</task>
Rate how directly the ANSWER addresses the QUESTION, from 1 (off-topic) to 5 (fully answers it).
Saying the information is unavailable counts as relevant only if that is true.
<question>{question}</question>
<answer>{answer}</answer>
Reply as JSON: {{"score": <1-5>, "reason": "<one sentence>"}}"""

CORRECTNESS = """<task>correctness</task>
Does the ANSWER state the same key facts as the REFERENCE? Extra correct detail is fine.
<question>{question}</question>
<reference>{reference}</reference>
<answer>{answer}</answer>
Reply as JSON: {{"correct": true|false, "reason": "<one sentence>"}}"""


def _words(s: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", (s or "").lower()))


class Judge:
    def __init__(self, llm: LLMClient | None):
        self.llm = llm
        self.mode = "llm" if llm else "lexical"

    def _ask(self, prompt: str) -> dict | None:
        if not self.llm:
            return None
        resp = self.llm.chat([{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": prompt}],
                             response_format={"type": "json_object"})
        return parse_json_object(resp.content)

    def faithfulness(self, question: str, answer: str, context: str) -> float | None:
        if not context.strip() or not answer.strip():
            return None
        obj = self._ask(FAITHFULNESS.format(question=question, context=context[:6000], answer=answer))
        if obj and isinstance(obj.get("total"), int) and obj["total"] > 0:
            return max(0.0, min(1.0, int(obj.get("supported", 0)) / obj["total"]))
        sents = [s for s in re.split(r"(?<=[.!?])\s+", re.sub(r"\[[^\]]+\]", "", answer)) if _words(s)]
        ctx = _words(context)
        return sum(len(_words(s) & ctx) / len(_words(s)) >= 0.5 for s in sents) / len(sents) if sents else None

    def relevance(self, question: str, answer: str) -> float | None:
        if not answer.strip():
            return 0.0
        obj = self._ask(RELEVANCE.format(question=question, answer=answer))
        if obj and isinstance(obj.get("score"), (int, float)):
            return (max(1.0, min(5.0, float(obj["score"]))) - 1) / 4
        q = _words(question)
        return min(1.0, len(q & _words(answer)) / len(q) * 1.5) if q else None

    def correctness(self, question: str, answer: str, reference: str) -> bool | None:
        if not reference:
            return None
        ref = reference.strip().replace(",", "")
        if NUMBER_RE.fullmatch(ref):  # numeric answers are checked exactly, no judge needed
            return any(abs(float(x) - float(ref)) < 1e-6 for x in NUMBER_RE.findall((answer or "").replace(",", "")))
        obj = self._ask(CORRECTNESS.format(question=question, reference=reference, answer=answer))
        if obj and isinstance(obj.get("correct"), bool):
            return obj["correct"]
        return token_f1(answer, reference) >= 0.4 or normalize_contains(answer, reference)


def normalize_contains(answer: str, reference: str) -> bool:
    ref = _words(reference)
    return bool(ref) and len(ref & _words(answer)) / len(ref) >= 0.6
