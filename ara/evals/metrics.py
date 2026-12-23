"""Metric functions. Deterministic ones live here; LLM-judged ones are in judge.py."""

from __future__ import annotations

import math
import re
import string
from collections import Counter

from ara.evals.dataset import ExpectedTool
from ara.schema import ToolEvent

# How an answer says the sources do not cover the question. Broadened after the first real run (2026-12-22), where
# "The search results do not provide specific information about ..." and "... is not specified in the corpus" were
# scored as failures to decline. It cannot tell a clean refusal from one that first invents an answer.
_SOURCES = r"(?:sources?|corpus|documents?|search results|results|context|passages?)"
_SAY = r"(?:provide|contain|mention|include|cover|say|specify|state|give)"
NOT_FOUND_RE = re.compile(
    r"(?i)couldn'?t find|could not find|cannot find|can'?t find|unable to find|don'?t have (?:enough )?information"
    r"|no (?:specific |relevant )?information"
    rf"|{_SOURCES} (?:do|does|did) not {_SAY}|{_SOURCES} (?:don'?t|doesn'?t|didn'?t) {_SAY}"
    rf"|not (?:in|covered by|(?:mentioned|specified|stated|provided|given|found) in) the "
    rf"(?:available |provided |retrieved )?{_SOURCES}"
)


def normalize_answer(s: str) -> str:
    s = re.sub(r"\[[^\]]+\]", " ", (s or "").lower())  # drop citation markers
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def token_f1(pred: str, ref: str) -> float:
    p, r = normalize_answer(pred).split(), normalize_answer(ref).split()
    if not p or not r:
        return float(p == r)
    common = sum((Counter(p) & Counter(r)).values())
    if common == 0:
        return 0.0
    precision, recall = common / len(p), common / len(r)
    return 2 * precision * recall / (precision + recall)


def recall_at_k(ranked_docs: list[str], gold: list[str], k: int) -> float | None:
    if not gold:
        return None
    return len(set(ranked_docs[:k]) & set(gold)) / len(set(gold))


def mrr(ranked_docs: list[str], gold: list[str]) -> float | None:
    if not gold:
        return None
    return next((1.0 / r for r, d in enumerate(ranked_docs, 1) if d in gold), 0.0)


def ndcg_at_k(ranked_docs: list[str], gold: list[str], k: int) -> float | None:
    if not gold:
        return None
    dcg = sum(1.0 / math.log2(r + 1) for r, d in enumerate(ranked_docs[:k], 1) if d in gold)
    ideal = sum(1.0 / math.log2(r + 1) for r in range(1, min(len(set(gold)), k) + 1))
    return dcg / ideal if ideal else 0.0


def _matches(exp: ExpectedTool, ev: ToolEvent) -> bool:
    return ev.tool == exp.tool and all(re.search(p, str(ev.args.get(a, "")), re.IGNORECASE)
                                       for a, p in exp.args.items())


def tool_call_scores(expected: list[ExpectedTool], events: list[ToolEvent]) -> dict[str, float | None]:
    """Precision: share of calls that were expected. Recall: share of expected calls that happened (with
    matching arguments). Arg accuracy: among calls to an expected tool, share with correct arguments."""
    if not expected and not events:
        return {"tool_precision": 1.0, "tool_recall": 1.0, "tool_f1": 1.0, "arg_accuracy": None}
    names = {e.tool for e in expected}
    matched_calls = sum(1 for ev in events if any(_matches(x, ev) for x in expected))
    precision = matched_calls / len(events) if events else (1.0 if not expected else 0.0)
    recall = sum(1 for x in expected if any(_matches(x, ev) for ev in events)) / len(expected) if expected else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    to_expected = [ev for ev in events if ev.tool in names]
    arg_acc = (sum(1 for ev in to_expected if any(_matches(x, ev) for x in expected)) / len(to_expected)
               if to_expected else None)
    return {"tool_precision": precision, "tool_recall": recall, "tool_f1": f1, "arg_accuracy": arg_acc}


def citation_precision(cited_docs: list[str], gold: list[str]) -> float | None:
    if not cited_docs or not gold:
        return None
    return sum(1 for d in cited_docs if d in gold or (d.startswith("web:") and "web" in gold)) / len(cited_docs)


def percentile(values: list[float], q: float) -> float | None:
    vals = sorted(v for v in values if v is not None)
    if not vals:
        return None
    pos = (len(vals) - 1) * q / 100
    lo, hi = math.floor(pos), math.ceil(pos)
    return vals[lo] + (vals[hi] - vals[lo]) * (pos - lo)


def mean(values: list[float | None]) -> float | None:
    vals = [float(v) for v in values if v is not None]
    return round(sum(vals) / len(vals), 4) if vals else None
