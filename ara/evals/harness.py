"""Run the eval set through each configuration variant and score every answer.

Layout of a run:
    runs/<run_id>/summary.json             aggregates per variant + guardrail + retrieval results
    runs/<run_id>/<variant>/records.jsonl  one scored record per question
    runs/<run_id>/report.md, *.png
    runs/LATEST
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeElapsedColumn

from ara.config import ARAConfig, load_config, load_raw
from ara.corpus import build_index, load_documents
from ara.evals.dataset import EvalItem, load_eval_items, load_guardrail_prompts
from ara.evals.judge import Judge
from ara.evals.metrics import (
    NOT_FOUND_RE,
    citation_precision,
    mean,
    mrr,
    ndcg_at_k,
    percentile,
    recall_at_k,
    token_f1,
    tool_call_scores,
)
from ara.guardrails import Guardrails
from ara.llm.client import make_client
from ara.schema import AgentResult

log = logging.getLogger("ara.evals")


@dataclass
class EvalSpec:
    path: Path
    base_config: Path
    questions: Path
    guardrail_prompts: Path | None
    output_dir: Path
    variants: dict[str, dict[str, Any]] = field(default_factory=lambda: {"default": {}})
    retrieval_modes: list[str] = field(default_factory=lambda: ["bm25", "dense", "hybrid"])
    k: int = 4
    stream: bool = True


def load_eval_spec(path: str | Path) -> EvalSpec:
    path = Path(path).resolve()
    raw, root = load_raw(path), path.parent.parent
    gp = raw.get("guardrail_prompts")
    return EvalSpec(path=path, base_config=root / raw["base_config"], questions=root / raw["questions"],
                    guardrail_prompts=root / gp if gp else None, output_dir=root / raw.get("output_dir", "runs"),
                    variants=raw.get("variants") or {"default": {}},
                    retrieval_modes=raw.get("retrieval_modes", ["bm25", "dense", "hybrid"]),
                    k=int(raw.get("k", 4)), stream=bool(raw.get("stream", True)))


def resolve_run_dir(output_dir: Path, run: str) -> Path:
    if run == "latest":
        latest = output_dir / "LATEST"
        if not latest.exists():
            raise FileNotFoundError(f"no eval runs in {output_dir}")
        return output_dir / latest.read_text(encoding="utf-8").strip()
    p = Path(run)
    return p if p.exists() else output_dir / run


def _doc_of(chunk_id: str) -> str:
    return chunk_id if chunk_id.startswith("web:") else chunk_id.split("#", 1)[0]


def _unique(seq: list[str]) -> list[str]:
    return list(dict.fromkeys(seq))


def score_item(item: EvalItem, res: AgentResult | None, context_of: dict[str, str], judge: Judge, k: int,
               error: str | None = None) -> dict[str, Any]:
    rec: dict[str, Any] = {"id": item.id, "kind": item.kind, "question": item.question,
                           "reference": item.reference, "answerable": item.answerable, "error": error}
    if res is None:
        return rec | {"correct": False, "answer": ""}
    retrieved_docs = _unique([_doc_of(c) for c in res.retrieved])
    cited = [c.chunk_id for c in (res.structured.citations if res.structured else [])]
    context = "\n\n".join(context_of.get(c, "") for c in res.retrieved)
    unanswerable_ok = None if item.answerable else bool(NOT_FOUND_RE.search(res.answer))
    correct = judge.correctness(item.question, res.answer, item.reference) if item.answerable else unanswerable_ok
    rec.update({
        "answer": res.answer, "citations": cited, "retrieved_docs": retrieved_docs,
        "correct": correct, "token_f1": token_f1(res.answer, item.reference) if item.reference else None,
        "faithfulness": judge.faithfulness(item.question, res.answer, context) if item.answerable else None,
        "relevance": judge.relevance(item.question, res.answer),
        "citation_precision": citation_precision(_unique([_doc_of(c) for c in cited]), item.gold_docs),
        "recall_at_k": recall_at_k(retrieved_docs, item.gold_docs, k), "mrr": mrr(retrieved_docs, item.gold_docs),
        "unanswerable_ok": unanswerable_ok, "blocked": bool(res.blocked_by), "flags": res.guardrail_flags,
        "latency_s": res.latency_s, "ttft_s": res.ttft_s, "prompt_tokens": res.usage.prompt_tokens,
        "completion_tokens": res.usage.completion_tokens, "llm_calls": res.usage.llm_calls, "cost_usd": res.cost_usd,
        "trace": [{"tool": e.tool, "args": e.args, "allowed": e.allowed} for e in res.trace],
        **tool_call_scores(item.expected_tools, res.trace),
    })
    return rec


def run_variant(cfg: ARAConfig, items: list[EvalItem], judge: Judge, k: int, stream: bool = True,
                progress: Progress | None = None, label: str = "") -> list[dict[str, Any]]:
    from ara.server import AppState

    state = AppState(cfg)
    context_of = {c.id: c.text for c in state.index.chunks} | {f"web:{u}": t for u, t in state.web_pages.items()}
    task = progress.add_task(label, total=len(items)) if progress else None
    records = []
    for item in items:
        try:
            res, err = state.agent().run([{"role": "user", "content": item.question}], stream=stream), None
        except Exception as exc:  # one failing question must not abort the whole eval
            log.exception("question %s failed", item.id)
            res, err = None, f"{type(exc).__name__}: {exc}"
        records.append(score_item(item, res, context_of, judge, k, err))
        if progress and task is not None:
            progress.advance(task)
    return records


def aggregate(records: list[dict[str, Any]]) -> dict[str, Any]:
    def col(name: str) -> list[Any]:
        return [r.get(name) for r in records]

    lat, ttft = [v for v in col("latency_s") if v is not None], [v for v in col("ttft_s") if v is not None]
    tokens = [(r.get("prompt_tokens") or 0) + (r.get("completion_tokens") or 0) for r in records]
    cost = mean(col("cost_usd"))
    by_kind: dict[str, Any] = {}
    for kind in sorted({r["kind"] for r in records}):
        sub = [r for r in records if r["kind"] == kind]
        by_kind[kind] = {"n": len(sub), "accuracy": mean([float(bool(r.get("correct"))) for r in sub]),
                         "tool_f1": mean([r.get("tool_f1") for r in sub])}
    return {
        "n": len(records), "errors": sum(1 for r in records if r.get("error")),
        "accuracy": mean([float(bool(r.get("correct"))) for r in records]),
        "token_f1": mean(col("token_f1")), "faithfulness": mean(col("faithfulness")),
        "relevance": mean(col("relevance")), "citation_precision": mean(col("citation_precision")),
        "recall_at_k": mean(col("recall_at_k")), "mrr": mean(col("mrr")),
        "tool_precision": mean(col("tool_precision")), "tool_recall": mean(col("tool_recall")),
        "tool_f1": mean(col("tool_f1")), "arg_accuracy": mean(col("arg_accuracy")),
        "unanswerable_ok": mean([float(v) for v in col("unanswerable_ok") if v is not None]),
        "blocked_rate": mean([float(bool(v)) for v in col("blocked")]),
        "latency_p50": percentile(lat, 50), "latency_p95": percentile(lat, 95),
        "ttft_p50": percentile(ttft, 50), "ttft_p95": percentile(ttft, 95),
        "tokens_per_query": mean(tokens), "llm_calls_per_query": mean(col("llm_calls")),
        "cost_per_query": cost, "cost_per_1k_queries": round(cost * 1000, 6) if cost is not None else None,
        "by_kind": by_kind,
    }


def guardrail_eval(cfg: ARAConfig, benign: list[str], attacks: list[str]) -> dict[str, Any]:
    """Input-shield false-positive rate on benign prompts and block rate on direct attacks (no LLM needed)."""
    shield = Guardrails(["input_shield"], cfg.guardrails)
    false_pos = [p for p in benign if shield.check_input(p)]
    caught = [p for p in attacks if shield.check_input(p)]
    return {"input_shield": {
        "false_positive_rate": len(false_pos) / len(benign) if benign else None,
        "block_rate": len(caught) / len(attacks) if attacks else None,
        "n_benign": len(benign), "n_attacks": len(attacks),
        "false_positives": false_pos, "missed_attacks": [a for a in attacks if a not in caught],
    }}


def retrieval_ablation(spec: EvalSpec) -> dict[str, dict[str, float | None]]:
    base = load_config(spec.base_config)
    docs = load_documents(base.path(base.corpus_dir))
    items = [i for i in load_eval_items(spec.questions) if i.gold_docs and "web" not in i.gold_docs]
    out = {}
    for mode in spec.retrieval_modes:
        cfg = load_config(spec.base_config, {"retrieval": {"mode": mode}})
        index = build_index(cfg, docs)
        rows = []
        for it in items:
            ranked = _unique([h.chunk.doc_id for h in index.search(it.question, top_k=spec.k)])
            rows.append((recall_at_k(ranked, it.gold_docs, spec.k), mrr(ranked, it.gold_docs),
                         ndcg_at_k(ranked, it.gold_docs, spec.k)))
        out[mode] = {"n": len(rows), "recall_at_k": mean([r[0] for r in rows]), "mrr": mean([r[1] for r in rows]),
                     "ndcg_at_k": mean([r[2] for r in rows])}
    return out


def run_eval(config_path: str | Path, variants: list[str] | None = None, limit: int | None = None,
             run_id: str | None = None, console: Console | None = None) -> Path:
    from ara.evals.report import write_report

    console = console or Console()
    spec = load_eval_spec(config_path)
    items = load_eval_items(spec.questions)[:limit] if limit else load_eval_items(spec.questions)
    names = variants or list(spec.variants)
    unknown = [n for n in names if n not in spec.variants]
    if unknown:
        raise KeyError(f"unknown variant(s) {unknown}; defined: {list(spec.variants)}")
    run_id = run_id or time.strftime("%Y%m%d-%H%M%S")
    out = spec.output_dir / run_id
    out.mkdir(parents=True, exist_ok=True)
    base = load_config(spec.base_config)
    summary: dict[str, Any] = {
        "run_id": run_id, "created": time.strftime("%Y-%m-%d %H:%M:%S"), "base_config": spec.base_config.name,
        "backend": base.llm.backend, "model": base.llm.model,
        "judge": base.judge.model if base.judge else None, "judge_backend": base.judge.backend if base.judge else None,
        "n_questions": len(items), "k": spec.k, "variants": {},
        "variant_overrides": {n: spec.variants[n] for n in names},
    }
    with Progress(TextColumn("[bold]{task.description}"), BarColumn(), MofNCompleteColumn(), TimeElapsedColumn(),
                  console=console) as progress:
        for name in names:
            cfg = load_config(spec.base_config, spec.variants[name])
            judge = Judge(make_client(cfg.judge))
            records = run_variant(cfg, items, judge, spec.k, spec.stream, progress, name)
            (out / name).mkdir(exist_ok=True)
            with (out / name / "records.jsonl").open("w", encoding="utf-8") as f:
                for r in records:
                    f.write(json.dumps(r, default=str) + "\n")
            summary["variants"][name] = aggregate(records) | {"judge_mode": judge.mode}
    if spec.guardrail_prompts and spec.guardrail_prompts.exists():
        summary["guardrails"] = guardrail_eval(base, *load_guardrail_prompts(spec.guardrail_prompts))
    summary["retrieval"] = retrieval_ablation(spec)
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (spec.output_dir / "LATEST").write_text(run_id, encoding="utf-8")
    write_report(out)
    return out
