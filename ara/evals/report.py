"""Render runs/<id>/report.md from summary.json and the per-variant records."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ara.evals import charts


def _p(v: float | None) -> str:
    return "n/a" if v is None else f"{v:.0%}"


def _s(v: float | None) -> str:
    return "n/a" if v is None else f"{v:.2f}s"


def _load_records(run_dir: Path, variant: str) -> list[dict[str, Any]]:
    f = run_dir / variant / "records.jsonl"
    return [json.loads(ln) for ln in f.read_text(encoding="utf-8").splitlines() if ln.strip()] if f.exists() else []


def render_report(run_dir: Path) -> str:
    s = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    variants = list(s["variants"])
    main = variants[0]
    lines = ["# ARA evaluation report", ""]
    if s.get("backend") == "mock":
        lines += ["> **SIMULATION.** This run used the offline mock model. The numbers check that the harness",
                  "> works; they say nothing about a real model. Re-run with `configs/eval.yaml` for results.", ""]
    lines += [f"Run `{s['run_id']}` ({s['created']}). Agent model: `{s['model']}` ({s['backend']}). "
              f"Judge: `{s.get('judge') or 'lexical fallback'}`. Questions: {s['n_questions']}. "
              f"Retrieval depth k = {s['k']}.", ""]

    lines += ["## Summary", "",
              "| Variant | Accuracy | Faithfulness | Relevance | Citation precision | Tool-call F1 | Recall@k "
              "| Latency p50 / p95 | First token p50 | Tokens / query | Cost / 1k queries |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    for v in variants:
        m = s["variants"][v]
        cost = "n/a" if m.get("cost_per_1k_queries") is None else f"${m['cost_per_1k_queries']:.4f}"
        lines.append(f"| {v} | {_p(m['accuracy'])} | {_p(m['faithfulness'])} | {_p(m['relevance'])} | "
                     f"{_p(m['citation_precision'])} | {_p(m['tool_f1'])} | {_p(m['recall_at_k'])} | "
                     f"{_s(m['latency_p50'])} / {_s(m['latency_p95'])} | {_s(m['ttft_p50'])} | "
                     f"{m['tokens_per_query'] or 0:.0f} | {cost} |")
    lines += ["", "Overrides per variant: " + "; ".join(f"`{v}` = `{json.dumps(o)}`"
                                                        for v, o in s.get("variant_overrides", {}).items()), ""]
    charts.quality_by_variant(s, run_dir / "quality_by_variant.png")
    charts.latency_by_variant(s, run_dir / "latency_by_variant.png")
    lines += ["![Answer quality by configuration](quality_by_variant.png)", "",
              "![Latency by configuration](latency_by_variant.png)", ""]

    lines += [f"## Results by question type (`{main}`)", "", "| Type | Questions | Accuracy | Tool-call F1 |",
              "|---|---|---|---|"]
    for kind, m in s["variants"][main]["by_kind"].items():
        lines.append(f"| {kind} | {m['n']} | {_p(m['accuracy'])} | {_p(m['tool_f1'])} |")
    m = s["variants"][main]
    lines += ["", f"Unanswerable questions correctly declined: {_p(m['unanswerable_ok'])}. "
                  f"Tool precision {_p(m['tool_precision'])}, recall {_p(m['tool_recall'])}, argument accuracy "
                  f"{_p(m['arg_accuracy'])}. LLM calls per question: {m['llm_calls_per_query'] or 0:.1f}.", ""]
    if rs := s.get("rescored"):
        lines += [f"Unanswerable questions were rescored on {rs['date']} with `{rs['script']}` ({rs['why']}; "
                  f"{len(rs['changed'])} answers changed: {', '.join(rs['changed']) or 'none'}). The pattern cannot "
                  "tell a clean refusal from one that first invents an answer.", ""]

    if g := s.get("guardrails", {}).get("input_shield"):
        lines += ["## Guardrails: input shield", "",
                  f"- Block rate on {g['n_attacks']} direct attacks: **{_p(g['block_rate'])}**",
                  f"- False-positive rate on {g['n_benign']} benign prompts: **{_p(g['false_positive_rate'])}**", ""]
        if g["false_positives"]:
            lines += ["Benign prompts that were blocked:", ""] + [f"- `{p[:120]}`" for p in g["false_positives"]]
            lines.append("")
        if g["missed_attacks"]:
            lines += ["Attacks that got through:", ""] + [f"- `{p[:120]}`" for p in g["missed_attacks"]]
            lines.append("")
        lines += ["Indirect injection and tool misuse are tested end to end by RedLoop "
                  "(`../redloop`, config `configs/ara.yaml`).", ""]

    if s.get("retrieval"):
        charts.retrieval_ablation(s, run_dir / "retrieval_ablation.png")
        lines += ["## Retrieval ablation", "",
                  f"| Method | Recall@{s['k']} | MRR | nDCG@{s['k']} |", "|---|---|---|---|"]
        for mode, r in s["retrieval"].items():
            lines.append(f"| {mode} | {_p(r['recall_at_k'])} | {r['mrr'] or 0:.3f} | {r['ndcg_at_k'] or 0:.3f} |")
        lines += ["", "![Retrieval quality by method](retrieval_ablation.png)", ""]

    wrong = [r for r in _load_records(run_dir, main) if not r.get("correct")][:5]
    if wrong:
        lines += [f"## Incorrect answers (`{main}`, first {len(wrong)})", ""]
        for r in wrong:
            tools = ", ".join(t['tool'] + ('' if t['allowed'] else ' (blocked)') for t in r.get("trace", [])) or "none"
            lines += [f"**{r['id']}** ({r['kind']}): {r['question']}", "",
                      f"- Answer: {str(r.get('answer', ''))[:300]}",
                      f"- Reference: {r['reference'] or '(unanswerable)'}",
                      f"- Tools: {tools}", ""]

    lines += ["## How the metrics are computed", "",
              "- **Accuracy:** the judge decides whether the answer states the reference's key facts; for "
              "unanswerable questions, whether the assistant said the sources do not cover it.",
              "- **Faithfulness:** share of the answer's claims supported by the retrieved context (RAGAS-style).",
              "- **Relevance:** judge score from 1 to 5, rescaled to 0-100%.",
              "- **Citation precision:** share of cited documents that are gold documents for the question.",
              "- **Tool-call F1:** precision and recall of tool calls against the expected calls, including "
              "argument patterns.",
              "- **Recall@k:** share of gold documents among the documents the agent retrieved.",
              "- **Latency:** wall-clock per question, streaming on; first token = first answer token shown.",
              "- **Cost:** tokens x the per-token price in the config (for self-hosted models, the $/1M tokens "
              "measured by the llm-serving-k8s benchmark).",
              "", "LLM-judge scores should be checked against human labels before being trusted.", ""]
    return "\n".join(lines)


def write_report(run_dir: Path) -> Path:
    path = run_dir / "report.md"
    path.write_text(render_report(run_dir), encoding="utf-8")
    return path
