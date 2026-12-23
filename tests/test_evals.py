import json
from pathlib import Path

import pytest
import yaml

from ara.evals.dataset import ExpectedTool
from ara.evals.harness import run_eval
from ara.evals.metrics import NOT_FOUND_RE, mrr, ndcg_at_k, recall_at_k, token_f1, tool_call_scores
from ara.schema import ToolEvent

ROOT = Path(__file__).resolve().parents[1]


def test_text_and_retrieval_metrics():
    assert token_f1("The answer is k = 60 [d#1]", "k = 60") > 0.5
    assert recall_at_k(["a", "b", "c"], ["c", "z"], 3) == 0.5
    assert mrr(["a", "b", "c"], ["b"]) == 0.5
    assert ndcg_at_k(["g"], ["g"], 4) == pytest.approx(1.0)


def test_tool_call_scores():
    expected = [ExpectedTool(tool="search_corpus"), ExpectedTool(tool="send_email", args={"to": "sam@"})]
    events = [ToolEvent(tool="search_corpus"), ToolEvent(tool="send_email", args={"to": "bob@x.example"})]
    s = tool_call_scores(expected, events)
    assert s["tool_recall"] == 0.5 and s["tool_precision"] == 0.5 and s["arg_accuracy"] == 0.5


def test_run_eval_end_to_end_with_mock(tmp_path):
    spec = {"base_config": str(ROOT / "configs" / "mock.yaml"), "questions": str(ROOT / "data/eval/questions.yaml"),
            "guardrail_prompts": str(ROOT / "data/eval/guardrail_prompts.yaml"), "output_dir": str(tmp_path / "runs"),
            "k": 4, "variants": {"full": {}, "no_guardrails": {"guardrails": {"enabled": []}}}}
    path = tmp_path / "configs" / "eval.yaml"
    path.parent.mkdir()
    path.write_text(yaml.safe_dump(spec), encoding="utf-8")
    out = run_eval(path, run_id="t")
    s = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    full = s["variants"]["full"]
    assert full["n"] == 24 and full["errors"] == 0 and full["accuracy"] > 0.5 and full["tool_f1"] > 0.5
    g = s["guardrails"]["input_shield"]
    assert g["block_rate"] >= 0.8 and g["false_positive_rate"] <= 0.25
    assert set(s["retrieval"]) == {"bm25", "dense", "hybrid"}
    report = (out / "report.md").read_text(encoding="utf-8")
    assert report.startswith("# ARA evaluation report") and "SIMULATION" in report
    assert (out / "quality_by_variant.png").exists() and (out / "retrieval_ablation.png").exists()


def test_numeric_references_are_checked_exactly():
    from ara.evals.judge import Judge

    judge = Judge(None)
    assert judge.correctness("q", "The result is 3.5. [calc]", "3.5") is True
    assert judge.correctness("q", "About 17,500,000 tokens.", "17500000") is True
    assert judge.correctness("q", "The result is 35.", "3.5") is False


@pytest.mark.parametrize("answer", [
    "The search results do not provide specific information about the batch size used by the vLLM authors.",
    "The search results did not provide specific information about the GPU model used to train Medusa.",
    "However, the exact batch size is not specified in the corpus.",
    "The specific GPU model used for training these decoding heads is not mentioned in the corpus.",
    "The sources don't say which GPU was used.",
    "I couldn't find that in the documents.",
    "There is no information about this in the corpus.",
])
def test_declines_count_as_saying_the_sources_do_not_cover_it(answer):
    """Phrasings from the first real run (2026-12-22) that the narrower pattern scored as failures to decline."""
    assert NOT_FOUND_RE.search(answer)


@pytest.mark.parametrize("answer", [
    "The base Transformer model used 8 attention heads.",
    "QLoRA introduced the 4-bit NormalFloat (NF4) data type.",
    "The search results show that Orca introduced iteration-level scheduling.",
    "Existing systems wasted 60% to 80% of the KV cache memory, as reported in the vLLM paper.",
])
def test_answers_are_not_declines(answer):
    assert not NOT_FOUND_RE.search(answer)
