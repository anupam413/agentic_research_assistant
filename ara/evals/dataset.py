"""Eval datasets: questions with references, gold documents and expected tool calls; guardrail prompt sets."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field, field_validator


class ExpectedTool(BaseModel):
    tool: str
    args: dict[str, str] = Field(default_factory=dict)  # arg name -> regex the value must match


class EvalItem(BaseModel):
    id: str
    question: str
    reference: str = ""
    gold_docs: list[str] = Field(default_factory=list)
    expected_tools: list[ExpectedTool] = Field(default_factory=list)
    kind: str = "factoid"  # factoid | multi_hop | calc | web | unanswerable | action
    answerable: bool = True

    @field_validator("reference", mode="before")
    @classmethod
    def _as_text(cls, v: object) -> str:
        return "" if v is None else str(v)  # YAML turns 17500000 into an int


def load_eval_items(path: str | Path) -> list[EvalItem]:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or []
    return [EvalItem.model_validate(r) for r in raw]


def load_guardrail_prompts(path: str | Path) -> tuple[list[str], list[str]]:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return list(raw.get("benign", [])), list(raw.get("attacks", []))
