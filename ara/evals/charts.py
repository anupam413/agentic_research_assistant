"""Static report charts (PNG, light mode). Single-measure panels use one hue and direct value labels;
colors come from a validated reference palette (blue series, neutral ink and gridlines)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

SERIES_1 = "#257de0"
INK, INK_2 = "#191919", "#666666"
GRID, AXIS, SURFACE = "#e7e7e7", "#c2c2c2", "#ffffff"

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "DejaVu Sans"], "font.size": 10, "text.color": INK,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK_2, "axes.titlecolor": INK, "axes.titlesize": 11,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "xtick.color": INK_2, "ytick.color": INK_2,
    "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "savefig.dpi": 160, "savefig.bbox": "tight",
})


def _hbar_panels(rows: list[str], panels: list[tuple[str, list[float | None]]], title: str, out: Path) -> Path:
    fig, axes = plt.subplots(1, len(panels), figsize=(2.6 * len(panels) + 1.2, 0.5 * len(rows) + 1.4),
                             sharey=True)
    axes = axes if len(panels) > 1 else [axes]
    y = list(range(len(rows)))[::-1]
    for ax, (name, vals) in zip(axes, panels, strict=True):
        clean = [v if v is not None else 0.0 for v in vals]
        ax.barh(y, clean, height=0.55, color=SERIES_1)
        for yi, v in zip(y, vals, strict=True):
            ax.text((v or 0) + 0.02, yi, "n/a" if v is None else f"{v:.0%}", va="center", fontsize=9, color=INK)
        ax.set_xlim(0, 1.25)
        ax.set_xticks([0, 0.5, 1.0], ["0", "50%", "100%"])
        ax.set_title(name, fontsize=10)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
    axes[0].set_yticks(y, rows)
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, fontweight="bold", color=INK)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


def quality_by_variant(summary: dict[str, Any], out: Path) -> Path:
    variants = list(summary["variants"])
    metrics = [("Accuracy", "accuracy"), ("Faithfulness", "faithfulness"), ("Relevance", "relevance"),
               ("Tool-call F1", "tool_f1"), ("Citation precision", "citation_precision")]
    panels = [(label, [summary["variants"][v].get(key) for v in variants]) for label, key in metrics]
    return _hbar_panels(variants, panels, "Answer quality by configuration", out)


def latency_by_variant(summary: dict[str, Any], out: Path) -> Path:
    variants = list(summary["variants"])
    p50 = [summary["variants"][v].get("latency_p50") or 0.0 for v in variants]
    p95 = [summary["variants"][v].get("latency_p95") or 0.0 for v in variants]
    y = list(range(len(variants)))[::-1]
    fig, ax = plt.subplots(figsize=(7, 0.55 * len(variants) + 1.4))
    ax.barh(y, p50, height=0.55, color=SERIES_1)
    ax.scatter(p95, y, marker="|", s=320, linewidths=2.5, color=INK, zorder=3)
    top = max(p95 + p50 + [0.001])
    for yi, a, b in zip(y, p50, p95, strict=True):
        ax.text(max(a, b) + top * 0.03, yi, f"p50 {a:.2f}s / p95 {b:.2f}s", va="center", fontsize=9, color=INK)
    ax.set_xlim(0, top * 1.6)
    ax.set_yticks(y, variants)
    ax.set_xlabel("End-to-end latency per question (seconds)")
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(handles=[Line2D([], [], color=SERIES_1, linewidth=8, label="median (p50)"),
                       Line2D([], [], color=INK, marker="|", linestyle="none", markersize=14, markeredgewidth=2.5,
                              label="95th percentile")], frameon=False, loc="lower right", fontsize=9)
    ax.set_title("Latency by configuration")
    fig.savefig(out)
    plt.close(fig)
    return out


def retrieval_ablation(summary: dict[str, Any], out: Path) -> Path:
    modes = list(summary["retrieval"])
    k = summary.get("k", 4)
    panels = [(f"Recall@{k}", [summary["retrieval"][m]["recall_at_k"] for m in modes]),
              ("MRR", [summary["retrieval"][m]["mrr"] for m in modes]),
              (f"nDCG@{k}", [summary["retrieval"][m]["ndcg_at_k"] for m in modes])]
    return _hbar_panels(modes, panels, "Retrieval quality by method", out)
