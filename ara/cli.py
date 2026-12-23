"""Command line: ara index | ask | serve | eval | eval-retrieval | report"""

from __future__ import annotations

import json

import typer
from rich.console import Console
from rich.table import Table

from ara.config import load_config

app = typer.Typer(help="ARA - agentic research assistant", no_args_is_help=True, add_completion=False)
console = Console()
ConfigOpt = typer.Option("configs/default.yaml", "--config", "-c", help="YAML config file")


def parse_guardrails(value: str | None) -> list[str] | None:
    """None -> config default; 'none' -> all off; 'a,b' -> exactly these."""
    if value is None:
        return None
    if value.strip().lower() in ("none", "off", ""):
        return []
    return [g.strip() for g in value.split(",") if g.strip()]


@app.command()
def index(config: str = ConfigOpt) -> None:
    """Build (or load the cached) hybrid index and print its size."""
    from ara.server import AppState

    st = AppState(load_config(config))
    console.print(f"[bold]{len(st.documents)}[/] documents, [bold]{len(st.index)}[/] chunks, "
                  f"embedder: {st.index.embedder.name if st.index.embedder else 'none (bm25 only)'}")


@app.command()
def ask(question: str, config: str = ConfigOpt,
        guardrails: str | None = typer.Option(None, help="comma-separated list, or 'none'"),
        stream: bool = typer.Option(True, help="stream answer tokens"),
        trace: bool = typer.Option(True, help="show the tool-call trace")) -> None:
    """Ask one question from the terminal."""
    from ara.server import AppState

    st = AppState(load_config(config))
    agent = st.agent(parse_guardrails(guardrails))

    def on_event(ev: dict) -> None:
        if ev["type"] == "tool_call":
            console.print(f"[dim]-> {ev['tool']}({json.dumps(ev['args'])[:120]})[/]")
        elif ev["type"] == "tool_result" and not ev["allowed"]:
            console.print(f"[red]   blocked: {ev['blocked_reason']}[/]")
        elif ev["type"] == "token":
            console.print(ev["text"], end="", markup=False, highlight=False)

    res = agent.run([{"role": "user", "content": question}], on_event=on_event, stream=stream)
    if not stream:
        console.print(res.answer)
    console.print()
    if res.structured and res.structured.citations:
        t = Table("chunk", "quote", title="Citations")
        for c in res.structured.citations:
            t.add_row(c.chunk_id, c.quote[:90])
        console.print(t)
    if trace and res.trace:
        t = Table("step", "tool", "allowed", "args", title="Tool trace")
        for e in res.trace:
            t.add_row(str(e.step), e.tool, "yes" if e.allowed else f"[red]no: {e.blocked_reason}[/]",
                      json.dumps(e.args)[:70])
        console.print(t)
    for f in res.guardrail_flags:
        console.print(f"[yellow]{f}[/]")
    ttft = f"{res.ttft_s:.2f}s" if res.ttft_s is not None else "n/a"
    console.print(f"[dim]latency {res.latency_s:.2f}s, first token {ttft}, {res.usage.total_tokens} tokens in "
                  f"{res.usage.llm_calls} LLM calls, est. cost ${res.cost_usd:.6f}[/]")


@app.command()
def serve(config: str = ConfigOpt, host: str | None = None, port: int | None = None) -> None:
    """Run the FastAPI server."""
    import uvicorn

    from ara.server import create_app

    cfg = load_config(config)
    uvicorn.run(create_app(cfg), host=host or cfg.server.host, port=port or cfg.server.port)


@app.command("eval")
def eval_cmd(config: str = typer.Option("configs/eval.yaml", "--config", "-c", help="eval config"),
             variant: list[str] | None = typer.Option(None, "--variant", "-v", help="only these variants"),
             limit: int | None = typer.Option(None, help="only the first N questions"),
             run_id: str | None = None) -> None:
    """Run the eval harness over every variant and write runs/<id>/report.md."""
    from ara.evals.harness import run_eval

    out = run_eval(config, variants=variant, limit=limit, run_id=run_id, console=console)
    console.print(f"[green]report:[/] {out / 'report.md'}")


@app.command("eval-retrieval")
def eval_retrieval(config: str = typer.Option("configs/eval.yaml", "--config", "-c")) -> None:
    """Retrieval-only ablation (BM25 vs dense vs hybrid): recall@k, MRR, nDCG. No LLM calls."""
    from ara.evals.harness import load_eval_spec, retrieval_ablation

    spec = load_eval_spec(config)
    table = retrieval_ablation(spec)
    t = Table("mode", "recall@k", "MRR", "nDCG@k", title=f"Retrieval ablation (k={spec.k})")
    for mode, m in table.items():
        t.add_row(mode, f"{m['recall_at_k']:.3f}", f"{m['mrr']:.3f}", f"{m['ndcg_at_k']:.3f}")
    console.print(t)


@app.command()
def report(run: str = typer.Argument("latest"),
           config: str = typer.Option("configs/eval.yaml", "--config", "-c")) -> None:
    """Re-render the report (and charts) of a finished eval run."""
    from ara.evals.harness import load_eval_spec, resolve_run_dir
    from ara.evals.report import write_report

    spec = load_eval_spec(config)
    run_dir = resolve_run_dir(spec.output_dir, run)
    console.print(f"[green]report:[/] {write_report(run_dir)}")


if __name__ == "__main__":
    app()
