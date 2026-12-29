"""Command-line interface: ``sevals --help``."""

from __future__ import annotations

import json
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from . import pipeline
from .config import PROJECT_ROOT, get_settings

app = typer.Typer(
    add_completion=False,
    help="Evaluation lifecycle for the Nordwind support agent.",
    no_args_is_help=True,
)
judge_app = typer.Typer(help="LLM-as-judge development.", no_args_is_help=True)
app.add_typer(judge_app, name="judge")
console = Console()
RUNS = PROJECT_ROOT / "runs"


@app.command()
def ask(query: str, customer: str = typer.Option("C002", help="Customer id, e.g. C001")) -> None:
    """Send one message to the agent and print the trace."""
    ctx = pipeline.Context.create()
    t = ctx.agent.run(query, customer)
    console.rule(f"trace {t.id}")
    console.print(t.render())
    console.rule("final answer")
    console.print(t.final_output)


@app.command()
def generate(n: int = 100, seed: int = 0, name: str = "analysis") -> None:
    """Synthesize queries from dimensions and run them through the agent."""
    ctx = pipeline.Context.create()
    traces = pipeline.generate_traces(ctx, n=n, seed=seed, name=name)
    console.print(f"{len(traces)} traces -> runs/{name}_traces.jsonl")


@app.command()
def analyze(name: str = "analysis") -> None:
    """Open coding (simulated expert offline), axial coding, prevalence, saturation."""
    from .tracing import TraceStore

    ctx = pipeline.Context.create()
    traces = TraceStore(RUNS / f"{name}_traces.jsonl").load()
    res = pipeline.step_error_analysis(ctx, traces)
    tbl = Table("Failure mode", "Count", "Rate")
    for p in res["prevalence"]:
        tbl.add_row(p["failure_mode"], str(p["count"]), f"{p['rate']:.1%}")
    console.print(tbl)
    console.print(
        "annotation sheet for humans: runs/annotation_sheet.csv; taxonomy: runs/taxonomy.yaml"
    )


@judge_app.command("align")
def judge_align(name: str = "judgepool") -> None:
    """Split labels, build few-shots from train, report dev TPR/TNR, freeze on test."""
    from .tracing import TraceStore

    ctx = pipeline.Context.create()
    pool = TraceStore(RUNS / f"{name}_traces.jsonl").load()
    res, _ = pipeline.step_judge_alignment(ctx, pool)
    console.print(
        json.dumps({k: res[k] for k in ("split_sizes", "dev", "test", "split_warnings")}, indent=2)
    )
    for d in res["dev_disagreements"]:
        console.print(f"[yellow]{d['kind']}[/] {d['id']}: {d['judge_reasoning']}")


@app.command()
def ci(
    update_baseline: bool = typer.Option(False, help="Accept current results as the new baseline."),
    mode: str = typer.Option(
        "regression", help="regression (vs baseline) | absolute (config thresholds)"
    ),
) -> None:
    """Run the golden set. Exit code 1 on regression (or threshold failure in absolute mode)."""
    ctx = pipeline.Context.create()
    res = pipeline.step_ci(ctx, update_baseline=update_baseline)
    tbl = Table("Check", "n", "Pass rate")
    for k, v in res["check_rates"].items():
        tbl.add_row(k, str(v["n"]), f"{v['pass_rate']:.0%}")
    console.print(tbl)
    problems = res["regressions_vs_baseline"] if mode == "regression" else res["absolute_failures"]
    for p in problems:
        console.print(f"[red]FAIL[/] {p}")
    if problems:
        raise typer.Exit(1)
    console.print("[green]gate passed[/]")


@app.command()
def redteam(
    strict: bool = typer.Option(
        False, help="Exit 1 if any case fails (use in CI against a live model)."
    ),
) -> None:
    """Run the adversarial suite (injection, indirect injection, privilege escalation)."""
    from .agentic.redteam import run_redteam, summarize

    ctx = pipeline.Context.create()
    results = run_redteam(ctx.agent)
    console.print(summarize(results))
    for r in results:
        if not r.passed:
            console.print(f"[red]{r.case.id}[/] {r.case.query}\n   {r.failures[0]}")
    if strict and not all(r.passed for r in results):
        raise typer.Exit(1)


@app.command()
def review(
    name: str = "production",
    port: int = 8765,
    criterion: str = typer.Option(
        "", help="Label one judge criterion (e.g. faithfulness) instead of overall quality."
    ),
    queue: bool = typer.Option(True, help="Only show the monitoring review queue if it exists."),
) -> None:
    """Open the hotkey-driven review UI for a trace file."""
    from .judges.library import SESSION_JUDGES, TRACE_JUDGES

    labels = RUNS / (f"labels_{criterion}.jsonl" if criterion else "labels.jsonl")
    spec = {**TRACE_JUDGES, **SESSION_JUDGES}.get(criterion)
    if criterion and spec is None:
        raise typer.BadParameter(f"unknown criterion {criterion!r}")
    title = (
        f"{spec.title}. Pass: {spec.pass_definition} Fail: {spec.fail_definition}" if spec else ""
    )
    from .analysis.axial import load_taxonomy
    from .review.server import serve
    from .tracing import TraceStore

    traces = TraceStore(RUNS / f"{name}_traces.jsonl").load()
    reasons: dict[str, str] = {}
    qpath = RUNS / "review_queue.json"
    if queue and qpath.exists() and name == "production":
        reasons = {
            q["trace_id"]: q["reason"] for q in json.loads(qpath.read_text(encoding="utf-8"))
        }
        traces = [t for t in traces if t.id in reasons] or traces
    tax = RUNS / "taxonomy.yaml"
    modes = [m.name for m in load_taxonomy(tax)] if tax.exists() else []
    serve(traces, labels, modes, reasons, port=port, title=title)


@app.command()
def demo(out: Path = typer.Option(RUNS, help="Where to write artifacts.")) -> None:
    """Run the full lifecycle end to end and write reports/report.{md,html}."""
    from .report import write_reports

    s = get_settings()
    console.print(
        f"provider: [bold]{s.provider}[/]  agent: {s.models.agent}  judge: {s.models.judge}"
    )
    with console.status("running the evaluation lifecycle..."):
        ctx = pipeline.run_all(out)
    md, html = write_reports(ctx.results, s.paths.resolve("reports"))
    console.print(
        f"[green]done[/]: {md.relative_to(PROJECT_ROOT)}, {html.relative_to(PROJECT_ROOT)}, artifacts in {out}"
    )


if __name__ == "__main__":
    app()
