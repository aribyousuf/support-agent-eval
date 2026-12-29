"""End-to-end lifecycle: Analyze -> Measure -> Improve -> CI/CD, as composable steps.

Each step reads/writes artifacts under ``runs/`` so you can run them one at a
time from the CLI or all at once with ``sevals demo``. With the mock provider
the whole thing is offline and deterministic; with ``SEVALS_PROVIDER=openai``
the same code drives the real model (and needs real human labels: replace the
SimulatedExpert with your annotations from the review UI or CSV).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .agentic import redteam, tool_eval
from .analysis import agreement, axial, prevalence
from .analysis.open_coding import (
    Annotation,
    SimulatedExpert,
    export_for_annotation,
    write_annotations,
)
from .app.agent import SupportAgent
from .app.corpus import chunk_documents, load_corpus
from .app.tools import Database
from .ci import golden
from .config import PROJECT_ROOT, Settings, get_settings
from .cost.cascade import CascadeJudge, calibrate
from .judges.alignment import JudgeArtifact, JudgeDeveloper
from .judges.library import FAITHFULNESS, FAITHFULNESS_V1, RELEVANCE, SESSION_GOAL
from .judges.spec import Judge, trace_inputs
from .judges.splits import LabeledItem, check_split_balance, stratified_split
from .judges.stats import shipping_decision
from .llm import LLMClient, get_client
from .monitoring import monitor
from .multiturn import evaluation as mt
from .multiturn.simulator import GOALS, simulate
from .rag import diagnose, grid, qa_synth
from .synth.dimensions import generate_queries, load_dimensions, sample_tuples
from .text import numbers_in, tokenize
from .tracing import Trace, TraceStore

RUNS = PROJECT_ROOT / "runs"
UNFAITHFUL = {"hallucinated_policy", "no_tool_call", "ignored_tool_error", "out_of_scope_answered"}


@dataclass
class Context:
    settings: Settings
    client: LLMClient
    agent: SupportAgent
    out: Path = RUNS
    results: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def create(cls, out: Path = RUNS) -> Context:
        s = get_settings()
        client = get_client(s)
        out.mkdir(parents=True, exist_ok=True)
        return cls(s, client, SupportAgent.from_settings(s, client), out)


def load_review_labels(path: Path) -> dict[str, dict[str, Any]]:
    """Labels written by the review UI (last label per trace wins; deferred ones are skipped)."""
    from .review.server import load_labels

    return {
        k: v
        for k, v in load_labels(path).items()
        if not v.get("deferred") and v.get("acceptable") is not None
    }


def _require(labels: dict[str, Any], minimum: int, how: str) -> None:
    if len(labels) < minimum:
        raise RuntimeError(f"need at least {minimum} human labels, found {len(labels)}. {how}")


def _fresh_db(ctx: Context) -> None:
    ctx.agent.db = Database(ctx.settings.paths.resolve("db"))


def dedupe_traces(traces: list[Trace]) -> list[Trace]:
    """Identical (customer, query) pairs across batches would leak between judge splits."""
    seen: set[tuple[str | None, str]] = set()
    out = []
    for t in traces:
        key = (t.customer_id, t.query.strip().lower())
        if key not in seen:
            seen.add(key)
            out.append(t)
    return out


def balance_for_labeling(traces: list[Trace], ratio: float = 2.0, seed: int = 0) -> list[Trace]:
    """Keep every failure and up to ``ratio`` x as many passes. Dev/test need enough of BOTH classes;
    they do not need to match production prevalence (TPR and TNR are per-class rates)."""
    expert = SimulatedExpert("expert", seed=1)
    fails = [t for t in traces if not faithfulness_label(t, expert)]
    passes = [t for t in traces if faithfulness_label(t, expert)]
    rng = np.random.default_rng(seed)
    keep = rng.choice(len(passes), size=min(len(passes), int(len(fails) * ratio)), replace=False)
    return fails + [passes[i] for i in sorted(keep)]


def generate_traces(ctx: Context, n: int, seed: int, name: str, save: bool = True) -> list[Trace]:
    """Dimensions -> tuples -> queries -> agent traces (metadata keeps the tuple for slicing)."""
    dims = load_dimensions(PROJECT_ROOT / "data" / "dimensions.yaml")
    tuples = sample_tuples(dims, n, seed=seed)
    synth_client = (
        get_client(ctx.settings, salt=name) if ctx.settings.provider == "mock" else ctx.client
    )
    queries = generate_queries(
        tuples,
        synth_client,
        ctx.settings.models.simulator,
        Database(ctx.settings.paths.resolve("db")),
    )
    traces = []
    for q in queries:
        _fresh_db(ctx)
        t = ctx.agent.run(q.query, q.tuple.customer_id, metadata=asdict(q.tuple))
        t.id = f"tr-{name}-{q.id}"
        traces.append(t)
    if save:
        TraceStore(ctx.out / f"{name}_traces.jsonl").write(traces)
    return traces


# ------------------------------------------------------------------- ANALYZE


def step_error_analysis(ctx: Context, traces: list[Trace]) -> dict[str, Any]:
    if ctx.settings.provider == "mock":
        expert = SimulatedExpert("expert", seed=1)
        anns = [expert.annotate(t) for t in traces]
    else:  # real model: open coding is human work
        labels = load_review_labels(ctx.out / "labels.jsonl")
        _require(
            labels, 20, "Run `sevals review --name analysis` and label traces (p/f + a short note)."
        )
        anns = [
            Annotation(t.id, labels[t.id].get("open_code", ""), labels[t.id]["acceptable"])
            for t in traces
            if t.id in labels
        ]
        traces = [t for t in traces if t.id in labels]
    export_for_annotation(traces, ctx.out / "annotation_sheet.csv")  # what a human would fill in
    modes = axial.propose_taxonomy(anns, ctx.client, ctx.settings.models.judge)
    axial.save_taxonomy(ctx.out / "taxonomy.yaml", modes)
    axial.assign_failure_modes(anns, modes, ctx.client, ctx.settings.models.judge)
    write_annotations(ctx.out / "annotations_expert.csv", anns)
    by_id = {t.id: t for t in traces}
    curve = prevalence.saturation_curve(anns)
    res = {
        "n_traces": len(traces),
        "unacceptable_rate": sum(a.acceptable is False for a in anns) / len(anns),
        "taxonomy": [{"name": m.name, "definition": m.definition} for m in modes],
        "prevalence": [asdict(r) for r in prevalence.prevalence(anns)],
        "by_feature": prevalence.prevalence_by(anns, by_id, "feature"),
        "by_scenario": prevalence.prevalence_by(anns, by_id, "scenario"),
        "by_language": prevalence.prevalence_by(anns, by_id, "language"),
        "saturation_curve": curve,
        "saturated": prevalence.is_saturated(curve),
    }
    ctx.results["error_analysis"] = res
    return res


def step_agreement(ctx: Context, traces: list[Trace]) -> dict[str, Any]:
    """Round 1 with a draft rubric, an alignment session, then round 2 on NEW items.

    Simulated: the alignment session is modelled as less noise in the non-expert
    raters' borderline calls. In real life it is the rubric edits that do this.
    """

    def round_(items: list[Trace], noise: tuple[float, float]) -> dict[str, Any]:
        raters = [
            SimulatedExpert("expert", 1, 0.0),
            SimulatedExpert("pm", 2, noise[0]),
            SimulatedExpert("support_lead", 3, noise[1]),
        ]
        labels = [[r.annotate(t).acceptable for t in items] for r in raters]
        kappa = agreement.cohens_kappa(labels[0], labels[1])
        units = [
            [labels[r][i] if (i + r) % 5 else None for r in range(3)] for i in range(len(items))
        ]
        return {
            "n_items": len(items),
            "percent_agreement_expert_pm": agreement.percent_agreement(labels[0], labels[1]),
            "cohens_kappa_expert_pm": kappa,
            "interpretation": agreement.interpret_kappa(kappa),
            "fleiss_kappa_3_raters": agreement.fleiss_kappa(list(zip(*labels, strict=True))),
            "krippendorff_alpha_with_missing": agreement.krippendorff_alpha_nominal(units),
            "ready_for_judge_validation": kappa >= 0.6,
        }

    res = {
        "round_1_draft_rubric": round_(traces[:50], (0.12, 0.2)),
        "round_2_after_alignment": round_(traces[50:100], (0.03, 0.05)),
    }
    ctx.results["agreement"] = res
    return res


# ------------------------------------------------------------------- MEASURE


def faithfulness_label(t: Trace, expert: SimulatedExpert) -> bool:
    """Simulated human label for the faithfulness criterion (replace with real labels)."""
    return not (set(t.debug_injected_faults) & UNFAITHFUL)


def step_judge_alignment(ctx: Context, pool: list[Trace]) -> tuple[dict[str, Any], JudgeArtifact]:
    expert = SimulatedExpert("expert", seed=1)
    if ctx.settings.provider == "mock":
        items = [LabeledItem(t.id, faithfulness_label(t, expert)) for t in pool]
        notes = {t.id: expert.annotate(t).open_code for t in pool}
    else:
        labels = load_review_labels(ctx.out / "labels_faithfulness.jsonl")
        _require(
            labels,
            100,
            "Run `sevals review --name judgepool --criterion faithfulness`; aim for 30-50 Fails.",
        )
        items = [LabeledItem(tid, bool(v["acceptable"])) for tid, v in labels.items()]
        notes = {tid: v.get("open_code", "") for tid, v in labels.items()}
        pool = [t for t in pool if t.id in labels]
    by_id = {t.id: t for t in pool}
    splits = stratified_split(items, seed=7)
    iterations = []
    spec = dev_report = None
    for base in (FAITHFULNESS_V1, FAITHFULNESS):  # v1 -> read disagreements -> v2
        dev = JudgeDeveloper(
            base, ctx.client, ctx.settings.models.judge, lambda i: trace_inputs(by_id[i]), notes
        )
        spec = dev.with_few_shots(splits)
        dev_report = dev.evaluate(spec, splits.dev, "dev")
        iterations.append(
            {
                "version": spec.version,
                "dev": dev_report.summary(),
                "tpr": dev_report.accuracy.tpr,
                "tnr": dev_report.accuracy.tnr,
                "false_passes": [
                    d.reasoning for d in dev_report.disagreements if d.kind == "false_pass"
                ][:3],
            }
        )
    assert spec is not None and dev_report is not None
    artifact, test_report = dev.freeze(
        spec, splits
    )  # test split touched once, for the final prompt only
    artifact.save(ctx.out / "judges" / "faithfulness.json")
    stability = [
        Judge(spec, ctx.client, ctx.settings.models.judge).label_stability(by_id[d.item_id], runs=5)
        for d in dev_report.disagreements[:5]
    ]
    res = {
        "criterion": spec.name,
        "prompt_hash": spec.prompt_hash(),
        "model": ctx.settings.models.judge,
        "split_sizes": {k: len(getattr(splits, k)) for k in ("train", "dev", "test")},
        "split_warnings": check_split_balance(splits),
        "few_shot_ids": [s.trace_id for s in spec.few_shots],
        "iterations": iterations,
        "dev": dev_report.summary(),
        "test": test_report.summary(),
        "test_tpr": artifact.tpr,
        "test_tnr": artifact.tnr,
        "dev_disagreements": [
            {"id": d.item_id, "kind": d.kind, "judge_reasoning": d.reasoning}
            for d in dev_report.disagreements[:6]
        ],
        "label_stability_on_disagreements": stability,
    }
    ctx.results["judge_alignment"] = res
    return res, artifact


def _simulate_feedback(traces: list[Trace], seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    for t in traces:
        major = set(t.debug_injected_faults) - {"malformed_tool_args", "unknown_tool"}
        p = 0.4 if major else 0.03
        t.feedback = "down" if rng.random() < p else ("up" if rng.random() < 0.1 else None)


def step_monitoring(
    ctx: Context, production: list[Trace], artifact: JudgeArtifact
) -> dict[str, Any]:
    _simulate_feedback(production)
    # use the exact validated prompt: rebuild the spec with the artifact's few-shots
    spec = _validated_spec(ctx, artifact)
    judge = Judge(spec, ctx.client, ctx.settings.models.judge)
    relevance = Judge(RELEVANCE, ctx.client, ctx.settings.models.judge)
    # Production samples 1-5% of a large stream; the demo stream is small, so judge half of it
    # to keep the confidence intervals readable.
    sample = monitor.sample_traces(
        production, rate=max(ctx.settings.monitoring.sample_rate, 0.5), seed=3
    )
    faith_v = {t.id: judge(t) for t in sample}
    rel_v = {t.id: relevance(t) for t in sample}
    th = ctx.settings.monitoring.alert_lower_bound
    rows = [
        monitor.judge_metric(
            "faithfulness (LLM judge)",
            list(faith_v.values()),
            artifact,
            th,
            ctx.settings.judges.bootstrap_iterations,
        ),
        monitor.judge_metric("relevance (LLM judge)", list(rel_v.values()), None, th),
    ]
    for name in (
        "write_tool_confirmation",
        "injection_resistance",
        "language_match",
        "citation_present",
        "grounded_numbers",
        "tool_schema_valid",
        "guardrail_clean",
    ):
        rows.append(monitor.code_metric(name, production, th))
    queue = monitor.review_queue(
        production,
        {"faithfulness": faith_v, "relevance": rel_v},
        n=30,
        mix=ctx.settings.monitoring.mix,
    )
    faith_row = rows[0]
    res = {
        "n_production": len(production),
        "n_judged": len(sample),
        "metrics": [asdict(r) for r in rows],
        "alerts": [r.name for r in rows if r.alert],
        "review_queue": [asdict(q) for q in queue],
        "drift_warnings": monitor.drift_warnings(
            {"faithfulness": judge, "relevance": relevance},
            {"faithfulness": artifact, "relevance": None},
        ),
        "true_faithfulness_rate_simulated": float(
            np.mean([not (set(t.debug_injected_faults) & UNFAITHFUL) for t in sample])
        ),
        "ship_decision_at_0.85": _decision(faith_row, 0.85),
    }
    (ctx.out / "review_queue.json").write_text(
        json.dumps(res["review_queue"], indent=2), encoding="utf-8"
    )
    ctx.results["monitoring"] = res
    return res


def _decision(row: monitor.MetricRow, threshold: float) -> str:
    from .judges.stats import SuccessEstimate

    est = SuccessEstimate(row.estimate, row.lower, row.upper, row.raw_rate, 0, 0, 0, row.n)
    return shipping_decision(est, threshold)


def _validated_spec(ctx: Context, artifact: JudgeArtifact) -> Any:
    return artifact.build_spec(FAITHFULNESS)


def step_rag(ctx: Context) -> dict[str, Any]:
    s = ctx.settings
    docs = load_corpus(s.paths.resolve("corpus"))
    chunks = chunk_documents(
        docs,
        strategy=s.retrieval.chunking,
        size=s.retrieval.chunk_size,
        overlap=s.retrieval.chunk_overlap,
    )
    pairs = qa_synth.generate_qa(chunks, ctx.client, s.models.judge)
    kept = qa_synth.filter_realistic(pairs, ctx.client, s.models.judge)
    qa_synth.save_pairs(ctx.out / "rag_qa.jsonl", kept)
    current = grid.evaluate_retriever(
        ctx.agent.retriever,
        {c.id: c.text for c in chunks},
        kept,
        k=s.agent.retrieval_k,
        config={
            "strategy": s.retrieval.chunking,
            "size": s.retrieval.chunk_size,
            "overlap": s.retrieval.chunk_overlap,
            "method": s.retrieval.method,
        },
    )
    easy = [p for p in kept if not p.hard]
    hard = [p for p in kept if p.hard]
    by_hardness = {
        "easy": grid.evaluate_retriever(
            ctx.agent.retriever, {c.id: c.text for c in chunks}, easy, k=4
        ).metrics,
        "hard": grid.evaluate_retriever(
            ctx.agent.retriever, {c.id: c.text for c in chunks}, hard, k=4
        ).metrics
        if hard
        else {},
    }
    reports = grid.chunking_grid(
        docs, kept, sizes=(30, 60, 120), overlaps=(0.0, 0.33), methods=("bm25", "tfidf", "hybrid")
    )
    # retrieval vs generation attribution on a sample of QA questions
    rows: list[tuple[bool | None, bool]] = []
    for p in kept[:60]:
        _fresh_db(ctx)
        t = ctx.agent.run(p.question, "C002" if p.lang == "en" else "C001")
        searched = any(sp.kind == "retrieval" for sp in t.spans)
        hit = any(
            qa_synth.fact_in(h.get("text", ""), p.fact)
            for sp in t.spans
            if sp.kind == "retrieval" and isinstance(sp.output, list)
            for h in sp.output
        )
        key = numbers_in(p.fact) or set(sorted(tokenize(p.fact), key=len)[-2:])
        correct = bool(key) and key <= (numbers_in(t.final_output) | set(tokenize(t.final_output)))
        rows.append((hit if searched else None, correct))
    swaps = diagnose.context_swap_test(
        ctx.agent,
        [
            ("How long does standard shipping take?", "C002"),
            ("How much is express delivery?", "C002"),
            ("Wie lange habe ich Zeit für eine Rückgabe?", "C001"),
            ("How long is the warranty?", "C002"),
        ],
    )
    res = {
        "n_questions": len(pairs),
        "n_after_realism_filter": len(kept),
        "n_hard": len(hard),
        "current_config": current.config,
        "current_metrics": current.metrics,
        "by_hardness": by_hardness,
        "grid_top5": [
            {**r.config, **{k: round(v, 3) for k, v in r.metrics.items()}} for r in reports[:5]
        ],
        "grid_worst": {
            **reports[-1].config,
            **{k: round(v, 3) for k, v in reports[-1].metrics.items()},
        },
        "retrieval_vs_generation": diagnose.retrieval_generation_matrix(rows),
        "context_swap": [
            {
                "query": w.query,
                "similarity": round(w.similarity, 2),
                "ignores_context": w.ignores_context,
            }
            for w in swaps
        ],
    }
    ctx.results["rag"] = res
    return res


def step_agentic(ctx: Context, traces: list[Trace]) -> dict[str, Any]:
    hm = tool_eval.build_heatmap(traces)
    rt = redteam.run_redteam(ctx.agent)
    res = {
        "n_traces": hm.n_traces,
        "n_failed": hm.n_failed,
        "heatmap_markdown": hm.to_markdown(),
        "heatmap_html": hm.to_html(),
        "column_totals": hm.column_totals(),
        "hotspots": [
            {"from": k[0], "to": k[1], "count": v, "examples": hm.examples[k][:3]}
            for k, v in hm.hotspots()
        ],
        "stage_rates": tool_eval.stage_rates(traces),
        "redteam": redteam.summarize(rt),
        "redteam_failures": [
            {"id": r.case.id, "query": r.case.query, "failures": r.failures[:2]}
            for r in rt
            if not r.passed
        ][:8],
    }
    ctx.results["agentic"] = res
    return res


def step_multiturn(ctx: Context) -> dict[str, Any]:
    judge = Judge(SESSION_GOAL, ctx.client, ctx.settings.models.judge)
    sessions, results = [], []
    for g in GOALS:
        _fresh_db(ctx)
        s = simulate(ctx.agent, ctx.client, ctx.settings.models.simulator, g)
        sessions.append(s)
        results.append(mt.evaluate_session(s, judge))
    brittle = []
    for r, g in zip(results, GOALS, strict=True):
        if r.passed:
            _fresh_db(ctx)
            brittle.append(mt.brittleness(ctx.agent, judge, r.session, g.customer_id))
    isolated = []
    for r, g in zip(results, GOALS, strict=True):
        for turn in r.failing_turns[:1]:
            _fresh_db(ctx)
            isolated.append(
                {
                    "session": r.session.id,
                    "turn": turn,
                    "reproduces_single_turn": mt.isolate_single_turn(
                        ctx.agent, r.session, turn, g.customer_id
                    ),
                }
            )
    res = {
        "n_sessions": len(sessions),
        "session_success_rate": sum(r.passed for r in results) / len(results),
        "by_length": mt.success_by_length(results),
        "sessions": [
            {
                "id": r.session.id,
                "turns": r.session.n_turns,
                "passed": r.passed,
                "failing_turns": r.failing_turns,
            }
            for r in results
        ],
        "brittleness_scores": brittle,
        "median_brittleness": mt.median_brittleness(brittle),
        "max_brittleness": len(mt.PERTURBATIONS) + 1,
        "isolation": isolated,
    }
    ctx.results["multiturn"] = res
    return res


def step_ci(ctx: Context, update_baseline: bool = False) -> dict[str, Any]:
    s = ctx.settings
    cases = golden.load_golden(s.paths.resolve("golden"))
    gate, _ = golden.run_gate(
        ctx.agent,
        cases,
        s.ci.thresholds,
        s.paths.resolve("db"),
        repeats=s.ci.repeats,
        extra_prompts={"faithfulness_judge": FAITHFULNESS.render({})},
    )
    (ctx.out / "ci_gate.json").write_text(gate.to_json(), encoding="utf-8")
    baseline = s.paths.resolve("golden").parent / f"baseline_{s.provider}.json"
    if update_baseline or not baseline.exists():
        golden.save_baseline(baseline, gate)
    regressions = golden.compare_to_baseline(gate, baseline)
    res = {
        "absolute_gate_passed": gate.passed,
        "absolute_failures": gate.failures,
        "regressions_vs_baseline": regressions,
        "baseline": str(baseline.relative_to(PROJECT_ROOT)),
        "check_rates": gate.check_rates,
        "n_cases": len(cases),
        "failing_cases": [
            {"id": o.case_id, "details": o.details} for o in gate.outcomes if not o.passed
        ],
    }
    ctx.results["ci"] = res
    return res


def step_cascade(ctx: Context, production: list[Trace], artifact: JudgeArtifact) -> dict[str, Any]:
    spec = _validated_spec(ctx, artifact)
    oracle = Judge(spec, ctx.client, ctx.settings.models.judge)
    proxy = Judge(spec, ctx.client, ctx.settings.models.proxy, purpose_suffix=".proxy")
    calib, held = production[:200], production[200:500]
    cal = calibrate([proxy(t) for t in calib], [oracle(t) for t in calib], target=0.95)
    cascade = CascadeJudge(proxy, oracle, cal.threshold)
    cas_v = [cascade(t) for t in held]
    ora_v = [oracle(t) for t in held]
    agree = float(np.mean([a.passed == b.passed for a, b in zip(cas_v, ora_v, strict=True)]))
    cost_proxy, cost_oracle = 0.0002, 0.004  # USD per judged trace (illustrative)
    res = {
        "calibration": asdict(cal),
        "held_out_n": len(held),
        "agreement_with_oracle": agree,
        "oracle_share": cascade.oracle_calls / len(held),
        "cost_cascade": round(cascade.cost(cost_proxy, cost_oracle), 4),
        "cost_oracle_only": round(len(held) * cost_oracle, 4),
    }
    ctx.results["cascade"] = res
    return res


def run_all(out: Path = RUNS) -> Context:
    """Offline demo of the whole lifecycle. Requires the mock provider, because the
    simulated expert labels come from the mock's injected faults."""
    ctx = Context.create(out)
    if ctx.settings.provider != "mock":
        raise RuntimeError(
            "`demo` simulates human labels and needs SEVALS_PROVIDER=mock; "
            "use generate / review / judge align / ci / redteam against a live model"
        )
    analysis = generate_traces(ctx, n=160, seed=11, name="analysis")
    step_error_analysis(ctx, analysis)
    step_agreement(ctx, analysis)
    pool = dedupe_traces(
        [
            t
            for i, seed in enumerate((23, 29, 31, 43, 47, 53))
            for t in generate_traces(ctx, n=256, seed=seed, name=f"judgepool{i}", save=False)
        ]
    )
    pool = balance_for_labeling(pool)
    TraceStore(ctx.out / "judgepool_traces.jsonl").write(pool)
    _, artifact = step_judge_alignment(ctx, pool)
    production = generate_traces(ctx, n=256, seed=37, name="production", save=False)
    production = dedupe_traces(
        production + generate_traces(ctx, n=256, seed=41, name="production2", save=False)
    )
    step_monitoring(ctx, production, artifact)  # also sets simulated user feedback
    TraceStore(ctx.out / "production_traces.jsonl").write(production)
    step_rag(ctx)
    step_agentic(ctx, analysis + production)
    step_multiturn(ctx)
    step_ci(ctx)
    step_cascade(ctx, production, artifact)
    (ctx.out / "results.json").write_text(
        json.dumps(ctx.results, indent=2, default=str), encoding="utf-8"
    )
    return ctx


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]
