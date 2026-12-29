"""Render pipeline results as a Markdown report and a self-contained HTML dashboard."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any


def _pct(x: float | None) -> str:
    return "n/a" if x is None or x != x else f"{100 * x:.1f}%"


def _table(headers: list[str], rows: list[list[Any]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def to_markdown(r: dict[str, Any]) -> str:
    md: list[str] = ["# Evaluation report: Nordwind support agent", ""]
    if ea := r.get("error_analysis"):
        md += [
            "## 1. Error analysis (Analyze)",
            "",
            f"{ea['n_traces']} synthetic traces from dimension tuples; {_pct(ea['unacceptable_rate'])} judged unacceptable. "
            f"Saturation reached: **{ea['saturated']}** (distinct failure modes after reading all traces: {ea['saturation_curve'][-1]}).",
            "",
            "**Failure taxonomy and prevalence** (from axial coding of open codes):",
            "",
            _table(
                ["Failure mode", "Traces", "Rate"],
                [[p["failure_mode"], p["count"], _pct(p["rate"])] for p in ea["prevalence"]],
            ),
            "",
            "**Unacceptable rate by scenario:**",
            "",
            _table(
                ["Scenario", "n", "Failure rate"],
                [[k, v["n"], _pct(v["failure_rate"])] for k, v in ea["by_scenario"].items()],
            ),
            "",
        ]
    if ag := r.get("agreement"):
        r1, r2 = ag["round_1_draft_rubric"], ag["round_2_after_alignment"]
        md += [
            "## 2. Inter-annotator agreement",
            "",
            "Round 1 used the draft rubric; after an alignment session on the disagreements, round 2 labelled new traces.",
            "",
            _table(
                ["Metric", "Round 1", "Round 2"],
                [
                    [
                        "Percent agreement (expert vs PM)",
                        _pct(r1["percent_agreement_expert_pm"]),
                        _pct(r2["percent_agreement_expert_pm"]),
                    ],
                    [
                        "Cohen's kappa (expert vs PM)",
                        f"{r1['cohens_kappa_expert_pm']:.2f} ({r1['interpretation']})",
                        f"{r2['cohens_kappa_expert_pm']:.2f} ({r2['interpretation']})",
                    ],
                    [
                        "Fleiss' kappa (3 raters)",
                        f"{r1['fleiss_kappa_3_raters']:.2f}",
                        f"{r2['fleiss_kappa_3_raters']:.2f}",
                    ],
                    [
                        "Krippendorff's alpha (missing labels)",
                        f"{r1['krippendorff_alpha_with_missing']:.2f}",
                        f"{r2['krippendorff_alpha_with_missing']:.2f}",
                    ],
                    [
                        "Ready for judge validation (kappa >= 0.6)",
                        r1["ready_for_judge_validation"],
                        r2["ready_for_judge_validation"],
                    ],
                ],
            ),
            "",
        ]
    if ja := r.get("judge_alignment"):
        md += [
            "## 3. LLM-as-judge alignment (faithfulness)",
            "",
            f"Model `{ja['model']}`, prompt hash `{ja['prompt_hash']}`, splits {ja['split_sizes']}.",
            "",
            *[f"- Dev, prompt {it['version']}: {it['dev']}" for it in ja.get("iterations", [])],
            f"- **Test, frozen prompt {ja['iterations'][-1]['version'] if ja.get('iterations') else ''}: {ja['test']}**",
            "",
        ]
        if ja["split_warnings"]:
            md += ["Warnings: " + "; ".join(ja["split_warnings"]), ""]
    if mo := r.get("monitoring"):
        md += [
            "## 4. Production monitoring (bias-corrected)",
            "",
            f"{mo['n_production']} production traces; LLM judges ran on a sample of {mo['n_judged']}.",
            "",
            _table(
                ["Metric", "Kind", "n", "Raw", "Estimate", "95% CI", "Alert", "Note"],
                [
                    [
                        m["name"],
                        m["kind"],
                        m["n"],
                        _pct(m["raw_rate"]),
                        _pct(m["estimate"]),
                        f"[{_pct(m['lower'])}, {_pct(m['upper'])}]",
                        "**yes**" if m["alert"] else "",
                        m["note"],
                    ]
                    for m in mo["metrics"]
                ],
            ),
            "",
            f"Simulated ground-truth faithfulness on the judged sample: {_pct(mo['true_faithfulness_rate_simulated'])} "
            f"(the corrected estimate should be close to it; the raw judge rate is biased).",
            "",
            f"Shipping decision at 85%: {mo['ship_decision_at_0.85']}",
            "",
        ]
        if mo["drift_warnings"]:
            md += ["Drift warnings: " + "; ".join(mo["drift_warnings"]), ""]
    if rag := r.get("rag"):
        cm = rag["current_metrics"]
        md += [
            "## 5. RAG evaluation",
            "",
            f"{rag['n_questions']} synthetic questions ({rag['n_hard']} hard), {rag['n_after_realism_filter']} kept after the realism filter.",
            "",
            _table(["Metric", "Value"], [[k, f"{v:.3f}"] for k, v in cm.items()]),
            "",
            "**Chunking x retriever grid (top 5 by Recall@4):**",
            "",
            _table(
                [
                    "strategy",
                    "size",
                    "overlap",
                    "method",
                    "chunks",
                    "recall@4",
                    "ndcg@4",
                    "mrr@4",
                    "context tokens",
                ],
                [
                    [
                        g["strategy"],
                        g["size"],
                        g["overlap"],
                        g["method"],
                        g["n_chunks"],
                        g.get("recall@4"),
                        g.get("ndcg@4"),
                        g.get("mrr@4"),
                        g.get("context_tokens@4"),
                    ]
                    for g in rag["grid_top5"]
                ],
            ),
            "",
            f"Worst grid cell: {rag['grid_worst']['strategy']} / size {rag['grid_worst']['size']} / {rag['grid_worst']['method']}: "
            f"recall@4 {rag['grid_worst'].get('recall@4')}, facts split by chunking {rag['grid_worst'].get('facts_split_by_chunking')}.",
            "",
            f"Easy vs hard synthetic questions, recall@4: {rag['by_hardness']['easy'].get('recall@4', 0):.3f} vs "
            f"{rag['by_hardness']['hard'].get('recall@4', 0):.3f}. Synthetic questions that reuse the chunk's wording make retrieval look "
            "better than it is; confirm with real user queries.",
            "",
            "**Retrieval vs generation attribution:**",
            "",
            _table(["Cell", "Count"], [[k, v] for k, v in rag["retrieval_vs_generation"].items()]),
            "",
            "**Context swap** (answers should change when the evidence is replaced): "
            + "; ".join(
                f"'{w['query']}' similarity {w['similarity']}{' - IGNORES CONTEXT' if w['ignores_context'] else ''}"
                for w in rag["context_swap"]
            ),
            "",
        ]
    if a := r.get("agentic"):
        md += [
            "## 6. Tool use: transition-failure heatmap",
            "",
            f"{a['n_failed']} of {a['n_traces']} traces have a first failure.",
            "",
            a["heatmap_markdown"],
            "",
            "Hotspots: "
            + "; ".join(f"{h['from']} -> {h['to']} ({h['count']})" for h in a["hotspots"]),
            "",
            "**Red team:**",
            "",
            _table(
                ["Category", "Cases", "Pass rate"],
                [[k, v["n"], _pct(v["pass_rate"])] for k, v in a["redteam"].items()],
            ),
            "",
        ]
    if m := r.get("multiturn"):
        md += [
            "## 7. Multi-turn",
            "",
            f"Session success {_pct(m['session_success_rate'])} over {m['n_sessions']} simulated sessions; "
            f"median brittleness {m['median_brittleness']} (max {m['max_brittleness']}).",
            "",
            _table(
                ["Length", "n", "Success"],
                [[k, v["n"], _pct(v["success_rate"])] for k, v in m["by_length"].items()],
            ),
            "",
        ]
    if ci := r.get("ci"):
        md += [
            "## 8. CI gate (golden set)",
            "",
            f"{ci['n_cases']} golden cases. Absolute thresholds passed: **{ci['absolute_gate_passed']}**. "
            f"Regressions vs `{ci['baseline']}`: **{len(ci['regressions_vs_baseline'])}**.",
            "",
            _table(
                ["Check", "n", "Pass rate"],
                [[k, v["n"], _pct(v["pass_rate"])] for k, v in ci["check_rates"].items()],
            ),
            "",
        ]
        if ci["absolute_failures"]:
            md += ["Threshold failures: " + "; ".join(ci["absolute_failures"]), ""]
    if c := r.get("cascade"):
        cal = c["calibration"]
        md += [
            "## 9. Judge cascade (cost)",
            "",
            f"Threshold {cal['threshold']}, proxy handles {_pct(cal['coverage'])} of calibration traces at "
            f"{_pct(cal['agreement'])} agreement. On {c['held_out_n']} held-out traces: agreement with oracle "
            f"{_pct(c['agreement_with_oracle'])}, oracle share {_pct(c['oracle_share'])}, cost ${c['cost_cascade']} vs ${c['cost_oracle_only']} oracle-only.",
            "",
        ]
    return "\n".join(md)


def to_html(r: dict[str, Any], markdown: str) -> str:
    """Tiny Markdown subset -> HTML (tables, headings, bullets, bold) plus the colour heatmap."""
    lines, out, in_table = markdown.splitlines(), [], False
    for line in lines:
        if line.startswith("|"):
            cells = [c.strip() for c in line.strip("|").split("|")]
            if set("".join(cells)) <= set("-"):
                continue
            if not in_table:
                out.append("<table>")
                in_table = True
                out.append("<tr>" + "".join(f"<th>{_inline(c)}</th>" for c in cells) + "</tr>")
            else:
                out.append("<tr>" + "".join(f"<td>{_inline(c)}</td>" for c in cells) + "</tr>")
            continue
        if in_table:
            out.append("</table>")
            in_table = False
        if line.startswith("# "):
            out.append(f"<h1>{_inline(line[2:])}</h1>")
        elif line.startswith("## "):
            out.append(f"<h2>{_inline(line[3:])}</h2>")
            if line.startswith("## 6") and r.get("agentic"):
                out.append(r["agentic"]["heatmap_html"])
        elif line.startswith("- "):
            out.append(f"<li>{_inline(line[2:])}</li>")
        elif line.strip():
            out.append(f"<p>{_inline(line)}</p>")
    if in_table:
        out.append("</table>")
    css = (
        "body{font:15px/1.5 system-ui,sans-serif;max-width:1050px;margin:24px auto;padding:0 16px;color:#1d232b}"
        "table{border-collapse:collapse;margin:8px 0 16px}td,th{border:1px solid #dde1e6;padding:4px 8px;font-size:13px}"
        "th{background:#f1f3f5;text-align:left}h2{margin-top:32px;border-bottom:2px solid #e9ecef}"
        "table.heat td{width:70px;text-align:center}code{background:#f1f3f5;padding:0 4px}"
    )
    return f"<!doctype html><html><head><meta charset='utf-8'><title>Eval report</title><style>{css}</style></head><body>{''.join(out)}</body></html>"


def _inline(s: str) -> str:
    import re

    s = html.escape(s)
    s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
    return re.sub(r"`(.+?)`", r"<code>\1</code>", s)


def write_reports(results: dict[str, Any], out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    md = to_markdown(results)
    md_path, html_path = out_dir / "report.md", out_dir / "report.html"
    md_path.write_text(md, encoding="utf-8")
    html_path.write_text(to_html(results, md), encoding="utf-8")
    return md_path, html_path
