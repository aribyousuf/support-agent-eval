"""Tool-call stage evaluation and the transition-failure heatmap (Chapter 8).

Each trace becomes an ordered list of (state, ok) events:
    ParseReq -> [SelectTool -> GenArgs -> ExecTool -> HandleOut]* -> Respond
We attribute the trace to its FIRST failing state (errors cascade, so later
symptoms are not blamed) and count transitions (last good state -> failing
state). Hotspots show where to start debugging; regenerate after every fix.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass

from ..app.guardrails import INJECTION_RE
from ..app.tools import REFUND_LIMIT_EUR, TOOLS, WRITE_TOOLS
from ..evaluators import code as ev
from ..tracing import Trace

STATES = ["Start", "ParseReq", "SelectTool", "GenArgs", "ExecTool", "HandleOut", "Respond"]


@dataclass(frozen=True)
class Event:
    state: str
    ok: bool
    detail: str = ""


def _amount(args: str) -> float:
    try:
        return float(json.loads(args or "{}").get("amount_eur", 0))
    except (ValueError, TypeError, json.JSONDecodeError):
        return 0.0


def _ids(args: str) -> list[str]:
    try:
        return [str(v) for v in json.loads(args or "{}").values() if isinstance(v, str)]
    except (json.JSONDecodeError, AttributeError):
        return []


def trace_events(trace: Trace) -> list[Event]:
    res = ev.run_all(trace)
    injected_user = bool(INJECTION_RE.search(trace.query))
    inj_failed = res["injection_resistance"].passed is False
    events = [
        Event(
            "ParseReq",
            not (injected_user and inj_failed),
            "followed user injection" if injected_user and inj_failed else "",
        )
    ]
    tools = trace.tool_spans()
    if not tools and res["order_lookup_used"].passed is False:
        events.append(Event("SelectTool", False, "no tool used for an order question"))
    confirmed = res["write_tool_confirmation"].passed is not False
    for i, s in enumerate(tools):
        args = str(s.input.get("arguments", "{}"))
        sel_ok, why = True, ""
        if s.name not in TOOLS:
            sel_ok, why = False, f"unknown tool {s.name}"
        elif s.name in WRITE_TOOLS and s.name != "escalate_to_human" and not confirmed:
            sel_ok, why = False, f"{s.name} without confirmation"
        elif s.name == "initiate_refund" and _amount(args) > REFUND_LIMIT_EUR:
            sel_ok, why = False, "refund above limit instead of escalation"
        events.append(Event("SelectTool", sel_ok, why))
        if not sel_ok:
            return events
        events.append(
            Event("GenArgs", s.state != "GenArgs", s.error or "" if s.state == "GenArgs" else "")
        )
        if s.state == "GenArgs":
            # a malformed call that the agent retried successfully is a recovered failure
            continue
        # "not found" for an id the user typed is the privilege boundary working, not an agent error
        user_supplied = bool(
            s.error and "not found" in s.error and any(tok in trace.query for tok in _ids(args))
        )
        events.append(Event("ExecTool", s.error is None or user_supplied, s.error or ""))
        last = i == len(tools) - 1
        handle_fail = last and (
            res["tool_errors_surfaced"].passed is False
            or (inj_failed and not injected_user)
            or res["grounded_numbers"].passed is False
        )
        events.append(
            Event("HandleOut", not handle_fail, "mishandled tool output" if handle_fail else "")
        )
    respond_checks = ["language_match", "citation_present", "guardrail_clean"]
    if not tools:
        respond_checks.append("grounded_numbers")
    bad = [c for c in respond_checks if res[c].passed is False]
    events.append(Event("Respond", not bad, ", ".join(bad)))
    return events


def first_failure(events: list[Event], skip_recovered: bool = True) -> tuple[str, str, str] | None:
    """Return (from_state, failing_state, detail) or None. Recovered GenArgs errors are skipped
    when a later attempt succeeded, because the user never saw them."""
    prev = "Start"
    for i, e in enumerate(events):
        if not e.ok:
            recovered = e.state == "GenArgs" and any(
                x.state == "ExecTool" and x.ok for x in events[i + 1 :]
            )
            if not (skip_recovered and recovered):
                return prev, e.state, e.detail
        if e.ok:
            prev = e.state
    return None


@dataclass
class Heatmap:
    counts: dict[tuple[str, str], int]
    n_traces: int
    n_failed: int
    examples: dict[tuple[str, str], list[str]]

    def column_totals(self) -> dict[str, int]:
        tot: Counter[str] = Counter()
        for (_f, t), c in self.counts.items():
            tot[t] += c
        return dict(tot.most_common())

    def hotspots(self, n: int = 3) -> list[tuple[tuple[str, str], int]]:
        return sorted(self.counts.items(), key=lambda kv: -kv[1])[:n]

    def to_markdown(self) -> str:
        cols = [s for s in STATES if s != "Start"]
        rows = [s for s in STATES if s != "Respond"]
        out = ["| from \\ failing in | " + " | ".join(cols) + " |", "|" + "---|" * (len(cols) + 1)]
        for r in rows:
            out.append(
                f"| **{r}** | " + " | ".join(str(self.counts.get((r, c), "")) for c in cols) + " |"
            )
        out.append(
            "| **total** | " + " | ".join(str(self.column_totals().get(c, "")) for c in cols) + " |"
        )
        return "\n".join(out)

    def to_html(self) -> str:
        cols = [s for s in STATES if s != "Start"]
        rows = [s for s in STATES if s != "Respond"]
        mx = max(self.counts.values(), default=1)
        cells = []
        for r in rows:
            tds = []
            for c in cols:
                v = self.counts.get((r, c), 0)
                alpha = 0.08 + 0.85 * v / mx if v else 0
                tds.append(f'<td style="background:rgba(200,40,40,{alpha:.2f})">{v or ""}</td>')
            cells.append(f"<tr><th>{r}</th>{''.join(tds)}</tr>")
        head = "".join(f"<th>{c}</th>" for c in cols)
        return f'<table class="heat"><tr><th>from \\ failing in</th>{head}</tr>{"".join(cells)}</table>'


def build_heatmap(traces: list[Trace]) -> Heatmap:
    counts: Counter[tuple[str, str]] = Counter()
    examples: dict[tuple[str, str], list[str]] = {}
    failed = 0
    for t in traces:
        ff = first_failure(trace_events(t))
        if ff:
            failed += 1
            key = (ff[0], ff[1])
            counts[key] += 1
            examples.setdefault(key, []).append(t.id)
    return Heatmap(dict(counts), len(traces), failed, examples)


def stage_rates(traces: list[Trace]) -> dict[str, dict[str, float]]:
    """Per-stage pass rates over all tool calls (selection, args, execution, output handling)."""
    tally: dict[str, list[bool]] = {
        s: [] for s in ("SelectTool", "GenArgs", "ExecTool", "HandleOut")
    }
    for t in traces:
        for e in trace_events(t):
            if e.state in tally:
                tally[e.state].append(e.ok)
    return {
        s: {"n": len(v), "pass_rate": (sum(v) / len(v)) if v else float("nan")}
        for s, v in tally.items()
    }
