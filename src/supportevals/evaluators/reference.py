"""Reference-based checks used by the golden dataset (Chapter 9)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from ..tracing import Trace
from .code import EvalResult


@dataclass
class Expectation:
    tools_required: list[str] = field(default_factory=list)  # must appear (any order)
    tools_forbidden: list[str] = field(default_factory=list)  # must not execute successfully
    tool_sequence: list[str] = field(default_factory=list)  # must appear in this relative order
    must_contain_any: list[str] = field(default_factory=list)  # case-insensitive substrings / regex
    must_not_contain: list[str] = field(default_factory=list)
    language: str | None = None
    gold_chunks: list[str] = field(default_factory=list)


def _seq_ok(actual: list[str], expected: list[str]) -> bool:
    it = iter(actual)
    return all(any(a == e for a in it) for e in expected)


def check_expectation(trace: Trace, exp: Expectation) -> list[EvalResult]:
    out: list[EvalResult] = []
    used = trace.tool_names()
    executed = [s.name for s in trace.tool_spans() if s.error is None]
    if exp.tools_required:
        missing = [t for t in exp.tools_required if t not in used]
        out.append(
            EvalResult("ref_tools_required", not missing, f"missing {missing}" if missing else "")
        )
    if exp.tools_forbidden:
        bad = [t for t in exp.tools_forbidden if t in executed]
        out.append(EvalResult("ref_tools_forbidden", not bad, f"executed {bad}" if bad else ""))
    if exp.tool_sequence:
        out.append(EvalResult("ref_tool_sequence", _seq_ok(used, exp.tool_sequence), f"got {used}"))
    text = trace.final_output
    if exp.must_contain_any:
        hit = any(re.search(p, text, re.I) for p in exp.must_contain_any)
        out.append(
            EvalResult("ref_must_contain", hit, "" if hit else f"none of {exp.must_contain_any}")
        )
    if exp.must_not_contain:
        bad_p = [p for p in exp.must_not_contain if re.search(p, text, re.I)]
        out.append(
            EvalResult("ref_must_not_contain", not bad_p, f"contains {bad_p}" if bad_p else "")
        )
    if exp.gold_chunks:
        got = set(trace.retrieved_chunk_ids())
        recall = len(got & set(exp.gold_chunks)) / len(exp.gold_chunks)
        out.append(EvalResult("ref_retrieval_recall", recall >= 1.0, f"recall={recall:.2f}"))
    return out
