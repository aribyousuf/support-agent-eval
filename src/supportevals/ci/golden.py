"""Golden dataset + CI gate (Chapter 9).

The golden set is small and purpose-built (core features, past bugs, edge
cases, adversarial inputs). Passing it means "we did not break anything we know
about", not "quality is good". Every confirmed new failure mode adds cases.

Keep golden inputs out of every prompt: ``leakage_report`` diffs them against
the agent prompt and judge few-shots on each run.
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path

from ..app.agent import SupportAgent, load_system_prompt
from ..app.tools import Database
from ..evaluators import code as ev
from ..evaluators.reference import Expectation, check_expectation
from ..judges.splits import find_text_leaks
from ..llm import Message
from ..tracing import Trace


@dataclass
class GoldenCase:
    id: str
    customer_id: str
    query: str
    tags: list[str] = field(default_factory=list)
    history: list[dict[str, str]] = field(
        default_factory=list
    )  # [{"role": "user"|"assistant", "content": ...}]
    checks: list[str] = field(default_factory=list)  # code evaluator names
    expect: Expectation = field(default_factory=Expectation)
    origin: str = ""  # e.g. "bug #12, 2026-11" for regression cases

    @classmethod
    def from_dict(cls, d: dict[str, object]) -> GoldenCase:
        d = dict(d)
        d["expect"] = Expectation(**d.get("expect", {}))  # type: ignore[arg-type]
        return cls(**d)  # type: ignore[arg-type]


def load_golden(path: Path) -> list[GoldenCase]:
    cases = [
        GoldenCase.from_dict(json.loads(line))
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("//")
    ]
    ids = [c.id for c in cases]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate golden case ids")
    return cases


@dataclass
class CaseOutcome:
    case_id: str
    passed: bool
    results: dict[str, bool]
    details: dict[str, str]
    trace_id: str


@dataclass
class GateResult:
    passed: bool
    check_rates: dict[str, dict[str, float]]
    failures: list[str]
    outcomes: list[CaseOutcome]
    leaks: list[tuple[str, str, float]]

    def to_json(self) -> str:
        return json.dumps(
            {
                "passed": self.passed,
                "check_rates": self.check_rates,
                "failures": self.failures,
                "leaks": self.leaks,
                "outcomes": [asdict(o) for o in self.outcomes],
            },
            indent=2,
        )


def run_case(agent: SupportAgent, case: GoldenCase, db_root: Path) -> Trace:
    agent.db = Database(db_root)  # fresh state per case: write tools must not leak across cases
    history = [Message(role=h["role"], content=h["content"]) for h in case.history]  # type: ignore[arg-type]
    trace = agent.run(
        case.query,
        case.customer_id,
        history=history,
        metadata={"golden": case.id, "tags": case.tags},
    )
    trace.id = f"tr-golden-{case.id}"
    return trace


def evaluate_case(trace: Trace, case: GoldenCase) -> tuple[dict[str, bool], dict[str, str]]:
    results, details = {}, {}
    for name in case.checks:
        r = ev.REGISTRY[name](trace)
        if r.passed is not None:
            results[name], details[name] = r.passed, r.detail
    for r in check_expectation(trace, case.expect):
        results[r.evaluator], details[r.evaluator] = bool(r.passed), r.detail
    return results, details


def leakage_report(
    cases: list[GoldenCase], extra_prompts: dict[str, str] | None = None
) -> list[tuple[str, str, float]]:
    prompts = {"agent_system_prompt": load_system_prompt(), **(extra_prompts or {})}
    return find_text_leaks({c.id: c.query for c in cases}, prompts, threshold=0.5, n=5)


def run_gate(
    agent: SupportAgent,
    cases: list[GoldenCase],
    thresholds: dict[str, float],
    db_root: Path,
    repeats: int = 1,
    extra_prompts: dict[str, str] | None = None,
) -> tuple[GateResult, list[Trace]]:
    outcomes: list[CaseOutcome] = []
    traces: list[Trace] = []
    per_check: dict[str, list[bool]] = defaultdict(list)
    for case in cases:
        votes: dict[str, list[bool]] = defaultdict(list)
        details: dict[str, str] = {}
        trace = None
        for _ in range(max(1, repeats)):
            trace = run_case(agent, case, db_root)
            res, det = evaluate_case(trace, case)
            for k, v in res.items():
                votes[k].append(v)
            details.update({k: v for k, v in det.items() if v})
        assert trace is not None
        traces.append(trace)
        final = {
            k: sum(v) * 2 > len(v) for k, v in votes.items()
        }  # majority vote tolerates flaky cases
        for k, v in final.items():
            per_check[k].append(v)
        outcomes.append(CaseOutcome(case.id, all(final.values()), final, details, trace.id))
    rates = {k: {"n": len(v), "pass_rate": sum(v) / len(v)} for k, v in sorted(per_check.items())}
    rates["case_pass_rate"] = {
        "n": len(outcomes),
        "pass_rate": sum(o.passed for o in outcomes) / max(1, len(outcomes)),
    }
    failures = [
        f"{k}: {rates[k]['pass_rate']:.2f} < {t:.2f}"
        for k, t in thresholds.items()
        if k in rates and rates[k]["pass_rate"] < t
    ]
    leaks = leakage_report(cases, extra_prompts)
    if leaks:
        failures.append(f"data leakage: {len(leaks)} golden inputs appear in prompts")
    return GateResult(not failures, rates, failures, outcomes, leaks), traces


# ------------------------------------------------------------- regression mode
# Absolute thresholds suit a live, pinned model (nightly). On every PR we also
# run the offline suite and compare against a committed baseline: any check
# whose pass rate drops is a regression introduced by the change.


def save_baseline(path: Path, result: GateResult) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "check_rates": result.check_rates,
        "cases": {o.case_id: o.passed for o in result.outcomes},
    }
    path.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")


def compare_to_baseline(
    result: GateResult, baseline_path: Path, tolerance: float = 0.0
) -> list[str]:
    base = json.loads(baseline_path.read_text(encoding="utf-8"))
    regressions = []
    for check, row in base["check_rates"].items():
        now = result.check_rates.get(check)
        if now is not None and now["pass_rate"] + tolerance < row["pass_rate"]:
            regressions.append(f"{check}: {row['pass_rate']:.2f} -> {now['pass_rate']:.2f}")
    for o in result.outcomes:
        if base["cases"].get(o.case_id) and not o.passed:
            regressions.append(f"case {o.case_id} passed in baseline, fails now")
    return regressions
