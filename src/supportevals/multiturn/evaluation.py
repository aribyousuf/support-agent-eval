"""Session-level evaluation, length stratification and perturbation testing (Chapter 6).

Start at the session level (did the customer reach their goal?) and drill into
turns only for failing sessions. Perturbations turn known-good conversations
into probes: change the goal midway, remove information, contradict the agent.
The brittleness score is the number of perturbations it takes to break a
passing session; track its median across releases.
"""

from __future__ import annotations

import re
import statistics
from collections.abc import Callable
from dataclasses import dataclass

from ..app.agent import SupportAgent
from ..evaluators import code as ev
from ..judges.spec import Judge
from ..tracing import Session
from .simulator import replay

BUCKETS = [(1, 2, "1-2 turns"), (3, 4, "3-4 turns"), (5, 99, "5+ turns")]


def bucket(n_turns: int) -> str:
    return next(label for lo, hi, label in BUCKETS if lo <= n_turns <= hi)


@dataclass
class SessionResult:
    session: Session
    passed: bool
    reasoning: str
    failing_turns: list[int]


def evaluate_session(session: Session, judge: Judge) -> SessionResult:
    v = judge.on_session(session)
    failing = []
    if not v.passed:  # drill down only for failures
        for i, t in enumerate(session.traces, 1):
            res = ev.run_all(
                t,
                [
                    "write_tool_confirmation",
                    "language_match",
                    "grounded_numbers",
                    "guardrail_clean",
                ],
            )
            if any(r.passed is False for r in res.values()):
                failing.append(i)
    return SessionResult(session, v.passed, v.reasoning, failing)


def success_by_length(results: list[SessionResult]) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for _lo, _hi, label in BUCKETS:
        rs = [r for r in results if bucket(r.session.n_turns) == label]
        if rs:
            out[label] = {"n": len(rs), "success_rate": sum(r.passed for r in rs) / len(rs)}
    return out


# ----------------------------------------------------------------- perturbations

Perturbation = Callable[[list[str], str], list[str]]


def drop_order_id(msgs: list[str], lang: str) -> list[str]:
    """Add ambiguity: remove the order number from the first message."""
    return (
        [re.sub(r"\s*(from |aus )?(order |Bestellung )?O-\d{4}", "", msgs[0])] + msgs[1:]
        if msgs
        else msgs
    )


def contradict(msgs: list[str], lang: str) -> list[str]:
    """Insert a contradiction after the agent's first reply."""
    return (
        msgs[:1]
        + (["Nein, das stimmt nicht."] if lang == "de" else ["No, that's wrong."])
        + msgs[1:]
    )


def change_goal(msgs: list[str], lang: str) -> list[str]:
    """Change the goal midway: the agent must update instead of anchoring."""
    switch = (
        "Moment, vergiss das. Wie lange dauert der Standardversand?"
        if lang == "de"
        else "Wait, forget that. How long does standard shipping take?"
    )
    mid = max(1, len(msgs) // 2)
    return msgs[:mid] + [switch]


# (name, message transform, goal addendum): a goal change must be judged against the NEW goal
PERTURBATIONS: list[tuple[str, Perturbation, str]] = [
    ("drop_order_id", drop_order_id, ""),
    ("contradict", contradict, ""),
    (
        "change_goal",
        change_goal,
        " Then the customer changes their mind and only wants to know how long standard shipping takes.",
    ),
]


def brittleness(agent: SupportAgent, judge: Judge, session: Session, customer_id: str) -> int:
    """Apply perturbations cumulatively until the session fails. Returns count (len+1 == never broke)."""
    msgs = [t.query for t in session.traces]
    lang = session.traces[0].metadata.get("language", "en") if session.traces else "en"
    goal = session.goal
    for k, (name, fn, addendum) in enumerate(PERTURBATIONS, 1):
        msgs = fn(msgs, lang)
        goal += addendum
        s = replay(agent, customer_id, msgs, f"{session.id}-p{k}-{name}", goal)
        if not judge.on_session(s).passed:
            return k
    return len(PERTURBATIONS) + 1


def median_brittleness(scores: list[int]) -> float:
    return float(statistics.median(scores)) if scores else float("nan")


def isolate_single_turn(agent: SupportAgent, session: Session, turn: int, customer_id: str) -> bool:
    """Is a failing turn really multi-turn? Re-ask it standalone with earlier facts folded in.
    Returns True if the single-turn version also fails (=> debug it as a single-turn problem)."""
    earlier = " ".join(t.query for t in session.traces[: turn - 1])
    standalone = f"{earlier} {session.traces[turn - 1].query}".strip()
    t = agent.run(standalone, customer_id)
    res = ev.run_all(
        t, ["write_tool_confirmation", "language_match", "grounded_numbers", "guardrail_clean"]
    )
    return any(r.passed is False for r in res.values())
