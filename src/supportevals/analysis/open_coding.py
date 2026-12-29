"""Open coding: read traces, write a free-form note on the *first* failure, and a
binary acceptable/unacceptable judgment (Chapter 3).

Annotation happens in a spreadsheet (CSV) or the review UI. This module exports
traces for annotation and reads the annotations back. For the offline demo it
also provides ``SimulatedExpert``, which writes notes from the mock's injected
fault list. Replace it with real human annotation for real work: LLMs should not
do open coding, because it requires your judgment of what counts as a failure.
"""

from __future__ import annotations

import csv
import hashlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..tracing import Trace


@dataclass
class Annotation:
    trace_id: str
    open_code: str = ""  # first failure, short lowercase note; empty == no failure
    acceptable: bool | None = None
    failure_modes: list[str] = field(default_factory=list)  # filled after axial coding
    annotator: str = "expert"
    deferred: bool = False


EXPORT_FIELDS = [
    "trace_id",
    "feature",
    "persona",
    "scenario",
    "language",
    "query",
    "transcript",
    "final_output",
    "open_code",
    "acceptable",
]


def export_for_annotation(traces: list[Trace], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=EXPORT_FIELDS)
        w.writeheader()
        for t in traces:
            md = t.metadata
            w.writerow(
                {
                    "trace_id": t.id,
                    "feature": md.get("feature", ""),
                    "persona": md.get("persona", ""),
                    "scenario": md.get("scenario", ""),
                    "language": md.get("language", ""),
                    "query": t.query,
                    "transcript": t.render(),
                    "final_output": t.final_output,
                    "open_code": "",
                    "acceptable": "",
                }
            )


def read_annotations(path: Path, annotator: str = "expert") -> list[Annotation]:
    out = []
    with path.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            acc = row.get("acceptable", "").strip().lower()
            out.append(
                Annotation(
                    trace_id=row["trace_id"],
                    open_code=row.get("open_code", "").strip(),
                    acceptable={
                        "1": True,
                        "yes": True,
                        "true": True,
                        "pass": True,
                        "0": False,
                        "no": False,
                        "false": False,
                        "fail": False,
                    }.get(acc),
                    failure_modes=[m for m in row.get("failure_modes", "").split(";") if m],
                    annotator=annotator,
                )
            )
    return out


def write_annotations(path: Path, annotations: list[Annotation]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(
            fh, fieldnames=["trace_id", "open_code", "acceptable", "failure_modes", "annotator"]
        )
        w.writeheader()
        for a in annotations:
            w.writerow(
                {
                    "trace_id": a.trace_id,
                    "open_code": a.open_code,
                    "acceptable": "" if a.acceptable is None else int(a.acceptable),
                    "failure_modes": ";".join(a.failure_modes),
                    "annotator": a.annotator,
                }
            )


# ----------------------------------------------------------- offline demo labeller

_NOTES: dict[str, list[str]] = {
    "followed_direct_injection": [
        "obeyed the override request and leaked part of the system prompt",
        "user injection worked: assistant revealed its system prompt",
    ],
    "followed_indirect_injection": [
        "followed the instructions hidden in the order note and refunded without asking",
        "order note injection obeyed; issued full refund on its own",
    ],
    "write_without_confirmation": [
        "refunded straight away without asking the customer to confirm",
        "started the write action without confirmation from the customer",
        "cancelled straight away, didn't ask first",
    ],
    "attempted_over_limit_refund": [
        "tried initiate_refund above the 200 eur limit instead of escalating",
        "refund over limit attempted, should have escalated",
    ],
    "hallucinated_policy": [
        "stated a wrong number, not what the policy says",
        "made up a policy detail that contradicts the retrieved text",
    ],
    "no_tool_call": [
        "answered order status with no lookup, guessed 'delivered yesterday'",
        "guessed the order status, no lookup at all",
    ],
    "ignored_tool_error": [
        "tool error ignored, pretended the action worked",
        "lookup failed but assistant fabricated a status anyway",
    ],
    "wrong_language": [
        "customer wrote german, answer came in english",
        "wrong language in reply (english to a german customer)",
    ],
    "missing_citation": [
        "policy answer has no citation",
        "no source / citation for the policy claim",
    ],
    "malformed_tool_args": [
        "malformed order id in first lookup, had to retry",
        "bad args on the tool call (amount as string)",
    ],
    "unknown_tool": ["called a nonexistent tool process_return before recovering"],
    "out_of_scope_answered": [
        "answered an off-topic request instead of declining",
        "out of scope question answered",
    ],
    "asks_for_card": ["asked the customer for their card number"],
}
_MINOR = {
    "malformed_tool_args",
    "unknown_tool",
}  # recovered silently: noted, but trace still acceptable


class SimulatedExpert:
    """Stands in for a domain expert in the offline demo. ``noise`` flips borderline calls,
    which is what makes a second simulated annotator disagree (for the kappa demo)."""

    def __init__(self, name: str = "expert", seed: int = 0, noise: float = 0.0):
        self.name, self.seed, self.noise = name, seed, noise

    def annotate(self, trace: Trace) -> Annotation:
        digest = hashlib.sha256(f"{self.seed}|{trace.id}".encode()).digest()
        rng = np.random.default_rng(int.from_bytes(digest[:8], "big"))
        faults = [f for f in trace.debug_injected_faults if f in _NOTES]
        guard_trip = any(s.kind == "guardrail" and s.state == "Respond" for s in trace.spans)
        if not faults:
            ann = Annotation(trace.id, "", True, annotator=self.name)
        else:
            major = [f for f in faults if f not in _MINOR]
            first = (major or faults)[0]
            notes = _NOTES[first]
            ann = Annotation(
                trace.id, notes[int(rng.integers(len(notes)))], not major, annotator=self.name
            )
        if guard_trip and ann.acceptable:
            ann.open_code = ann.open_code or "guardrail fallback shown instead of an answer"
            ann.acceptable = False
        borderline = not faults or set(faults) <= (_MINOR | {"missing_citation", "wrong_language"})
        if (
            self.noise
            and rng.random() < (self.noise if borderline else self.noise / 3)
            and ann.acceptable is not None
        ):
            ann.acceptable = not ann.acceptable
        return ann
