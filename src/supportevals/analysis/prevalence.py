"""Quantify the taxonomy: prevalence per failure mode, per dimension, and saturation."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass

from ..tracing import Trace
from .open_coding import Annotation


@dataclass
class PrevalenceRow:
    failure_mode: str
    count: int
    rate: float


def prevalence(annotations: list[Annotation]) -> list[PrevalenceRow]:
    n = len(annotations) or 1
    counts: Counter[str] = Counter(m for a in annotations for m in set(a.failure_modes))
    return [PrevalenceRow(m, c, c / n) for m, c in counts.most_common()]


def prevalence_by(
    annotations: list[Annotation], traces: dict[str, Trace], dimension: str
) -> dict[str, dict[str, float]]:
    """Failure rate (unacceptable traces) and top failure mode per value of a dimension."""
    groups: dict[str, list[Annotation]] = defaultdict(list)
    for a in annotations:
        t = traces.get(a.trace_id)
        if t is not None:
            groups[str(t.metadata.get(dimension, "unknown"))].append(a)
    out: dict[str, dict[str, float]] = {}
    for value, anns in sorted(groups.items()):
        fails = sum(a.acceptable is False for a in anns)
        out[value] = {"n": len(anns), "failure_rate": fails / len(anns)}
    return out


def saturation_curve(annotations: list[Annotation]) -> list[int]:
    """Cumulative number of distinct failure modes after reading 1..N traces.

    When the curve flattens (the last ~20 traces add nothing new) you are close
    to theoretical saturation and can stop open coding.
    """
    seen: set[str] = set()
    curve = []
    for a in annotations:
        seen.update(a.failure_modes)
        curve.append(len(seen))
    return curve


def is_saturated(curve: list[int], window: int = 20) -> bool:
    return len(curve) > window and curve[-1] == curve[-window - 1]
