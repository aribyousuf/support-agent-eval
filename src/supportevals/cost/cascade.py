"""Model cascade for judges (Chapter 12): cheap proxy first, escalate to the oracle when unsure.

Calibrate offline: run proxy and oracle on held-out traces, sort by proxy
confidence, and pick the lowest threshold where proxy-oracle agreement still
meets the target. If confidence does not separate agreement from disagreement,
no threshold is found and everything goes to the oracle (safe default).
"""

from __future__ import annotations

from dataclasses import dataclass

from ..judges.spec import Judge, Verdict
from ..tracing import Trace


def confidence(v: Verdict) -> float:
    """Confidence in the proxy's own verdict, from Pass/Fail token probabilities."""
    if v.p_pass is None:
        return 0.0
    return v.p_pass if v.passed else 1 - v.p_pass


@dataclass(frozen=True)
class CascadeCalibration:
    threshold: float | None  # None == never trust the proxy
    target: float
    coverage: float  # share of items the proxy handles alone at this threshold
    agreement: float  # proxy-oracle agreement on those items
    n: int


def calibrate(
    proxy: list[Verdict], oracle: list[Verdict], target: float = 0.95
) -> CascadeCalibration:
    if len(proxy) != len(oracle) or not proxy:
        raise ValueError("need paired, non-empty proxy and oracle verdicts")
    rows = sorted(
        ((confidence(p), p.passed == o.passed) for p, o in zip(proxy, oracle, strict=True)),
        key=lambda r: -r[0],
    )
    best: tuple[float, int, float] | None = None
    matches = 0
    for i, (conf, match) in enumerate(rows, 1):
        matches += match
        rate = matches / i
        # only accept cut points at a change in confidence (ties go together)
        if rate >= target and (i == len(rows) or rows[i][0] < conf):
            best = (conf, i, rate)
    if best is None:
        return CascadeCalibration(None, target, 0.0, float("nan"), len(rows))
    conf, i, rate = best
    return CascadeCalibration(conf, target, i / len(rows), rate, len(rows))


@dataclass
class CascadeJudge:
    proxy: Judge
    oracle: Judge
    threshold: float | None
    proxy_calls: int = 0
    oracle_calls: int = 0

    def __call__(self, trace: Trace) -> Verdict:
        self.proxy_calls += 1
        v = self.proxy(trace)
        if self.threshold is not None and confidence(v) >= self.threshold:
            return v
        self.oracle_calls += 1
        return self.oracle(trace)

    def cost(self, proxy_cost: float, oracle_cost: float) -> float:
        return self.proxy_calls * proxy_cost + self.oracle_calls * oracle_cost
