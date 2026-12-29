"""Online monitoring (CD): sample production traces, score them, estimate true rates, alert.

* LLM judges run asynchronously on a 1-5% sample; their raw pass rates are
  corrected with the TPR/TNR measured at alignment time (bias-corrected rate +
  bootstrap CI). Code evaluators are exact, so they get a Wilson interval.
* Alert on the interval's LOWER bound, not the point estimate.
* Human review queue blends failure-driven, uncertainty and random samples:
  failure-driven finds known problems fast, random finds unknown unknowns.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..evaluators import code as ev
from ..judges.alignment import JudgeArtifact
from ..judges.spec import Judge, Verdict
from ..judges.stats import SuccessEstimate, estimate_success_rate, wilson_interval
from ..tracing import Trace


@dataclass
class MetricRow:
    name: str
    kind: str  # "judge" | "code"
    n: int
    raw_rate: float
    estimate: float
    lower: float
    upper: float
    alert: bool
    note: str = ""


def sample_traces(traces: list[Trace], rate: float, seed: int = 0) -> list[Trace]:
    rng = np.random.default_rng(seed)
    k = max(1, round(len(traces) * rate))
    idx = sorted(rng.choice(len(traces), size=min(k, len(traces)), replace=False).tolist())
    return [traces[i] for i in idx]


def judge_metric(
    name: str,
    verdicts: list[Verdict],
    artifact: JudgeArtifact | None,
    alert_below: float,
    n_bootstrap: int = 5000,
) -> MetricRow:
    preds = [v.passed for v in verdicts]
    raw = float(np.mean(preds)) if preds else float("nan")
    if artifact is None:
        return MetricRow(
            name,
            "judge",
            len(preds),
            raw,
            raw,
            float("nan"),
            float("nan"),
            False,
            "judge not validated: raw rate only, cannot correct",
        )
    est: SuccessEstimate = estimate_success_rate(
        artifact.test_labels, artifact.test_preds, preds, n_bootstrap=n_bootstrap
    )
    return MetricRow(
        name,
        "judge",
        len(preds),
        raw,
        est.theta,
        est.lower,
        est.upper,
        est.lower < alert_below,
        f"TPR={est.tpr:.2f} TNR={est.tnr:.2f}",
    )


def code_metric(name: str, traces: list[Trace], alert_below: float) -> MetricRow:
    vals = [r.passed for t in traces if (r := ev.REGISTRY[name](t)).passed is not None]
    n, k = len(vals), sum(bool(v) for v in vals)
    lo, hi = wilson_interval(k, n)
    rate = k / n if n else float("nan")
    return MetricRow(name, "code", n, rate, rate, lo, hi, n > 0 and lo < alert_below)


@dataclass
class ReviewItem:
    trace_id: str
    reason: str


def review_queue(
    traces: list[Trace],
    verdicts: dict[str, dict[str, Verdict]],
    n: int,
    mix: dict[str, float],
    seed: int = 0,
) -> list[ReviewItem]:
    """Blend failure-driven, uncertainty and random sampling into one review queue."""
    rng = np.random.default_rng(seed)
    by_id = {t.id: t for t in traces}

    def failing(t: Trace) -> bool:
        if t.feedback == "down" or any(
            s.kind == "guardrail" and s.state == "Respond" for s in t.spans
        ):
            return True
        return any(r.passed is False for r in ev.run_all(t).values())

    def uncertain(t: Trace) -> bool:
        vs = [v[t.id] for v in verdicts.values() if t.id in v]
        if any(v.p_pass is not None and 0.3 <= v.p_pass <= 0.7 for v in vs):
            return True
        faith = verdicts.get("faithfulness", {}).get(t.id)
        code = ev.REGISTRY["grounded_numbers"](t).passed
        return (
            faith is not None and code is not None and faith.passed != code
        )  # evaluators disagree

    pools = {
        "failure": [i for i in by_id if failing(by_id[i])],
        "uncertainty": [i for i in by_id if uncertain(by_id[i])],
        "random": list(by_id),
    }
    chosen: list[ReviewItem] = []
    taken: set[str] = set()
    for kind in ("failure", "uncertainty", "random"):
        quota = round(n * mix.get(kind, 0))
        cands = [i for i in pools[kind] if i not in taken]
        rng.shuffle(cands)
        for tid in cands[:quota]:
            chosen.append(ReviewItem(tid, kind))
            taken.add(tid)
    return chosen


def drift_warnings(
    judges: dict[str, Judge], artifacts: dict[str, JudgeArtifact | None]
) -> list[str]:
    out = []
    for name, judge in judges.items():
        art = artifacts.get(name)
        if art is None:
            out.append(
                f"{name}: no alignment artifact; run `sevals judge align` before trusting estimates"
            )
        elif not art.is_current(judge.spec, judge.model):
            out.append(
                f"{name}: prompt or model changed since validation (hash {art.prompt_hash}); revalidate"
            )
    return out
