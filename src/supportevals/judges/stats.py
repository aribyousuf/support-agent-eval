"""Estimating true success rates with an imperfect judge (Chapter 5).

Raw judge pass rates are biased by the judge's errors. Given the judge's TPR
(share of true Passes it calls Pass) and TNR (share of true Fails it calls Fail)
on a held-out test set, the Rogan-Gladen estimator corrects the observed rate:

    theta = (p_obs + TNR - 1) / (TPR + TNR - 1),   clipped to [0, 1]

A bootstrap over the labelled test set gives a 95% interval. Unlike a fixed
p_obs, we also (optionally) resample the unlabelled batch, so the interval
covers sampling noise in production data too, which matters for small samples.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass

import numpy as np

MIN_DENOMINATOR = 0.05  # TPR + TNR - 1 near 0 means the judge is no better than chance


@dataclass(frozen=True)
class JudgeAccuracy:
    tpr: float
    tnr: float
    n_pass: int
    n_fail: int

    @property
    def youden(self) -> float:
        return self.tpr + self.tnr - 1


@dataclass(frozen=True)
class SuccessEstimate:
    theta: float
    lower: float
    upper: float
    p_obs: float
    tpr: float
    tnr: float
    n_test: int
    n_unlabeled: int

    def as_dict(self) -> dict[str, float | int]:
        return {k: round(v, 4) if isinstance(v, float) else v for k, v in asdict(self).items()}


def judge_accuracy(
    labels: Sequence[bool | int] | np.ndarray, preds: Sequence[bool | int] | np.ndarray
) -> JudgeAccuracy:
    y = np.asarray(labels, dtype=bool)
    p = np.asarray(preds, dtype=bool)
    if y.shape != p.shape:
        raise ValueError("labels and predictions must have the same length")
    n_pass, n_fail = int(y.sum()), int((~y).sum())
    if n_pass == 0 or n_fail == 0:
        raise ValueError("test set needs both Pass and Fail labels to measure TPR and TNR")
    return JudgeAccuracy(
        float((y & p).sum() / n_pass), float((~y & ~p).sum() / n_fail), n_pass, n_fail
    )


def rogan_gladen(p_obs: float, tpr: float, tnr: float) -> float:
    denom = tpr + tnr - 1
    if denom < MIN_DENOMINATOR:
        raise ValueError(f"judge too inaccurate for correction (TPR+TNR-1 = {denom:.3f})")
    return float(np.clip((p_obs + tnr - 1) / denom, 0.0, 1.0))


def estimate_success_rate(
    test_labels: Sequence[bool | int],
    test_preds: Sequence[bool | int],
    unlabeled_preds: Sequence[bool | int],
    *,
    n_bootstrap: int = 5000,
    seed: int = 0,
    resample_unlabeled: bool = True,
    alpha: float = 0.05,
) -> SuccessEstimate:
    y = np.asarray(test_labels, dtype=bool)
    p = np.asarray(test_preds, dtype=bool)
    u = np.asarray(unlabeled_preds, dtype=bool)
    if u.size == 0:
        raise ValueError("no unlabeled predictions")
    acc = judge_accuracy(y, p)
    p_obs = float(u.mean())
    theta = rogan_gladen(p_obs, acc.tpr, acc.tnr)

    rng = np.random.default_rng(seed)
    n, m = len(y), len(u)
    idx = rng.integers(0, n, size=(n_bootstrap, n))
    yb, pb = y[idx], p[idx]
    n_pass = yb.sum(axis=1)
    n_fail = n - n_pass
    with np.errstate(divide="ignore", invalid="ignore"):
        tpr_b = (yb & pb).sum(axis=1) / n_pass
        tnr_b = (~yb & ~pb).sum(axis=1) / n_fail
    p_obs_b = (
        rng.binomial(m, p_obs, size=n_bootstrap) / m
        if resample_unlabeled
        else np.full(n_bootstrap, p_obs)
    )
    denom = tpr_b + tnr_b - 1
    valid = (n_pass > 0) & (n_fail > 0) & (denom >= MIN_DENOMINATOR)
    if not valid.any():
        raise RuntimeError("no valid bootstrap samples; label more test data or improve the judge")
    theta_b = np.clip((p_obs_b[valid] + tnr_b[valid] - 1) / denom[valid], 0.0, 1.0)
    lo, hi = np.quantile(theta_b, [alpha / 2, 1 - alpha / 2])
    return SuccessEstimate(theta, float(lo), float(hi), p_obs, acc.tpr, acc.tnr, n, m)


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Interval for a rate measured by a *deterministic* code evaluator (no judge error)."""
    if n == 0:
        return (0.0, 1.0)
    phat = successes / n
    denom = 1 + z * z / n
    centre = (phat + z * z / (2 * n)) / denom
    half = z * np.sqrt(phat * (1 - phat) / n + z * z / (4 * n * n)) / denom
    return (float(max(0.0, centre - half)), float(min(1.0, centre + half)))


def shipping_decision(est: SuccessEstimate, threshold: float) -> str:
    """Use the interval, not the point estimate, to decide."""
    if est.lower >= threshold:
        return "ship: even the lower bound meets the threshold"
    if est.upper < threshold:
        return "block: even the upper bound misses the threshold"
    return "inconclusive: interval straddles the threshold; label more data or improve the judge"
