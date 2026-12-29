import numpy as np
import pytest

from supportevals.judges.stats import (
    estimate_success_rate,
    judge_accuracy,
    rogan_gladen,
    shipping_decision,
    wilson_interval,
)


def test_perfect_judge_leaves_rate_unchanged():
    assert rogan_gladen(0.8, 1.0, 1.0) == pytest.approx(0.8)


def test_correction_recovers_true_rate():
    # true rate 0.7, judge TPR 0.9, TNR 0.8 -> observed = 0.7*0.9 + 0.3*0.2 = 0.69
    assert rogan_gladen(0.69, 0.9, 0.8) == pytest.approx(0.7)


def test_correction_clips_and_rejects_random_judge():
    assert rogan_gladen(0.99, 0.9, 0.9) == 1.0
    with pytest.raises(ValueError):
        rogan_gladen(0.5, 0.5, 0.52)


def test_judge_accuracy_needs_both_classes():
    acc = judge_accuracy([1, 1, 0, 0], [1, 0, 0, 0])
    assert (acc.tpr, acc.tnr) == (0.5, 1.0)
    with pytest.raises(ValueError):
        judge_accuracy([1, 1], [1, 1])


def test_bootstrap_interval_covers_truth_in_simulation():
    rng = np.random.default_rng(0)
    true_rate, tpr, tnr = 0.8, 0.9, 0.85
    covered = 0
    for trial in range(40):
        labels = np.r_[np.ones(60, bool), np.zeros(60, bool)]
        preds = np.where(labels, rng.random(120) < tpr, rng.random(120) > tnr)
        truth = rng.random(800) < true_rate
        unl = np.where(truth, rng.random(800) < tpr, rng.random(800) > tnr)
        est = estimate_success_rate(labels, preds, unl, n_bootstrap=2000, seed=trial)
        covered += est.lower <= true_rate <= est.upper
    assert covered >= 34  # ~95% nominal coverage, allow simulation noise


def test_wilson_and_decision():
    lo, hi = wilson_interval(90, 100)
    assert lo < 0.9 < hi
    from supportevals.judges.stats import SuccessEstimate

    assert shipping_decision(SuccessEstimate(0.9, 0.86, 0.94, 0.9, 1, 1, 1, 1), 0.85).startswith(
        "ship"
    )
    assert shipping_decision(SuccessEstimate(0.87, 0.81, 0.93, 0.9, 1, 1, 1, 1), 0.85).startswith(
        "inconclusive"
    )
