"""Inter-annotator agreement: Cohen's kappa, Fleiss' kappa, Krippendorff's alpha (Chapter 4).

Measure agreement *per criterion*. Aim for kappa >= 0.6 before trusting labels
for judge validation; below that, fix the rubric in an alignment session rather
than labelling more traces.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Hashable, Sequence

import numpy as np


def percent_agreement(a: Sequence[Hashable], b: Sequence[Hashable]) -> float:
    if len(a) != len(b) or not a:
        raise ValueError("ratings must be non-empty and the same length")
    return sum(x == y for x, y in zip(a, b, strict=True)) / len(a)


def cohens_kappa(a: Sequence[Hashable], b: Sequence[Hashable]) -> float:
    """Chance-corrected agreement for two raters on the same items."""
    po = percent_agreement(a, b)
    n = len(a)
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb.get(k, 0) for k in ca) / (n * n)
    if pe == 1.0:
        return 1.0  # both raters used a single identical category throughout
    return (po - pe) / (1 - pe)


def fleiss_kappa(ratings: Sequence[Sequence[Hashable]]) -> float:
    """``ratings[i]`` is the list of labels all raters gave item ``i`` (same rater count per item)."""
    if not ratings:
        raise ValueError("no items")
    m = len(ratings[0])
    if m < 2 or any(len(r) != m for r in ratings):
        raise ValueError("every item needs the same number (>=2) of ratings")
    cats = sorted({c for r in ratings for c in r}, key=str)
    counts = np.array([[Counter(r)[c] for c in cats] for r in ratings], dtype=float)
    n_items = counts.shape[0]
    p_j = counts.sum(axis=0) / (n_items * m)
    p_i = (np.square(counts).sum(axis=1) - m) / (m * (m - 1))
    p_bar, pe = p_i.mean(), np.square(p_j).sum()
    return 1.0 if pe == 1.0 else float((p_bar - pe) / (1 - pe))


def krippendorff_alpha_nominal(units: Sequence[Sequence[Hashable | None]]) -> float:
    """Krippendorff's alpha (nominal). ``units[i]`` holds each rater's label or None (missing)."""
    values = [[v for v in u if v is not None] for u in units]
    values = [v for v in values if len(v) >= 2]  # only pairable units count
    if not values:
        raise ValueError("need at least one unit rated by two or more raters")
    cats = sorted({c for v in values for c in v}, key=str)
    idx = {c: i for i, c in enumerate(cats)}
    o = np.zeros((len(cats), len(cats)))
    for v in values:
        m_u = len(v)
        c = Counter(v)
        for a in c:
            for b in c:
                pairs = c[a] * (c[b] - (1 if a == b else 0))
                o[idx[a], idx[b]] += pairs / (m_u - 1)
    n_c = o.sum(axis=1)
    n = n_c.sum()
    d_o = (n - np.trace(o)) / n
    d_e = (n * n - np.square(n_c).sum()) / (n * (n - 1))
    return 1.0 if d_e == 0 else float(1 - d_o / d_e)


def interpret_kappa(k: float) -> str:
    bands = [
        (0.0, "poor"),
        (0.2, "slight"),
        (0.4, "fair"),
        (0.6, "moderate"),
        (0.8, "substantial"),
        (1.01, "almost perfect"),
    ]
    for upper, label in bands:
        if k <= upper:
            return label
    return "almost perfect"
