"""Retrieval metrics (Chapter 7). Relevance is binary unless graded scores are given.

Rule of thumb: Recall@k for the first stage (did the right chunk make it in?),
NDCG@k / MRR for ranking (did it land near the top? - "lost in the middle").
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence


def precision_at_k(retrieved: Sequence[str], relevant: set[str], k: int) -> float:
    top = list(retrieved)[:k]
    return sum(r in relevant for r in top) / k if k else 0.0


def recall_at_k(retrieved: Sequence[str], relevant: set[str], k: int) -> float:
    if not relevant:
        raise ValueError("recall is undefined without relevant items")
    return len(set(list(retrieved)[:k]) & relevant) / len(relevant)


def hit_at_k(retrieved: Sequence[str], relevant: set[str], k: int) -> float:
    return float(any(r in relevant for r in list(retrieved)[:k]))


def reciprocal_rank(retrieved: Sequence[str], relevant: set[str], k: int) -> float:
    for i, r in enumerate(list(retrieved)[:k], 1):
        if r in relevant:
            return 1.0 / i
    return 0.0


def ndcg_at_k(retrieved: Sequence[str], grades: Mapping[str, float], k: int) -> float:
    """Graded relevance. IDCG uses the best ordering of ALL graded items (standard definition)."""
    dcg = sum(grades.get(r, 0.0) / math.log2(i + 1) for i, r in enumerate(list(retrieved)[:k], 1))
    ideal = sorted(grades.values(), reverse=True)[:k]
    idcg = sum(g / math.log2(i + 1) for i, g in enumerate(ideal, 1))
    return dcg / idcg if idcg else 0.0


def aggregate(results: Sequence[tuple[Sequence[str], set[str]]], k: int) -> dict[str, float]:
    """Mean metrics over (retrieved ids, relevant ids) pairs."""
    if not results:
        return {}
    n = len(results)
    return {
        f"precision@{k}": sum(precision_at_k(r, g, k) for r, g in results) / n,
        f"recall@{k}": sum(recall_at_k(r, g, k) for r, g in results) / n,
        f"hit@{k}": sum(hit_at_k(r, g, k) for r, g in results) / n,
        f"mrr@{k}": sum(reciprocal_rank(r, g, k) for r, g in results) / n,
        f"ndcg@{k}": sum(ndcg_at_k(r, dict.fromkeys(g, 1.0), k) for r, g in results) / n,
    }
