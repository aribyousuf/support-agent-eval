import pytest

from supportevals.rag import metrics as m
from supportevals.rag.qa_synth import fact_in


def test_ranking_metrics():
    ret = ["a", "x", "b", "y"]
    rel = {"a", "b", "c"}
    assert m.precision_at_k(ret, rel, 4) == 0.5
    assert m.recall_at_k(ret, rel, 4) == pytest.approx(2 / 3)
    assert m.hit_at_k(["x", "a"], rel, 1) == 0.0
    assert m.reciprocal_rank(["x", "a"], rel, 4) == 0.5


def test_ndcg_perfect_and_discounted():
    assert m.ndcg_at_k(["a", "b"], {"a": 3, "b": 1}, 2) == pytest.approx(1.0)
    assert m.ndcg_at_k(["b", "a"], {"a": 3, "b": 1}, 2) < 1.0
    assert m.ndcg_at_k(["z"], {"a": 1}, 1) == 0.0


def test_fact_relevance_is_chunking_invariant():
    fact = "Express costs 12.90 EUR and is only available within Germany."
    assert fact_in(
        "Shipping - Express. Express costs 12.90 EUR and is only available within Germany.", fact
    )
    assert not fact_in("Standard shipping costs 4.95 EUR.", fact)
