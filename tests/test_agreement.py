import pytest

from supportevals.analysis.agreement import (
    cohens_kappa,
    fleiss_kappa,
    interpret_kappa,
    krippendorff_alpha_nominal,
    percent_agreement,
)


def test_cohens_kappa_textbook_example():
    # 50 items: both yes 20, both no 15, a-yes/b-no 5, a-no/b-yes 10 -> kappa = 0.4
    a = ["y"] * 20 + ["n"] * 15 + ["y"] * 5 + ["n"] * 10
    b = ["y"] * 20 + ["n"] * 15 + ["n"] * 5 + ["y"] * 10
    assert percent_agreement(a, b) == pytest.approx(0.7)
    assert cohens_kappa(a, b) == pytest.approx(0.4)
    assert interpret_kappa(0.4) == "fair"


def test_perfect_agreement_is_one():
    assert cohens_kappa([1, 0, 1], [1, 0, 1]) == 1.0
    assert fleiss_kappa([[1, 1, 1], [0, 0, 0]]) == pytest.approx(1.0)


def test_fleiss_wikipedia_example():
    # Fleiss (1971)-style example from Wikipedia: 10 items, 14 raters, 5 categories -> kappa ~ 0.210
    table = [
        [0, 0, 0, 0, 14],
        [0, 2, 6, 4, 2],
        [0, 0, 3, 5, 6],
        [0, 3, 9, 2, 0],
        [2, 2, 8, 1, 1],
        [7, 7, 0, 0, 0],
        [3, 2, 6, 3, 0],
        [2, 5, 3, 2, 2],
        [6, 5, 2, 1, 0],
        [0, 2, 2, 3, 7],
    ]
    ratings = [[c for c, n in enumerate(row) for _ in range(n)] for row in table]
    assert fleiss_kappa(ratings) == pytest.approx(0.210, abs=0.001)


def test_krippendorff_handles_missing_and_matches_perfect():
    assert krippendorff_alpha_nominal([[1, 1, None], [0, 0, 0], [1, None, 1]]) == pytest.approx(1.0)
    alpha = krippendorff_alpha_nominal([[1, 0], [1, 1], [0, 0], [0, 1], [1, 1], [0, 0]])
    assert -1.0 <= alpha < 1.0
