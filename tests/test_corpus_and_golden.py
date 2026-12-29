from pathlib import Path

import pytest

from supportevals.app.corpus import Document, chunk_documents
from supportevals.ci.golden import GateResult, compare_to_baseline, load_golden, save_baseline
from supportevals.config import get_settings
from supportevals.evaluators.code import REGISTRY


def test_fixed_window_overlap():
    doc = Document("en/x", "en", "X", "# X\n" + " ".join(f"w{i}" for i in range(10)))
    chunks = chunk_documents([doc], strategy="fixed", size=4, overlap=2)
    assert [c.text.split()[1:] for c in chunks][:2] == [
        ["w0", "w1", "w2", "w3"],
        ["w2", "w3", "w4", "w5"],
    ]
    with pytest.raises(ValueError):
        chunk_documents([doc], strategy="fixed", size=4, overlap=4)


def test_golden_set_is_valid():
    cases = load_golden(get_settings().paths.resolve("golden"))
    assert len(cases) >= 30
    for c in cases:
        assert all(name in REGISTRY for name in c.checks), c.id


def test_baseline_regression_detection(tmp_path: Path):
    from supportevals.ci.golden import CaseOutcome

    base = GateResult(
        True,
        {"language_match": {"n": 10, "pass_rate": 1.0}},
        [],
        [CaseOutcome("g1", True, {}, {}, "t")],
        [],
    )
    save_baseline(tmp_path / "b.json", base)
    now = GateResult(
        True,
        {"language_match": {"n": 10, "pass_rate": 0.9}},
        [],
        [CaseOutcome("g1", False, {}, {}, "t")],
        [],
    )
    regressions = compare_to_baseline(now, tmp_path / "b.json")
    assert len(regressions) == 2
