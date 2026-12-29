import pytest

from supportevals.judges.library import FAITHFULNESS
from supportevals.judges.spec import FewShot, Judge
from supportevals.judges.splits import (
    LabeledItem,
    LeakageError,
    assert_no_id_leakage,
    find_text_leaks,
    stratified_split,
)
from supportevals.llm import get_client


def test_stratified_split_keeps_both_classes_everywhere():
    items = [LabeledItem(f"p{i}", True) for i in range(70)] + [
        LabeledItem(f"f{i}", False) for i in range(30)
    ]
    s = stratified_split(items, seed=1)
    for part in (s.train, s.dev, s.test):
        assert any(i.label for i in part) and any(not i.label for i in part)
    assert not (s.ids("train") & s.ids("test")) and not (s.ids("dev") & s.ids("test"))


def test_leakage_is_detected():
    s = stratified_split([LabeledItem(f"x{i}", i % 2 == 0) for i in range(40)], seed=0)
    with pytest.raises(LeakageError):
        assert_no_id_leakage({next(iter(s.ids("test")))}, s)
    leaks = find_text_leaks(
        {"g1": "I want to return the headlamp from order O-1004 please"},
        {
            "prompt": "Example: I want to return the headlamp from order O-1004 please. Verdict: Pass"
        },
    )
    assert leaks and leaks[0][0] == "g1"


def test_prompt_hash_changes_with_few_shots():
    from dataclasses import replace

    shot = FewShot("t1", {"question": "q", "context": "c", "answer": "a"}, "fine", "Pass")
    assert FAITHFULNESS.prompt_hash() != replace(FAITHFULNESS, few_shots=[shot]).prompt_hash()


def test_mock_judge_flags_invented_number():
    judge = Judge(FAITHFULNESS, get_client(), "judge-model")
    bad = judge.evaluate_inputs(
        "x",
        {
            "question": "How long to return?",
            "context": "Return within 30 days.",
            "answer": "You have 60 days.",
        },
    )
    good = judge.evaluate_inputs(
        "y",
        {
            "question": "How long to return?",
            "context": "Return within 30 days.",
            "answer": "You have 30 days to return.",
        },
    )
    assert not bad.passed and good.passed
