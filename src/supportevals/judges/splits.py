"""Train/dev/test splits for judge development, plus leakage checks.

Train: pool of few-shot candidates (10-20%). Dev: iterate on the prompt (40-45%).
Test: touched once, after the prompt is frozen, to measure TPR/TNR (40-45%).
Any example shown in a prompt must never be in dev or test.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..text import tokenize


@dataclass(frozen=True)
class LabeledItem:
    item_id: str
    label: bool  # True == Pass (failure absent)


@dataclass
class Splits:
    train: list[LabeledItem]
    dev: list[LabeledItem]
    test: list[LabeledItem]

    def ids(self, name: str) -> set[str]:
        return {i.item_id for i in getattr(self, name)}


def stratified_split(
    items: list[LabeledItem], train: float = 0.15, dev: float = 0.425, seed: int = 0
) -> Splits:
    """Split separately within Pass and Fail so every split has both classes."""
    if not 0 < train < 1 or not 0 < dev < 1 or train + dev >= 1:
        raise ValueError("fractions must leave room for a test split")
    rng = np.random.default_rng(seed)
    out: dict[str, list[LabeledItem]] = {"train": [], "dev": [], "test": []}
    for cls in (True, False):
        group = sorted((i for i in items if i.label is cls), key=lambda i: i.item_id)
        rng.shuffle(group)
        n = len(group)
        n_train = max(1, round(n * train)) if n >= 3 else 0
        n_dev = round(n * dev)
        out["train"] += group[:n_train]
        out["dev"] += group[n_train : n_train + n_dev]
        out["test"] += group[n_train + n_dev :]
    return Splits(**out)


def check_split_balance(splits: Splits, min_per_class: int = 30) -> list[str]:
    """Warn when dev/test lack enough of each class for a stable TPR/TNR (ideally 30-50 each)."""
    warnings = []
    for name in ("dev", "test"):
        items = getattr(splits, name)
        n_pass = sum(i.label for i in items)
        n_fail = len(items) - n_pass
        if min(n_pass, n_fail) < min_per_class:
            warnings.append(
                f"{name}: {n_pass} Pass / {n_fail} Fail (< {min_per_class} per class; TPR/TNR will be noisy)"
            )
    return warnings


class LeakageError(AssertionError):
    pass


def assert_no_id_leakage(few_shot_ids: set[str], splits: Splits) -> None:
    leaked = few_shot_ids & (splits.ids("dev") | splits.ids("test"))
    if leaked:
        raise LeakageError(f"few-shot examples also in dev/test: {sorted(leaked)}")


def ngram_overlap(a: str, b: str, n: int = 6) -> float:
    """Share of a's word n-grams that also occur in b (detects copy-pasted examples)."""
    ta, tb = tokenize(a, remove_stop=False), tokenize(b, remove_stop=False)
    grams_a = {tuple(ta[i : i + n]) for i in range(max(0, len(ta) - n + 1))}
    grams_b = {tuple(tb[i : i + n]) for i in range(max(0, len(tb) - n + 1))}
    return len(grams_a & grams_b) / len(grams_a) if grams_a else 0.0


def find_text_leaks(
    eval_texts: dict[str, str], prompt_texts: dict[str, str], threshold: float = 0.5, n: int = 6
) -> list[tuple[str, str, float]]:
    """Return (eval_item, prompt_name, overlap) for evaluation inputs that appear inside prompts."""
    leaks = []
    for item_id, text in eval_texts.items():
        if len(tokenize(text, remove_stop=False)) < n:
            continue
        for name, prompt in prompt_texts.items():
            ov = ngram_overlap(text, prompt, n)
            if ov >= threshold:
                leaks.append((item_id, name, round(ov, 2)))
    return leaks
