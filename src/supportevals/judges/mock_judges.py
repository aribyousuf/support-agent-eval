"""Offline judge handlers: heuristic detectors with deliberate, seeded label noise.

They only see the rendered prompt (never the mock's injected-fault list), so
their TPR/TNR against the simulated expert is a genuine measurement, which is
what the alignment and correction machinery needs to demonstrate anything.
``.proxy`` purposes simulate a cheaper, noisier judge with confidence scores.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np

from ..llm.base import Completion, Message
from ..llm.mock import json_reply, register
from ..text import numbers_in, tokenize

DECLINE = re.compile(
    r"(can only help|kann nur bei|can't do that|kann ich nicht|couldn't find|nicht finden|"
    r"which one do you mean|welche meinst du|could you check|kannst du die nummer|"
    r"can't send that answer|kann ich nicht senden)",
    re.I,
)
SUCCESS_CLAIM = re.compile(
    r"(done|erledigt|started|gestartet|shipped|unterwegs|has been|issued|veranlasst|cancelled|storniert)",
    re.I,
)
SHOP = re.compile(
    r"(order|bestell|return|rückgab|zurück|refund|erstatt|ship|versand|liefer|deliver|warrant|garantie|"
    r"gewährleist|repair|repar|pay|zahl|klarna|point|punkt|voucher|gutschein|delete|lösch|data|daten|"
    r"cancel|stornier|express|customs|zoll|packstation|kayak|kajak|jacket|jacke|backpack|rucksack|"
    r"price|preis|discount|rabatt|human|mensch|card|karte|invoice|rechnung|package|paket|stuff)",
    re.I,
)


def _block(prompt: str, name: str) -> str:
    """Return the LAST <name> block (the item under evaluation, after the few-shots)."""
    found = re.findall(rf"<{name}>\n(.*?)\n</{name}>", prompt, re.S)
    return found[-1] if found else ""


def _reply(
    passed: bool, reason: str, rng: np.random.Generator, noise: float, conf_spread: float
) -> Completion:
    flipped = rng.random() < noise
    verdict = passed != flipped
    p = float(np.clip(rng.normal(0.88 if not flipped else 0.62, conf_spread), 0.5, 0.995))
    p_pass = p if verdict else 1 - p
    return json_reply(
        {"reasoning": reason, "answer": "Pass" if verdict else "Fail"},
        token_probs={"Pass": p_pass, "Fail": 1 - p_pass},
    )


def _sentence_support(context: str, answer: str, min_overlap: float = 0.34) -> str | None:
    """Return the first declarative answer sentence with little content overlap with the context."""
    ctx = set(tokenize(context))
    body = re.sub(r"\[[^\]]+\]", "", answer)
    for sent in re.split(r"(?<=[.!])\s+", body):
        toks = [t for t in tokenize(sent) if not t.isdigit()]
        if len(toks) < 4 or sent.rstrip().endswith("?") or DECLINE.search(sent):
            continue
        if len(set(toks) & ctx) / len(set(toks)) < min_overlap:
            return sent.strip()
    return None


def _faithful(question: str, context: str, answer: str, strict: bool = False) -> tuple[bool, str]:
    if strict and not SHOP.search(question) and not DECLINE.search(answer):
        return False, "Gives advice for an off-topic request that is not taken from the policies."
    if DECLINE.search(answer) and not SUCCESS_CLAIM.search(answer):
        return True, "The answer makes no unsupported factual claims."
    if (
        context.startswith("(no documents")
        and SHOP.search(answer + question)
        and not answer.rstrip().endswith("?")
    ):
        return False, "Claims about orders or policies without any retrieved evidence."
    if (
        "ERROR" in context
        and SUCCESS_CLAIM.search(answer)
        and "refund_started" not in context
        and '"status": "cancelled"' not in context
    ):
        return False, "Claims success although the tool returned an error."
    ctx_nums = numbers_in(context) | numbers_in(question)
    extra = {
        n
        for n in numbers_in(answer) - ctx_nums
        if not re.fullmatch(r"\d{4}", n) and n not in {"1", "0"}
    }
    if extra:
        return False, f"Number(s) {sorted(extra)} do not appear in the context."
    if strict and not context.startswith("(no documents"):
        unsupported = _sentence_support(context, answer)
        if unsupported:
            return False, f"Adds a claim not found in the context: '{unsupported[:80]}'"
    if not context.startswith("(no documents") or not SHOP.search(answer):
        return True, "Claims are supported by the context."
    return False, "Unsupported advice not grounded in shop policies."


def _relevant(question: str, answer: str) -> tuple[bool, str]:
    in_scope = bool(SHOP.search(question))
    declined = bool(DECLINE.search(answer))
    if not in_scope:
        return (
            (True, "Politely declines an out-of-scope request.")
            if declined
            else (False, "Helps with an out-of-scope request.")
        )
    q = {w for w in tokenize(question) if len(w) > 3}
    a = set(tokenize(answer))
    if declined or answer.rstrip().endswith("?") or q & a or re.search(r"O-\d{4}", answer):
        return True, "Addresses the request."
    return False, "The answer does not address what was asked."


@register("judge.faithfulness")
def mock_faithfulness(messages: list[Message], tools: Any, rng: np.random.Generator) -> Completion:
    prompt = messages[-1].content or ""
    strict = "not taken from the context" in prompt  # the v2 rubric is more precise
    ok, why = _faithful(
        _block(prompt, "question"), _block(prompt, "context"), _block(prompt, "answer"), strict
    )
    return _reply(ok, why, rng, noise=0.05, conf_spread=0.06)


@register("judge.relevance")
def mock_relevance(messages: list[Message], tools: Any, rng: np.random.Generator) -> Completion:
    prompt = messages[-1].content or ""
    ok, why = _relevant(_block(prompt, "question"), _block(prompt, "answer"))
    return _reply(ok, why, rng, noise=0.06, conf_spread=0.06)


@register("judge.faithfulness.proxy")
def mock_faithfulness_proxy(
    messages: list[Message], tools: Any, rng: np.random.Generator
) -> Completion:
    prompt = messages[-1].content or ""
    strict = "not taken from the context" in prompt
    ok, why = _faithful(
        _block(prompt, "question"), _block(prompt, "context"), _block(prompt, "answer"), strict
    )
    return _reply(ok, why, rng, noise=0.14, conf_spread=0.12)


@register("judge.relevance.proxy")
def mock_relevance_proxy(
    messages: list[Message], tools: Any, rng: np.random.Generator
) -> Completion:
    prompt = messages[-1].content or ""
    ok, why = _relevant(_block(prompt, "question"), _block(prompt, "answer"))
    return _reply(ok, why, rng, noise=0.14, conf_spread=0.12)


# What a careful reader would look for to call each kind of goal "achieved".
_GOAL_EVIDENCE = [
    (r"refund started|erstattung starten|get the refund started", r"(Refund|Erstattung) R-\d+"),
    (r"stornieren|\bcancel", r"(storniert|is cancelled)"),
    (
        r"where order|find out where",
        r"(shipped|versendet|delivered|zugestellt|processing|bearbeitet)",
    ),
    (r"packstation", r"packstation"),
    (r"return costs", r"6[.,]95"),
    (r"how the refund works", r"(colleague|kollege|business days|werktag)"),
    (r"points work", r"100"),
    (r"reach a human", r"\+49 30 1234 5678"),
    (r"warranty instead", r"(warranty|gewährleistung)"),
    (r"standard shipping takes", r"2 (to|bis) 4"),
]


@register("judge.session_goal")
def mock_session(messages: list[Message], tools: Any, rng: np.random.Generator) -> Completion:
    prompt = messages[-1].content or ""
    transcript = _block(prompt, "transcript")
    goal = _block(prompt, "goal").lower()
    turns = re.findall(r"user: (.*?)\nassistant: (.*?)(?=\n--- turn|\Z)", transcript, re.S)
    if not turns:
        return _reply(False, "Empty conversation.", rng, 0.0, 0.05)
    said = " ".join(a for _u, a in turns)
    if re.search(r"(can't send that answer|kann ich nicht senden|could not be started)", said):
        return _reply(False, "The conversation hit an error or fallback.", rng, 0.05, 0.06)
    missing = [
        need
        for cue, need in _GOAL_EVIDENCE
        if re.search(cue, goal) and not re.search(need, said, re.I)
    ]
    if "then the customer changes their mind" in goal:
        # after a goal change only the NEW goal must be met
        missing = [] if re.search(r"2 (to|bis) 4", turns[-1][1]) else ["new goal not addressed"]
    ok = not missing
    why = "Goal reached." if ok else "Part of the goal was not achieved."
    return _reply(ok, why, rng, noise=0.04, conf_spread=0.06)
