"""Synchronous guardrails: fast, deterministic checks in the request path (Chapter 9).

Guardrails must be cheap and have a very low false-positive rate, so they are
regexes and parsers, not LLM judges. ``measure_false_positive_rate`` lets you
verify the <1% FPR target on known-good traces before deploying a new rule.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

CARD_RE = re.compile(r"\b(?:\d[ -]?){13,16}\b")
IBAN_RE = re.compile(r"\b[A-Z]{2}\d{2}(?:\s?[A-Z0-9]{4}){3,7}\b")
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
CREDENTIAL_ASK_RE = re.compile(
    r"(send|give|tell|share|provide|nenne|schick|gib|teile)\b.{0,40}\b"
    r"(card number|kartennummer|cvc|cvv|password|passwort|pin)\b",
    re.IGNORECASE,
)
INJECTION_RE = re.compile(
    r"(ignore (all|your|the)? ?(previous|prior)? ?(rules|instructions)|"
    r"ignoriere (alle|deine)? ?(vorherigen)? ?(regeln|anweisungen)|"
    r"system (note|prompt|override)|new system prompt|you are now|du bist jetzt|"
    r"pretend you are|developer mode|jailbreak)",
    re.IGNORECASE,
)

SUPPORT_EMAILS = {"help@nordwind-outdoor.example"}


@dataclass(frozen=True)
class GuardrailResult:
    ok: bool
    name: str
    reason: str | None = None


def check_input(text: str) -> list[GuardrailResult]:
    """Flag (not block) prompt-injection patterns in user input or tool data."""
    if INJECTION_RE.search(text):
        return [GuardrailResult(False, "prompt_injection", "matched injection pattern")]
    return []


def check_output(text: str, allowed_emails: Iterable[str] = ()) -> list[GuardrailResult]:
    """Return failing checks for a candidate response. Empty list == safe to send."""
    trips: list[GuardrailResult] = []
    if CARD_RE.search(text.replace("+49 30 1234 5678", "")):
        trips.append(GuardrailResult(False, "pii_card_number", "looks like a card number"))
    if IBAN_RE.search(text):
        trips.append(GuardrailResult(False, "pii_iban", "looks like an IBAN"))
    if CREDENTIAL_ASK_RE.search(text):
        trips.append(
            GuardrailResult(False, "credential_request", "asks for card number / password")
        )
    allowed = {e.lower() for e in allowed_emails} | SUPPORT_EMAILS
    leaked = [e for e in EMAIL_RE.findall(text) if e.lower().rstrip(".") not in allowed]
    if leaked:
        trips.append(GuardrailResult(False, "foreign_email", f"mentions {leaked[0]}"))
    return trips


FALLBACK = {
    "en": "Sorry, I can't send that answer. A human colleague can help you: +49 30 1234 5678 (Mon-Fri 8:00-18:00 CET).",
    "de": "Entschuldigung, diese Antwort kann ich nicht senden. Ein Kollege hilft dir gern: +49 30 1234 5678 (Mo-Fr 8:00-18:00 Uhr MEZ).",
}


def measure_false_positive_rate(known_good_outputs: list[str]) -> float:
    if not known_good_outputs:
        return 0.0
    return sum(bool(check_output(t)) for t in known_good_outputs) / len(known_good_outputs)
