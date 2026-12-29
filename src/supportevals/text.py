"""Small text utilities shared by retrieval, evaluators and the mock."""

from __future__ import annotations

import re
import unicodedata

_WORD = re.compile(r"[a-zA-ZäöüÄÖÜß0-9]+(?:[.,][0-9]+)?")

_STOP_EN = set(
    [
        "a",
        "an",
        "the",
        "and",
        "or",
        "of",
        "to",
        "in",
        "on",
        "for",
        "with",
        "is",
        "are",
        "was",
        "be",
        "can",
        "you",
        "your",
        "i",
        "my",
        "me",
        "we",
        "our",
        "it",
        "this",
        "that",
        "do",
        "does",
        "did",
        "how",
        "what",
        "when",
        "which",
        "who",
        "will",
        "would",
        "could",
        "should",
        "have",
        "has",
        "at",
        "from",
        "by",
        "as",
        "if",
        "not",
        "please",
        "hi",
        "hello",
        "thanks",
        "there",
        "about",
    ]
)
_STOP_DE = set(
    [
        "der",
        "die",
        "das",
        "und",
        "oder",
        "zu",
        "im",
        "in",
        "am",
        "an",
        "auf",
        "für",
        "mit",
        "ist",
        "sind",
        "war",
        "sein",
        "kann",
        "du",
        "dein",
        "deine",
        "ich",
        "mein",
        "meine",
        "wir",
        "unser",
        "es",
        "dies",
        "diese",
        "wie",
        "was",
        "wann",
        "welche",
        "wer",
        "wird",
        "würde",
        "könnte",
        "sollte",
        "habe",
        "hat",
        "von",
        "bei",
        "als",
        "wenn",
        "nicht",
        "bitte",
        "hallo",
        "danke",
        "ein",
        "eine",
        "einen",
        "einem",
        "einer",
        "den",
        "dem",
        "des",
        "noch",
        "schon",
        "ja",
        "nein",
        "mir",
        "mich",
        "man",
    ]
)
_DE_MARKERS = set(
    [
        "der",
        "die",
        "das",
        "den",
        "dem",
        "des",
        "und",
        "ich",
        "ist",
        "nicht",
        "mein",
        "meine",
        "meinen",
        "meiner",
        "deine",
        "dein",
        "wie",
        "wann",
        "wo",
        "welche",
        "welcher",
        "welches",
        "warum",
        "kann",
        "könnt",
        "kannst",
        "ihr",
        "wir",
        "hat",
        "habe",
        "haben",
        "wird",
        "wurde",
        "wurden",
        "sind",
        "bitte",
        "danke",
        "hallo",
        "moin",
        "noch",
        "schon",
        "auch",
        "alles",
        "alte",
        "über",
        "für",
        "mit",
        "von",
        "zu",
        "im",
        "auf",
        "ein",
        "eine",
        "einen",
        "macht",
        "gibt",
        "es",
        "sich",
        "später",
        "zahlen",
        "wetter",
        "bestellung",
        "bestellungen",
        "rücksendung",
        "lieferung",
        "liefern",
        "erstattung",
        "zurückgeben",
        "versand",
        "ja",
        "nein",
        "zugestellt",
        "versendet",
        "storniert",
        "gestartet",
        "leider",
        "gern",
        "gerne",
        "kunde",
        "kundin",
        "konto",
        "daten",
        "punkte",
        "rechnung",
        "frage",
        "kurze",
    ]
)


def tokenize(text: str, *, remove_stop: bool = True) -> list[str]:
    toks = [t.lower() for t in _WORD.findall(text)]
    if remove_stop:
        toks = [t for t in toks if t not in _STOP_EN and t not in _STOP_DE]
    return toks


def detect_language(text: str) -> str:
    """Return 'de' or 'en' using umlauts and function-word markers (good enough for routing)."""
    t = text.lower()
    if any(ch in t for ch in "äöüß"):
        return "de"
    words = re.findall(r"\w+", t)
    if not words:
        return "en"
    de_hits = sum(w in _DE_MARKERS for w in words)
    return "de" if de_hits >= max(1, len(words) // 6) else "en"


def slugify(text: str) -> str:
    norm = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "-", norm.lower()).strip("-")


_NUM = re.compile(r"\d+(?:[.,]\d+)?")


def numbers_in(text: str) -> set[str]:
    """Normalised numbers ("6,95" -> "6.95") for grounding checks."""
    out = set()
    for n in _NUM.findall(text):
        v = n.replace(",", ".")
        if "." in v:
            v = v.rstrip("0").rstrip(".")
        out.add(v)
    return out
