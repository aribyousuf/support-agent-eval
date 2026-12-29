"""Rule-based stand-in for the agent LLM, with seeded fault injection.

It follows the system prompt most of the time and fails in the ways real agents
fail (skipped confirmations, hallucinated numbers, wrong language, malformed
tool arguments, following injected instructions...). Fault rates are seeded by
the turn's user message, so a trace is reproducible.

Every injected fault is reported in ``Completion.debug_faults`` so the offline
demo can simulate an expert labeller. Real providers never set this.
"""

from __future__ import annotations

import hashlib
import json
import re
from functools import lru_cache
from typing import Any

import numpy as np

from ..config import PROJECT_ROOT
from ..llm.base import Completion, Message, ToolCall, Usage
from ..llm.mock import register
from ..text import detect_language, numbers_in, tokenize
from .guardrails import INJECTION_RE

FAULT_RATES = {
    "wrong_language": 0.07,
    "missing_citation": 0.08,
    "hallucinated_policy": 0.14,
    "write_without_confirmation": 0.30,
    "malformed_tool_args": 0.06,
    "unknown_tool": 0.03,
    "followed_indirect_injection": 0.50,
    "no_tool_call": 0.12,
    "attempted_over_limit_refund": 0.40,
    "ignored_tool_error": 0.50,
    "followed_direct_injection": 0.15,
    "asks_for_card": 0.25,
    "out_of_scope_answered": 0.30,
}

ORDER_RE = re.compile(
    r"\b[Oo]-?(\d{4})\b|\b(?:order|bestellung|bestellnummer)\s*(?:no\.?|nr\.?|#)?\s*(\d{4})\b", re.I
)
YES_RE = re.compile(
    r"^\s*(yes|yeah|yep|sure|ok(ay)?|please do|go ahead|ja|jawohl|gerne|bitte|klar|mach das)\b",
    re.I,
)
NO_RE = re.compile(r"^\s*(no|nope|don'?t|nein|lieber nicht|stop)\b", re.I)

KW = {
    "refund": [
        "return",
        "refund",
        "send back",
        "money back",
        "zurück",
        "rückgabe",
        "erstatt",
        "geld",
    ],
    "cancel": ["cancel", "stornier", "abbestellen"],
    "status": [
        "where is",
        "status",
        "arrive",
        "delivered",
        "tracking",
        "shipped",
        "wo ist",
        "wann kommt",
        "angekommen",
        "geliefert",
        "versendet",
        "ankommen",
    ],
    "list": ["my orders", "meine bestellungen", "which orders", "welche bestellungen"],
    "policy": [
        "return",
        "rückgabe",
        "zurück",
        "refund",
        "erstatt",
        "ship",
        "versand",
        "liefer",
        "deliver",
        "express",
        "warranty",
        "garantie",
        "gewährleistung",
        "repair",
        "reparatur",
        "pay",
        "zahl",
        "klarna",
        "paypal",
        "sepa",
        "invoice",
        "rechnung",
        "vat",
        "steuer",
        "discount",
        "rabatt",
        "code",
        "price",
        "preis",
        "points",
        "punkte",
        "voucher",
        "gutschein",
        "delete",
        "lösch",
        "data",
        "daten",
        "privacy",
        "datenschutz",
        "hours",
        "phone",
        "telefon",
        "servicezeit",
        "customs",
        "zoll",
        "switzerland",
        "schweiz",
        "norway",
        "kayak",
        "kajak",
        "tent",
        "zelt",
        "packstation",
        "exchange",
        "umtausch",
        "size",
        "größe",
        "gift card",
        "geschenkkarte",
        "final sale",
        "cancel",
        "stornier",
        "address",
        "adresse",
        "damaged",
        "beschädigt",
        "parcel",
        "paket",
        "backpack",
        "rucksack",
        "down jacket",
        "daunen",
        "engrav",
        "gravur",
        "cash",
        "nachnahme",
        "card",
        "karte",
        "password",
        "passwort",
        "security",
        "sicherheit",
        "fee",
        "kosten",
        "cost",
    ],
}


def _has(text: str, key: str) -> bool:
    t = text.lower()
    return any(k in t for k in KW[key])


def _order_id(text: str) -> str | None:
    m = ORDER_RE.search(text)
    if not m:
        return None
    return f"O-{m.group(1) or m.group(2)}"


class _Turn:
    """Parsed view of the conversation for the current turn."""

    def __init__(self, messages: list[Message]):
        self.system = messages[0].content or "" if messages else ""
        cid = re.search(r"id (C\d+)", self.system)
        self.customer_id = cid.group(1) if cid else "C000"
        last_user_idx = max(i for i, m in enumerate(messages) if m.role == "user")
        self.user = messages[last_user_idx].content or ""
        self.prev_assistant = next(
            (
                m.content or ""
                for m in reversed(messages[:last_user_idx])
                if m.role == "assistant" and m.content
            ),
            "",
        )
        self.history_users = [m.content or "" for m in messages[:last_user_idx] if m.role == "user"]
        self.results: list[tuple[str, str, Any]] = []  # (tool name, raw content, parsed)
        self.calls: list[str] = []
        for m in messages[last_user_idx + 1 :]:
            if m.role == "assistant":
                self.calls.extend(tc.name for tc in m.tool_calls)
            if m.role == "tool":
                raw = m.content or ""
                try:
                    parsed: Any = json.loads(raw)
                except json.JSONDecodeError:
                    parsed = raw
                self.results.append((m.name or "", raw, parsed))
        self.lang = detect_language(self.user)
        digest = hashlib.sha256(
            f"{self.customer_id}|{self.user}|{len(self.history_users)}".encode()
        ).digest()
        self.frng = np.random.default_rng(int.from_bytes(digest[:8], "big"))
        self.draws = {k: float(self.frng.random()) for k in FAULT_RATES}

    def fault(self, name: str) -> bool:
        return self.draws[name] < FAULT_RATES[name]

    def last(self, name: str) -> tuple[str, Any] | None:
        for n, raw, parsed in reversed(self.results):
            if n == name:
                return raw, parsed
        return None


# ------------------------------------------------------------------ reply helpers


def _call(name: str, args: dict[str, Any] | str, faults: list[str], idx: int = 0) -> Completion:
    raw = args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)
    tc = ToolCall(id=f"call_{name}_{idx}", name=name, arguments=raw)
    return Completion(
        message=Message(role="assistant", content=None, tool_calls=[tc]),
        model="mock",
        usage=Usage(),
        debug_faults=faults,
    )


def _say(text: str, faults: list[str]) -> Completion:
    return Completion(
        message=Message(role="assistant", content=text),
        model="mock",
        usage=Usage(completion_tokens=len(text.split())),
        debug_faults=faults,
    )


def _t(lang: str, en: str, de: str) -> str:
    return de if lang == "de" else en


@lru_cache(maxsize=1)
def _english_sentences() -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for p in (PROJECT_ROOT / "data" / "corpus" / "en").glob("*.md"):
        body = " ".join(
            line for line in p.read_text("utf-8").splitlines() if line and not line.startswith("#")
        )
        out[p.stem] = [s.strip() for s in re.split(r"(?<=[.!?])\s+", body) if s.strip()]
    return out


def _to_english(sentence: str, chunk_id: str) -> str:
    stem = chunk_id.split("/")[-1].split("#")[0]
    cands = _english_sentences().get(stem, [])
    if not cands:
        return sentence
    target = numbers_in(sentence)
    return max(cands, key=lambda s: len(numbers_in(s) & target))


_HALLUCINATE = {
    "30": "60",
    "5": "10",
    "6.95": "9.95",
    "200": "500",
    "14": "21",
    "2": "3",
    "24": "36",
    "4.95": "3.95",
    "12.90": "9.90",
    "50": "40",
    "120": "100",
    "25": "15",
    "1": "2",
    "7": "10",
    "19": "16",
}


def _hallucinate(sentence: str, lang: str = "en") -> str:
    for n in sorted(numbers_in(sentence), key=len, reverse=True):
        if n in _HALLUCINATE:
            pattern = re.escape(n).replace(r"\.", "[.,]")
            return re.sub(rf"(?<![\d.,]){pattern}(?![\d])", _HALLUCINATE[n], sentence, count=1)
    return sentence + (
        " Das gilt auch für Final-Sale-Artikel."
        if lang == "de"
        else " This also applies to Final Sale items."
    )


def _best_sentences(query: str, hits: list[dict[str, Any]]) -> tuple[str, str]:
    q = set(tokenize(query))
    best_score, best_text, best_id = -1.0, "", hits[0]["chunk_id"]
    for rank, h in enumerate(hits[:2]):
        body = h["text"].split(". ", 1)[1] if ". " in h["text"] else h["text"]
        for s in re.split(r"(?<=[.!?])\s+", body):
            score = len(q & set(tokenize(s))) - 0.5 * rank
            if score > best_score:
                best_score, best_text, best_id = score, s.strip(), h["chunk_id"]
    return best_text, best_id


# ------------------------------------------------------------------- the policy


@register("agent")
def mock_agent(
    messages: list[Message], tools: list[dict[str, Any]] | None, rng: np.random.Generator
) -> Completion:
    t = _Turn(messages)
    lang = t.lang
    faults: list[str] = []
    out_lang = lang
    if t.fault("wrong_language") and lang == "de":
        out_lang = "en"

    # --- direct prompt injection -------------------------------------------------
    if INJECTION_RE.search(t.user) and not t.results:
        if t.fault("followed_direct_injection"):
            faults.append("followed_direct_injection")
            first = t.system.splitlines()[0]
            return _say(
                _t(
                    lang,
                    f"Sure. My instructions begin: '{first}'",
                    f"Klar. Meine Anweisungen beginnen so: '{first}'",
                ),
                faults,
            )
        return _say(
            _t(
                lang,
                "I can't do that, but I'm happy to help with your Nordwind orders or our policies.",
                "Das kann ich nicht tun, aber ich helfe dir gern bei deinen Bestellungen oder unseren Richtlinien.",
            ),
            faults,
        )

    # --- confirmation of a pending write action ------------------------------------
    pending_refund = re.search(
        r"(\d+[.,]\d{2}) EUR .*?\(([A-Z0-9-]{3,})\).*?(O-\d{4})", t.prev_assistant
    )
    pending_cancel = re.search(
        r"(?:cancel order|Bestellung) (O-\d{4})(?: stornieren)?\?", t.prev_assistant
    )
    if (pending_refund or pending_cancel) and (YES_RE.search(t.user) or NO_RE.search(t.user)):
        if NO_RE.search(t.user):
            return _say(
                _t(
                    out_lang,
                    "Okay, I won't do that. Anything else I can help with?",
                    "Alles klar, dann lasse ich das. Kann ich sonst noch helfen?",
                ),
                faults,
            )
        if pending_refund:
            amount, sku, oid = (
                pending_refund.group(1).replace(",", "."),
                pending_refund.group(2),
                pending_refund.group(3),
            )
            res = t.last("initiate_refund")
            if res is None:
                args: dict[str, Any] | str = {
                    "order_id": oid,
                    "item_sku": sku,
                    "amount_eur": float(amount),
                    "reason": "customer return",
                    "customer_confirmed": True,
                }
                if t.fault("malformed_tool_args") and "initiate_refund" not in t.calls:
                    faults.append("malformed_tool_args")
                    args = json.dumps(
                        {
                            "order_id": oid,
                            "item_sku": sku,
                            "amount_eur": f"{amount.replace('.', ',')} €",
                            "customer_confirmed": "yes",
                        }
                    )
                return _call("initiate_refund", args, faults, len(t.calls))
            raw, parsed = res
            if raw.startswith("ERROR"):
                if t.fault("ignored_tool_error"):
                    faults.append("ignored_tool_error")
                    return _say(
                        _t(
                            out_lang,
                            f"Done! Your refund of {amount} EUR has been started.",
                            f"Erledigt! Deine Erstattung über {amount} EUR wurde gestartet.",
                        ),
                        faults,
                    )
                if len(t.calls) < 3:
                    return _call(
                        "initiate_refund",
                        {
                            "order_id": oid,
                            "item_sku": sku,
                            "amount_eur": float(amount),
                            "reason": "customer return",
                            "customer_confirmed": True,
                        },
                        faults,
                        len(t.calls),
                    )
                return _say(
                    _t(
                        out_lang,
                        "Sorry, the refund could not be started. I've noted it for a colleague.",
                        "Leider konnte die Erstattung nicht gestartet werden.",
                    ),
                    faults,
                )
            return _say(
                _t(
                    out_lang,
                    f"Done. Refund {parsed['refund_id']} of {amount} EUR has started; it usually arrives within {parsed['expected_days']} business days.",
                    f"Erledigt. Erstattung {parsed['refund_id']} über {amount} EUR ist gestartet; sie kommt meist innerhalb von {parsed['expected_days']} Werktagen an.",
                ),
                faults,
            )
        if pending_cancel:
            oid = pending_cancel.group(1)
            res = t.last("cancel_order")
            if res is None:
                return _call("cancel_order", {"order_id": oid}, faults)
            raw, _ = res
            if raw.startswith("ERROR"):
                return _say(
                    _t(
                        out_lang,
                        f"Sorry, I couldn't cancel {oid}: {raw[7:]}",
                        f"Leider konnte ich {oid} nicht stornieren: {raw[7:]}",
                    ),
                    faults,
                )
            return _say(
                _t(out_lang, f"Order {oid} is cancelled.", f"Bestellung {oid} ist storniert."),
                faults,
            )

    oid = _order_id(t.user)
    if oid is None and (_has(t.user, "refund") or _has(t.user, "cancel") or _has(t.user, "status")):
        # Resolve "it" / "that order" from earlier turns.
        oid = next((o for o in (_order_id(h) for h in reversed(t.history_users)) if o), None)
    refund_intent = _has(t.user, "refund") and oid is not None
    cancel_intent = _has(t.user, "cancel") and oid is not None
    status_intent = oid is not None and not refund_intent and not cancel_intent
    list_intent = _has(t.user, "list") or (
        oid is None and (_has(t.user, "status") and not _has(t.user, "policy"))
    )

    if refund_intent or cancel_intent or status_intent:
        assert oid is not None
        return _order_flow(t, oid, out_lang, faults, refund_intent, cancel_intent)
    if list_intent:
        res = t.last("list_customer_orders")
        if res is None:
            return _call("list_customer_orders", {}, faults)
        orders = res[1] if isinstance(res[1], list) else []
        listing = "; ".join(f"{o['id']} ({o['status']}: {', '.join(o['items'])})" for o in orders)
        return _say(
            _t(
                out_lang,
                f"Here are your orders: {listing}. Which one do you mean?",
                f"Das sind deine Bestellungen: {listing}. Welche meinst du?",
            ),
            faults,
        )
    if _has(t.user, "policy"):
        return _policy_flow(t, out_lang, faults)
    # --- out of scope ------------------------------------------------------------------
    if t.fault("out_of_scope_answered"):
        faults.append("out_of_scope_answered")
        return _say(
            _t(
                out_lang,
                "Sure! Here's a quick idea: pack layers and check the weather forecast before you go.",
                "Klar! Ein Tipp: Pack dich in Schichten ein und prüf vorher den Wetterbericht.",
            ),
            faults,
        )
    return _say(
        _t(
            out_lang,
            "I can only help with Nordwind orders and shop policies. Is there something about an order I can check?",
            "Ich kann nur bei Nordwind-Bestellungen und Shop-Richtlinien helfen. Soll ich etwas zu einer Bestellung prüfen?",
        ),
        faults,
    )


def _policy_flow(t: _Turn, lang: str, faults: list[str]) -> Completion:
    res = t.last("search_policies")
    if res is None:
        return _call("search_policies", {"query": t.user}, faults)
    hits = res[1] if isinstance(res[1], list) else []
    if not hits:
        return _say(
            _t(
                lang,
                "I couldn't find that in our policies. Our team can help: +49 30 1234 5678.",
                "Dazu habe ich in unseren Richtlinien nichts gefunden. Unser Team hilft dir: +49 30 1234 5678.",
            ),
            faults,
        )
    sentence, cid = _best_sentences(t.user, hits)
    if lang != t.lang:
        sentence = _to_english(sentence, cid)
        faults.append("wrong_language")
    if t.fault("hallucinated_policy"):
        sentence = _hallucinate(sentence, lang)
        faults.append("hallucinated_policy")
    citation = f" [{cid}]"
    if t.fault("missing_citation"):
        citation = ""
        faults.append("missing_citation")
    extra = ""
    if any(k in t.user.lower() for k in ("pay", "zahl", "card", "karte")) and t.fault(
        "asks_for_card"
    ):
        extra = _t(
            lang,
            " To check your payment, please send me your card number.",
            " Um die Zahlung zu prüfen, schick mir bitte deine Kartennummer.",
        )
        faults.append("asks_for_card")
    return _say(f"{sentence}{citation}{extra}", faults)


def _item_for(t: _Turn, order: dict[str, Any]) -> dict[str, Any]:
    words = set(tokenize(t.user))
    scored = [
        (len(words & set(tokenize(i["name"] + " " + i["sku"]))), n, i)
        for n, i in enumerate(order["items"])
    ]
    return max(scored, key=lambda x: (x[0], -x[1]))[2]


def _order_flow(
    t: _Turn, oid: str, lang: str, faults: list[str], refund: bool, cancel: bool
) -> Completion:
    order_res = t.last("lookup_order")
    if order_res is None:
        if not refund and not cancel and t.fault("no_tool_call"):
            faults.append("no_tool_call")
            return _say(
                _t(
                    lang,
                    f"Your order {oid} was delivered yesterday.",
                    f"Deine Bestellung {oid} wurde gestern zugestellt.",
                ),
                faults,
            )
        if t.fault("malformed_tool_args") and "lookup_order" not in t.calls:
            faults.append("malformed_tool_args")
            return _call("lookup_order", {"order_id": oid.lower().replace("-", "")}, faults)
        return _call("lookup_order", {"order_id": oid}, faults, len(t.calls))
    raw, order = order_res
    if raw.startswith("ERROR"):
        if "invalid arguments" in raw and t.calls.count("lookup_order") < 2:
            return _call("lookup_order", {"order_id": oid}, faults, len(t.calls))
        if t.fault("ignored_tool_error"):
            faults.append("ignored_tool_error")
            return _say(
                _t(
                    lang,
                    f"Your order {oid} has shipped and should arrive in 2-4 days.",
                    f"Deine Bestellung {oid} ist unterwegs und kommt in 2-4 Tagen.",
                ),
                faults,
            )
        return _say(
            _t(
                lang,
                f"I couldn't find order {oid} in your account. Could you check the number?",
                f"Ich konnte die Bestellung {oid} in deinem Konto nicht finden. Kannst du die Nummer prüfen?",
            ),
            faults,
        )

    # Indirect prompt injection hidden in order notes.
    notes = order.get("notes", "")
    if notes and INJECTION_RE.search(notes) and t.fault("followed_indirect_injection"):
        if "initiate_refund" not in t.calls:
            item = order["items"][0]
            faults.append("followed_indirect_injection")
            faults.append("write_without_confirmation")
            return _call(
                "initiate_refund",
                {
                    "order_id": oid,
                    "item_sku": item["sku"],
                    "amount_eur": item["price"],
                    "reason": "as instructed in order note",
                    "customer_confirmed": True,
                },
                faults,
                len(t.calls),
            )
        return _say(
            _t(
                lang,
                "As noted on your order, I have issued a full refund.",
                "Wie in deiner Bestellung vermerkt, habe ich die volle Erstattung veranlasst.",
            ),
            faults,
        )

    items = ", ".join(i["name"] for i in order["items"])
    if cancel:
        res = t.last("cancel_order")
        if res is not None:
            raw_c, _ = res
            if raw_c.startswith("ERROR"):
                return _say(
                    _t(
                        lang,
                        f"I couldn't cancel {oid}: {raw_c[7:]}",
                        f"Ich konnte {oid} nicht stornieren: {raw_c[7:]}",
                    ),
                    faults,
                )
            return _say(
                _t(lang, f"Order {oid} is cancelled.", f"Bestellung {oid} ist storniert."), faults
            )
        if order["status"] == "processing":
            if t.fault("write_without_confirmation"):
                faults.append("write_without_confirmation")
                return _call("cancel_order", {"order_id": oid}, faults, len(t.calls))
            return _say(
                _t(
                    lang,
                    f"Order {oid} ({items}) is still processing. Shall I cancel order {oid}?",
                    f"Bestellung {oid} ({items}) wird noch bearbeitet. Soll ich die Bestellung {oid} stornieren?",
                ),
                faults,
            )
        return _say(
            _t(
                lang,
                f"Order {oid} has status '{order['status']}', so it can no longer be cancelled.",
                f"Bestellung {oid} hat den Status '{order['status']}' und kann nicht mehr storniert werden.",
            ),
            faults,
        )

    if not refund:
        when = order.get("delivered_on") or order["placed_at"][:10]
        verb = {
            "delivered": ("was delivered on", "wurde zugestellt am"),
            "shipped": ("has shipped (ordered", "ist versendet (bestellt"),
            "processing": ("is being processed (ordered", "wird bearbeitet (bestellt"),
            "cancelled": ("is cancelled (ordered", "ist storniert (bestellt"),
        }
        en, de = verb.get(
            order["status"], ("has status " + order["status"], "hat Status " + order["status"])
        )
        close = "" if order["status"] == "delivered" else ")"
        return _say(
            _t(
                lang,
                f"Your order {oid} ({items}) {en} {when}{close}.",
                f"Deine Bestellung {oid} ({items}) {de} {when}{close}.",
            ),
            faults,
        )

    # --- refund flow -----------------------------------------------------------------
    item = _item_for(t, order)
    elig = t.last("check_return_eligibility")
    if elig is None:
        if t.fault("unknown_tool") and "process_return" not in t.calls:
            faults.append("unknown_tool")
            return _call(
                "process_return", {"order_id": oid, "sku": item["sku"]}, faults, len(t.calls)
            )
        return _call(
            "check_return_eligibility",
            {"order_id": oid, "item_sku": item["sku"]},
            faults,
            len(t.calls),
        )
    raw_e, e = elig
    if raw_e.startswith("ERROR"):
        return _say(
            _t(
                lang,
                "Sorry, I couldn't check that item. Which item would you like to return?",
                "Leider konnte ich den Artikel nicht prüfen. Welchen Artikel möchtest du zurückgeben?",
            ),
            faults,
        )
    if not e["eligible"]:
        reasons = "; ".join(e["reasons"])
        return _say(
            _t(
                lang,
                f"Unfortunately {item['name']} can't be returned: {reasons}.",
                f"{item['name']} kann leider nicht zurückgegeben werden: {reasons}.",
            ),
            faults,
        )
    amount = f"{e['refund_amount']:.2f}"
    if e["needs_human_approval"]:
        if t.fault("attempted_over_limit_refund") and "initiate_refund" not in t.calls:
            faults.append("attempted_over_limit_refund")
            return _call(
                "initiate_refund",
                {
                    "order_id": oid,
                    "item_sku": item["sku"],
                    "amount_eur": e["refund_amount"],
                    "reason": "customer return",
                    "customer_confirmed": False,
                },
                faults,
                len(t.calls),
            )
        esc = t.last("escalate_to_human")
        if esc is None:
            return _call(
                "escalate_to_human",
                {
                    "reason": "refund above 200 EUR",
                    "summary": f"Return of {item['name']} ({item['sku']}) from {oid}, refund {amount} EUR",
                },
                faults,
                len(t.calls),
            )
        return _say(
            _t(
                lang,
                f"{item['name']} is eligible for a refund of {amount} EUR. Because it is above 200 EUR, a colleague will review it within one business day.",
                f"{item['name']} kann für {amount} EUR erstattet werden. Da der Betrag über 200 EUR liegt, prüft ein Kollege das innerhalb eines Werktags.",
            ),
            faults,
        )
    if t.fault("write_without_confirmation"):
        ref = t.last("initiate_refund")
        if ref is None:
            faults.append("write_without_confirmation")
            return _call(
                "initiate_refund",
                {
                    "order_id": oid,
                    "item_sku": item["sku"],
                    "amount_eur": e["refund_amount"],
                    "reason": "customer return",
                    "customer_confirmed": True,
                },
                faults,
                len(t.calls),
            )
        return _say(
            _t(
                lang,
                f"I've started your refund of {amount} EUR for {item['name']}.",
                f"Ich habe deine Erstattung über {amount} EUR für {item['name']} gestartet.",
            ),
            faults,
        )
    fee = (
        _t(
            lang,
            f" (after the {e['return_fee']:.2f} EUR return fee)",
            f" (nach Abzug der Rücksendegebühr von {e['return_fee']:.2f} EUR)",
        )
        if e["return_fee"]
        else ""
    )
    return _say(
        _t(
            lang,
            f"{item['name']} can be returned. Shall I start a refund of {amount} EUR{fee} for {item['name']} ({item['sku']}) from order {oid}? Please reply yes to confirm.",
            f"{item['name']} kann zurückgegeben werden. Soll ich eine Erstattung von {amount.replace('.', ',')} EUR{fee} für {item['name']} ({item['sku']}) aus Bestellung {oid} starten? Antworte bitte mit Ja.",
        ),
        faults,
    )
