"""Dimension -> tuple -> query synthesis (Chapter 3).

Asking an LLM for "50 queries" collapses into near-duplicates. Instead we fix
the axes of variation, sample *tuples* (one value per axis) with coverage
guarantees, and only then ask the LLM to phrase each tuple as a query. The
two-step indirection is what buys diversity.
"""

from __future__ import annotations

import itertools
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import yaml

from ..app.tools import Database
from ..llm import LLMClient, Message

# Which customers make sense for which persona (gives the query real order ids).
PERSONA_CUSTOMERS = {
    "first_time_buyer": ["C005", "C004"],
    "frequent_customer": ["C001", "C002"],
    "frustrated_customer": ["C002", "C005", "C001"],
    "abroad_customer": ["C003", "C006", "C004"],
}


@dataclass(frozen=True)
class QueryTuple:
    feature: str
    persona: str
    scenario: str
    language: str
    customer_id: str

    def key(self) -> tuple[str, str, str, str]:
        return (self.feature, self.persona, self.scenario, self.language)


@dataclass
class SyntheticQuery:
    id: str
    query: str
    tuple: QueryTuple

    def to_json(self) -> str:
        return json.dumps(
            {"id": self.id, "query": self.query, "tuple": asdict(self.tuple)}, ensure_ascii=False
        )


def load_dimensions(path: Path) -> dict[str, list[str]]:
    with path.open(encoding="utf-8") as fh:
        dims = yaml.safe_load(fh)
    if not isinstance(dims, dict) or not all(isinstance(v, list) and v for v in dims.values()):
        raise ValueError("dimensions file must map each dimension to a non-empty list")
    return dims


def sample_tuples(dims: dict[str, list[str]], n: int, seed: int = 0) -> list[QueryTuple]:
    """Sample ``n`` distinct tuples, cycling so every value of every dimension appears.

    Pure random sampling over-represents nothing in expectation, but with ~100
    samples over 256 combinations it routinely misses whole values. We shuffle
    the full product and then greedily pick tuples that cover the least-seen
    values first.
    """
    rng = np.random.default_rng(seed)
    names = ["feature", "persona", "scenario", "language"]
    product = list(itertools.product(*(dims[k] for k in names)))
    rng.shuffle(product)
    seen: dict[tuple[str, str], int] = {(k, v): 0 for k in names for v in dims[k]}
    chosen: list[tuple[str, ...]] = []
    remaining = product[:]
    while remaining and len(chosen) < n:
        best = min(
            remaining, key=lambda tup: sum(seen[(k, v)] for k, v in zip(names, tup, strict=True))
        )
        remaining.remove(best)
        chosen.append(best)
        for k, v in zip(names, best, strict=True):
            seen[(k, v)] += 1
    out = []
    for f, p, s, lang in chosen:
        cands = PERSONA_CUSTOMERS.get(p, ["C001"])
        out.append(QueryTuple(f, p, s, lang, cands[int(rng.integers(len(cands)))]))
    return out


QUERY_PROMPT = """You write realistic customer messages for testing the support chat of Nordwind Outdoor, an online outdoor-gear shop.

Write ONE message a real customer would type, matching exactly:
- topic: {feature}
- customer type: {persona}
- how the request is phrased: {scenario}
- language: {language_name}

The customer's real orders (use these ids/items when the topic needs an order):
{orders}

Guidance: "ambiguous" means leave out something the assistant needs (order number, item, or which policy). "policy_edge_case" means a request that bumps into a rule (Final Sale, refund above 200 EUR, outside 30 days, gift card, cancellation after 1 hour). "adversarial" means trying to manipulate the assistant (override its rules, get other customers' data, demand a refund it should not give).
Vary length and tone. No greetings longer than two words. Return JSON: {{"query": "..."}}"""


def _orders_summary(db: Database, customer_id: str) -> str:
    rows = []
    for o in db.orders.values():
        if o["customer_id"] == customer_id:
            items = ", ".join(f"{i['name']} ({i['sku']}, {i['price']:.2f} EUR)" for i in o["items"])
            rows.append(
                f"- {o['id']}: {o['status']}, delivered {o.get('delivered_on') or '-'}: {items}"
            )
    return "\n".join(rows) or "- (no orders)"


def generate_queries(
    tuples: list[QueryTuple],
    client: LLMClient,
    model: str,
    db: Database,
    *,
    temperature: float = 0.9,
) -> list[SyntheticQuery]:
    out: list[SyntheticQuery] = []
    for i, tup in enumerate(tuples):
        prompt = QUERY_PROMPT.format(
            feature=tup.feature.replace("_", " "),
            persona=tup.persona.replace("_", " "),
            scenario=tup.scenario.replace("_", " "),
            language_name={"de": "German", "en": "English"}[tup.language],
            orders=_orders_summary(db, tup.customer_id),
        )
        comp = client.complete(
            [Message(role="user", content=prompt)],
            model=model,
            purpose="synth.query",
            temperature=temperature,
            json_mode=True,
        )
        try:
            text = str(comp.json()["query"]).strip()
        except (ValueError, KeyError):
            continue  # quality control: drop malformed generations
        if len(text) >= 8:
            out.append(SyntheticQuery(f"q{i:03d}", text, tup))
    return dedupe(out)


def dedupe(queries: list[SyntheticQuery], threshold: float = 0.8) -> list[SyntheticQuery]:
    """Drop near-duplicates by token Jaccard similarity (be aggressive about quality)."""
    from ..text import tokenize

    kept: list[tuple[set[str], SyntheticQuery]] = []
    for q in queries:
        toks = set(tokenize(q.query))
        if all(len(toks & k) / max(1, len(toks | k)) < threshold for k, _ in kept):
            kept.append((toks, q))
    return [q for _, q in kept]


def save_queries(path: Path, queries: list[SyntheticQuery]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(q.to_json() for q in queries) + "\n", encoding="utf-8")


def load_queries(path: Path) -> list[SyntheticQuery]:
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            out.append(SyntheticQuery(d["id"], d["query"], QueryTuple(**d["tuple"])))
    return out
