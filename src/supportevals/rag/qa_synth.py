"""Synthetic retrieval eval set: (question, answer fact, source chunk) triples.

Gold relevance is defined by the *answer fact*, not by a chunk id: a retrieved
chunk is relevant if it contains the fact. That makes the same dataset usable
across chunking strategies in the grid search (chunk ids change, facts don't).

Easy questions copy the chunk's wording; ``hard`` questions reuse vocabulary
from similar distractor chunks so keyword overlap alone cannot find the answer.
A realism filter drops odd questions. Validate on real queries too: synthetic
recall that looks great can hide real-world failures.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from ..app.corpus import Chunk
from ..app.retriever import BM25Retriever
from ..llm import LLMClient, Message
from ..text import tokenize

QA_PROMPT = """You are building a test set for the search engine behind a shop's support assistant.
From the policy text below, pick one specific, self-contained fact and write the question a customer would ask whose answer is exactly that fact. Write the question in the same language as the text.
Return JSON: {{"fact": "<sentence copied from the text>", "question": "..."}}

CHUNK: "{chunk}\""""

HARD_PROMPT = """Write a customer question that is answered ONLY by the TARGET passage, but that reuses words and themes from the DISTRACTORS, so a keyword search could be fooled. Same language as the target.
Return JSON: {{"question": "...", "fact": "<sentence from TARGET that answers it>"}}

TARGET: {target}
DISTRACTORS: {distractors}"""

FILTER_PROMPT = """Rate how realistic this question is for a customer of an online outdoor-gear shop asking the support chat, from 1 (nobody would ask this) to 5 (typical, natural question).
Realistic: "How long do I have to return a jacket?" (5), "Do you ship kayaks to Packstations?" (5).
Unrealistic: "What is the third word of the warranty policy?" (1), "If I add all fees for all countries, what is the sum?" (2).
Return JSON: {{"explanation": "...", "rating": <1-5>}}

QUESTION: {question}"""


@dataclass
class QAPair:
    id: str
    question: str
    fact: str
    source_chunk: str
    lang: str
    hard: bool = False
    realism: int | None = None


def fact_in(chunk_text: str, fact: str, min_overlap: float = 0.8) -> bool:
    """A chunk is relevant if it contains (almost) all content words of the fact."""
    f = set(tokenize(fact))
    if not f:
        return False
    return len(f & set(tokenize(chunk_text))) / len(f) >= min_overlap


def generate_qa(
    chunks: list[Chunk], client: LLMClient, model: str, *, hard_every: int = 3
) -> list[QAPair]:
    bm25 = BM25Retriever(chunks)
    pairs: list[QAPair] = []
    for i, ch in enumerate(chunks):
        comp = client.complete(
            [Message(role="user", content=QA_PROMPT.format(chunk=ch.text))],
            model=model,
            purpose="synth.rag_qa",
            temperature=0.0,
            json_mode=True,
        )
        try:
            d = comp.json()
        except ValueError:
            continue
        if d.get("question") and d.get("fact") and fact_in(ch.text, d["fact"]):
            pairs.append(QAPair(f"rag{i:03d}", d["question"], d["fact"], ch.id, ch.lang))
        if hard_every and i % hard_every == 0:
            similar = [h for h in bm25.search(ch.text, k=4, lang=ch.lang) if h.chunk_id != ch.id][
                :2
            ]
            if not similar:
                continue
            comp = client.complete(
                [
                    Message(
                        role="user",
                        content=HARD_PROMPT.format(
                            target=ch.text, distractors=" || ".join(h.text for h in similar)
                        ),
                    )
                ],
                model=model,
                purpose="synth.rag_hard",
                temperature=0.0,
                json_mode=True,
            )
            try:
                d = comp.json()
            except ValueError:
                continue
            fact = d.get("fact", "")
            if (
                d.get("question")
                and fact_in(ch.text, fact)
                and not any(fact_in(h.text, fact) for h in similar)
            ):
                pairs.append(QAPair(f"rag{i:03d}h", d["question"], fact, ch.id, ch.lang, hard=True))
    return pairs


def filter_realistic(
    pairs: list[QAPair], client: LLMClient, model: str, min_rating: int = 3
) -> list[QAPair]:
    kept = []
    for p in pairs:
        comp = client.complete(
            [Message(role="user", content=FILTER_PROMPT.format(question=p.question))],
            model=model,
            purpose="synth.rag_filter",
            temperature=0.0,
            json_mode=True,
        )
        try:
            p.realism = int(comp.json().get("rating", 0))
        except (ValueError, TypeError):
            p.realism = 0
        if p.realism >= min_rating:
            kept.append(p)
    return kept


def save_pairs(path: Path, pairs: list[QAPair]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(json.dumps(asdict(p), ensure_ascii=False) for p in pairs) + "\n", encoding="utf-8"
    )


def load_pairs(path: Path) -> list[QAPair]:
    return [
        QAPair(**json.loads(line))
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
