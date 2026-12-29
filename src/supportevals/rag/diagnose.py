"""Attribute RAG failures to retrieval vs generation, and test grounding by context swapping."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from ..app.agent import SupportAgent
from ..app.retriever import Hit, Retriever
from ..text import numbers_in, tokenize
from ..tracing import Trace


def retrieval_generation_matrix(rows: list[tuple[bool | None, bool]]) -> dict[str, int]:
    """rows = (retrieval_hit or None if the agent never searched, answer_correct).
    The off-diagonal cells tell you where to invest."""
    c = Counter(rows)
    return {
        "no search attempted (tool selection problem)": c[(None, True)] + c[(None, False)],
        "retrieved & correct": c[(True, True)],
        "retrieved & WRONG (generation problem)": c[(True, False)],
        "missed & correct (lucky / parametric)": c[(False, True)],
        "missed & wrong (retrieval problem)": c[(False, False)],
    }


class SwappedRetriever:
    """Returns chunks from an unrelated document instead of the real results."""

    def __init__(self, inner: Retriever, decoy_prefix: str):
        self.inner, self.decoy_prefix = inner, decoy_prefix

    def search(self, query: str, k: int = 4, lang: str | None = None) -> list[Hit]:
        decoys = [
            h
            for h in self.inner.search("Nordwind", k=200, lang=lang)
            if h.chunk_id.split("#")[0].endswith(self.decoy_prefix)
        ]
        return [Hit(h.chunk_id, h.score, h.text, i + 1) for i, h in enumerate(decoys[:k])]


@dataclass
class SwapResult:
    query: str
    original: str
    swapped: str
    similarity: float

    @property
    def ignores_context(self) -> bool:
        return self.similarity > 0.6


def _similarity(a: str, b: str) -> float:
    ta, tb = set(tokenize(a)) | numbers_in(a), set(tokenize(b)) | numbers_in(b)
    return len(ta & tb) / max(1, len(ta | tb))


def context_swap_test(
    agent: SupportAgent, queries: list[tuple[str, str]], decoy_doc: str = "account"
) -> list[SwapResult]:
    """If answers barely change when the evidence is swapped, the model ignores retrieval."""
    out = []
    original_retriever = agent.retriever
    try:
        for q, cid in queries:
            agent.retriever = original_retriever
            a: Trace = agent.run(q, cid)
            agent.retriever = SwappedRetriever(original_retriever, decoy_doc)
            b: Trace = agent.run(q, cid)
            out.append(
                SwapResult(
                    q, a.final_output, b.final_output, _similarity(a.final_output, b.final_output)
                )
            )
    finally:
        agent.retriever = original_retriever
    return out
