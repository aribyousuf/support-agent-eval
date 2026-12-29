"""Evaluate a retriever on a QA set, and grid-search chunking x retrieval method."""

from __future__ import annotations

import itertools
from dataclasses import dataclass

from ..app.corpus import Document, chunk_documents
from ..app.retriever import Retriever, build_retriever
from ..llm import LLMClient
from . import metrics
from .qa_synth import QAPair, fact_in


@dataclass
class RetrievalReport:
    config: dict[str, object]
    metrics: dict[str, float]
    n: int
    misses: list[str]  # question ids with no relevant chunk in top-k


def evaluate_retriever(
    retriever: Retriever,
    chunks_by_id: dict[str, str],
    pairs: list[QAPair],
    k: int = 4,
    config: dict[str, object] | None = None,
) -> RetrievalReport:
    results: list[tuple[list[str], set[str]]] = []
    misses = []
    ctx_tokens: list[int] = []
    for p in pairs:
        relevant = {
            cid
            for cid, text in chunks_by_id.items()
            if cid.startswith(p.lang + "/") and fact_in(text, p.fact)
        }
        if not relevant:
            continue  # fact split across chunks under this chunking: counted via misses below
        hits = [h.chunk_id for h in retriever.search(p.question, k=max(k, 10), lang=p.lang)]
        results.append((hits, relevant))
        ctx_tokens.append(sum(len(chunks_by_id[h].split()) for h in hits[:k]))
        if not set(hits[:k]) & relevant:
            misses.append(p.id)
    unanswerable = len(pairs) - len(results)
    m = metrics.aggregate(results, k)
    if pairs:
        # A fact split across chunk boundaries is a retrieval failure caused by chunking.
        m[f"recall@{k}"] = m.get(f"recall@{k}", 0.0) * len(results) / len(pairs)
        m["facts_split_by_chunking"] = unanswerable / len(pairs)
        # what the generator has to read: big chunks buy recall with tokens (cost, "lost in the middle")
        m[f"context_tokens@{k}"] = sum(ctx_tokens) / max(1, len(ctx_tokens))
    return RetrievalReport(config or {}, m, len(pairs), misses)


def chunking_grid(
    docs: list[Document],
    pairs: list[QAPair],
    *,
    sizes: tuple[int, ...] = (40, 80, 160),
    overlaps: tuple[float, ...] = (0.0, 0.25, 0.5),
    strategies: tuple[str, ...] = ("fixed", "structural"),
    methods: tuple[str, ...] = ("bm25", "tfidf", "hybrid"),
    k: int = 4,
    client: LLMClient | None = None,
    embed_model: str = "",
) -> list[RetrievalReport]:
    reports = []
    for strategy, size, ov, method in itertools.product(strategies, sizes, overlaps, methods):
        overlap = int(size * ov)
        chunks = chunk_documents(docs, strategy=strategy, size=size, overlap=overlap)
        retriever = build_retriever(
            chunks, method, client if method in ("embedding",) else None, embed_model
        )
        rep = evaluate_retriever(
            retriever,
            {c.id: c.text for c in chunks},
            pairs,
            k,
            {
                "strategy": strategy,
                "size": size,
                "overlap": overlap,
                "method": method,
                "n_chunks": len(chunks),
            },
        )
        reports.append(rep)
    return sorted(
        reports, key=lambda r: (-r.metrics.get(f"recall@{k}", 0), -r.metrics.get(f"ndcg@{k}", 0))
    )
