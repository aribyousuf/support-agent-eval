"""Retrievers: BM25 (sparse), TF-IDF cosine, embeddings (dense) and hybrid RRF fusion."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from ..llm.base import LLMClient
from ..text import tokenize
from .corpus import Chunk


@dataclass(frozen=True)
class Hit:
    chunk_id: str
    score: float
    text: str
    rank: int

    def as_dict(self) -> dict[str, object]:
        return {
            "chunk_id": self.chunk_id,
            "score": round(self.score, 4),
            "text": self.text,
            "rank": self.rank,
        }


class Retriever(Protocol):
    def search(self, query: str, k: int = 4, lang: str | None = None) -> list[Hit]: ...


class _Base:
    def __init__(self, chunks: list[Chunk]):
        if not chunks:
            raise ValueError("cannot index an empty corpus")
        self.chunks = chunks

    def _mask(self, lang: str | None) -> np.ndarray:
        return np.array([lang is None or c.lang == lang for c in self.chunks])

    min_score: float = 0.0  # lexical scores of 0 mean "no overlap": never return those

    def _top(self, scores: np.ndarray, k: int, lang: str | None) -> list[Hit]:
        scores = np.where(self._mask(lang), scores, -np.inf)
        order = [
            i
            for i in np.argsort(-scores, kind="stable")
            if np.isfinite(scores[i]) and scores[i] > self.min_score
        ][:k]
        return [
            Hit(self.chunks[i].id, float(scores[i]), self.chunks[i].text, r + 1)
            for r, i in enumerate(order)
        ]


class BM25Retriever(_Base):
    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        super().__init__(chunks)
        self.k1, self.b = k1, b
        self.docs = [Counter(tokenize(c.text)) for c in chunks]
        self.lens = np.array([sum(d.values()) for d in self.docs], dtype=float)
        self.avgdl = float(self.lens.mean()) or 1.0
        df: Counter[str] = Counter()
        for d in self.docs:
            df.update(d.keys())
        n = len(chunks)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: str) -> np.ndarray:
        q = tokenize(query)
        out = np.zeros(len(self.docs))
        for i, d in enumerate(self.docs):
            s = 0.0
            for t in q:
                f = d.get(t, 0)
                if f:
                    denom = f + self.k1 * (1 - self.b + self.b * self.lens[i] / self.avgdl)
                    s += self.idf.get(t, 0.0) * f * (self.k1 + 1) / denom
            out[i] = s
        return out

    def search(self, query: str, k: int = 4, lang: str | None = None) -> list[Hit]:
        return self._top(self.scores(query), k, lang)


class TfidfRetriever(_Base):
    def __init__(self, chunks: list[Chunk]):
        super().__init__(chunks)
        toks = [tokenize(c.text) for c in chunks]
        vocab = sorted({t for ts in toks for t in ts})
        self.index = {t: i for i, t in enumerate(vocab)}
        df = np.zeros(len(vocab))
        for ts in toks:
            for t in set(ts):
                df[self.index[t]] += 1
        self.idf = np.log((1 + len(chunks)) / (1 + df)) + 1
        self.matrix = np.vstack([self._vec(ts) for ts in toks])

    def _vec(self, toks: list[str]) -> np.ndarray:
        v = np.zeros(len(self.index))
        for t, c in Counter(toks).items():
            if t in self.index:
                v[self.index[t]] = c
        v *= self.idf
        n = np.linalg.norm(v)
        return v / n if n else v

    def search(self, query: str, k: int = 4, lang: str | None = None) -> list[Hit]:
        return self._top(self.matrix @ self._vec(tokenize(query)), k, lang)


class EmbeddingRetriever(_Base):
    min_score = -1.0

    def __init__(self, chunks: list[Chunk], client: LLMClient, model: str):
        super().__init__(chunks)
        self.client, self.model = client, model
        m = np.array(client.embed([c.text for c in chunks], model=model))
        self.matrix = m / np.clip(np.linalg.norm(m, axis=1, keepdims=True), 1e-12, None)

    def search(self, query: str, k: int = 4, lang: str | None = None) -> list[Hit]:
        q = np.array(self.client.embed([query], model=self.model)[0])
        q = q / max(np.linalg.norm(q), 1e-12)
        return self._top(self.matrix @ q, k, lang)


class HybridRetriever:
    """Reciprocal rank fusion (Cormack et al. 2009) of several retrievers."""

    def __init__(self, retrievers: list[Retriever], rrf_k: int = 60, depth: int = 20):
        self.retrievers, self.rrf_k, self.depth = retrievers, rrf_k, depth

    def search(self, query: str, k: int = 4, lang: str | None = None) -> list[Hit]:
        fused: dict[str, float] = {}
        texts: dict[str, str] = {}
        for r in self.retrievers:
            for h in r.search(query, k=self.depth, lang=lang):
                fused[h.chunk_id] = fused.get(h.chunk_id, 0.0) + 1.0 / (self.rrf_k + h.rank)
                texts[h.chunk_id] = h.text
        ranked = sorted(fused.items(), key=lambda kv: -kv[1])[:k]
        return [Hit(cid, s, texts[cid], i + 1) for i, (cid, s) in enumerate(ranked)]


def build_retriever(
    chunks: list[Chunk], method: str, client: LLMClient | None = None, embed_model: str = ""
) -> Retriever:
    if method == "bm25":
        return BM25Retriever(chunks)
    if method == "tfidf":
        return TfidfRetriever(chunks)
    if method == "embedding":
        if client is None:
            raise ValueError("embedding retrieval needs an LLM client")
        return EmbeddingRetriever(chunks, client, embed_model)
    if method == "hybrid":
        dense: Retriever = (
            EmbeddingRetriever(chunks, client, embed_model)
            if client is not None and embed_model
            else TfidfRetriever(chunks)
        )
        return HybridRetriever([BM25Retriever(chunks), dense])
    raise ValueError(f"unknown retrieval method {method!r}")
