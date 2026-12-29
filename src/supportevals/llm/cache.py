"""Content-addressed disk cache for deterministic (temperature 0) calls.

Caching judge and synthesis calls makes reruns of an eval suite cheap and makes
CI results reproducible for a pinned model version.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from .base import Completion, LLMClient, Message


class CachedClient:
    def __init__(self, inner: LLMClient, cache_dir: Path):
        self.inner = inner
        self.dir = cache_dir
        self.dir.mkdir(parents=True, exist_ok=True)
        self.hits = 0
        self.misses = 0

    def _key(self, payload: dict[str, Any]) -> Path:
        digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
        return self.dir / digest[:2] / f"{digest}.json"

    def complete(
        self,
        messages: list[Message],
        *,
        model: str,
        purpose: str,
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.0,
        json_mode: bool = False,
        logprobs: bool = False,
    ) -> Completion:
        cacheable = temperature == 0.0
        payload = {
            "model": model,
            "purpose": purpose,
            "messages": [m.model_dump() for m in messages],
            "tools": tools,
            "json": json_mode,
            "logprobs": logprobs,
        }
        path = self._key(payload)
        if cacheable and path.exists():
            self.hits += 1
            comp = Completion.model_validate_json(path.read_text(encoding="utf-8"))
            comp.cached = True
            return comp
        self.misses += 1
        comp = self.inner.complete(
            messages,
            model=model,
            purpose=purpose,
            tools=tools,
            temperature=temperature,
            json_mode=json_mode,
            logprobs=logprobs,
        )
        if cacheable:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(comp.model_dump_json(), encoding="utf-8")
        return comp

    def embed(self, texts: list[str], *, model: str) -> list[list[float]]:
        payload = {"embed": model, "texts": texts}
        path = self._key(payload)
        if path.exists():
            self.hits += 1
            return json.loads(path.read_text(encoding="utf-8"))
        self.misses += 1
        vecs = self.inner.embed(texts, model=model)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(vecs), encoding="utf-8")
        return vecs
