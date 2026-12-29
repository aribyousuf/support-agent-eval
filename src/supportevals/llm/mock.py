"""Deterministic offline LLM.

Modules register a handler per ``purpose`` prefix. The handler is a small,
rule-based stand-in for the real model so the full pipeline (agent, judges,
synthesis, simulation) runs reproducibly in CI. Handlers receive a seeded RNG
derived from the request content, so the same request always yields the same
response, while different requests vary.

The mock is *not* meant to be a good model. Its job is to produce realistic
traces, including failures, so the evaluation machinery has something to find.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable
from typing import Any

import numpy as np

from .base import Completion, Message, Usage

Handler = Callable[[list[Message], "list[dict[str, Any]] | None", np.random.Generator], Completion]

_REGISTRY: dict[str, Handler] = {}


def register(purpose_prefix: str) -> Callable[[Handler], Handler]:
    def deco(fn: Handler) -> Handler:
        _REGISTRY[purpose_prefix] = fn
        return fn

    return deco


def _seed(purpose: str, messages: list[Message], salt: str = "") -> int:
    h = hashlib.sha256()
    h.update(purpose.encode())
    h.update(salt.encode())
    for m in messages:
        h.update(m.model_dump_json().encode())
    return int.from_bytes(h.digest()[:8], "big")


def text_reply(text: str, token_probs: dict[str, float] | None = None) -> Completion:
    return Completion(
        message=Message(role="assistant", content=text),
        model="mock",
        usage=Usage(prompt_tokens=0, completion_tokens=len(text.split())),
        token_probs=token_probs,
    )


def json_reply(obj: dict[str, Any], token_probs: dict[str, float] | None = None) -> Completion:
    return text_reply(json.dumps(obj, ensure_ascii=False), token_probs)


_WORD = re.compile(r"\w+", re.UNICODE)


class MockLLM:
    """Offline client. ``salt`` lets you simulate repeated sampling at temperature > 0."""

    def __init__(self, salt: str = ""):
        self.salt = salt
        _ensure_handlers_loaded()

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
        handler = None
        for prefix in sorted(_REGISTRY, key=len, reverse=True):
            if purpose.startswith(prefix):
                handler = _REGISTRY[prefix]
                break
        if handler is None:
            raise KeyError(f"no mock handler registered for purpose {purpose!r}")
        salt = self.salt if temperature > 0 else ""
        rng = np.random.default_rng(_seed(purpose, messages, salt))
        out = handler(messages, tools, rng)
        out.model = f"mock:{model}"
        return out

    def embed(self, texts: list[str], *, model: str) -> list[list[float]]:
        """Feature-hashed bag of words (dim 256), L2-normalised."""
        dim = 256
        vecs = []
        for t in texts:
            v = np.zeros(dim)
            for w in _WORD.findall(t.lower()):
                idx = int(hashlib.md5(w.encode()).hexdigest()[:8], 16) % dim
                v[idx] += 1.0
            n = np.linalg.norm(v)
            vecs.append((v / n if n else v).tolist())
        return vecs


_loaded = False


def _ensure_handlers_loaded() -> None:
    """Import modules that register handlers (late import avoids cycles)."""
    global _loaded
    if _loaded:
        return
    from ..app import mock_agent  # noqa: F401
    from ..judges import mock_judges  # noqa: F401
    from ..synth import mock_synth  # noqa: F401

    _loaded = True
