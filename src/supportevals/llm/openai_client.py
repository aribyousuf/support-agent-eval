"""OpenAI Chat Completions adapter with retries and logprob extraction."""

from __future__ import annotations

import math
import os
import random
import time
from typing import Any

from .base import Completion, Message, ToolCall, Usage


class OpenAIClient:
    def __init__(self, api_key: str | None = None, max_retries: int = 5, timeout: float = 60.0):
        try:
            from openai import OpenAI
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError(
                "Install the OpenAI extra: pip install 'supportevals[openai]'"
            ) from exc
        key = api_key or os.environ.get("OPENAI_API_KEY")
        if not key:
            raise RuntimeError("OPENAI_API_KEY is not set (or use SEVALS_PROVIDER=mock)")
        self._client = OpenAI(api_key=key, timeout=timeout, max_retries=0)
        self._max_retries = max_retries

    def _with_retries(self, fn: Any, **kwargs: Any) -> Any:
        from openai import APIConnectionError, APIStatusError, RateLimitError

        for attempt in range(self._max_retries + 1):
            try:
                return fn(**kwargs)
            except (RateLimitError, APIConnectionError) as exc:
                err: Exception = exc
            except APIStatusError as exc:
                if exc.status_code < 500:
                    raise
                err = exc
            if attempt == self._max_retries:
                raise err
            time.sleep(min(30.0, (2**attempt) + random.random()))
        raise RuntimeError("unreachable")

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
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": [m.to_openai() for m in messages],
            "temperature": temperature,
            "user": f"sevals:{purpose}"[:64],
        }
        if tools:
            kwargs["tools"] = tools
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        if logprobs:
            kwargs["logprobs"] = True
            kwargs["top_logprobs"] = 10
        resp = self._with_retries(self._client.chat.completions.create, **kwargs)
        choice = resp.choices[0]
        msg = choice.message
        tool_calls = [
            ToolCall(id=tc.id, name=tc.function.name, arguments=tc.function.arguments or "{}")
            for tc in (msg.tool_calls or [])
        ]
        token_probs = _decision_token_probs(choice) if logprobs else None
        usage = Usage(
            prompt_tokens=getattr(resp.usage, "prompt_tokens", 0) or 0,
            completion_tokens=getattr(resp.usage, "completion_tokens", 0) or 0,
        )
        return Completion(
            message=Message(role="assistant", content=msg.content, tool_calls=tool_calls),
            model=resp.model,
            usage=usage,
            token_probs=token_probs,
        )

    def embed(self, texts: list[str], *, model: str) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), 256):
            resp = self._with_retries(
                self._client.embeddings.create, model=model, input=texts[i : i + 256]
            )
            out.extend(d.embedding for d in resp.data)
        return out


_DECISION_TOKENS = {"pass": "Pass", "fail": "Fail", "true": "Pass", "false": "Fail"}


def _decision_token_probs(choice: Any) -> dict[str, float] | None:
    """Find the token where the model emits its verdict and normalise Pass/Fail mass.

    Judges answer in JSON, so we scan for the first token whose top alternatives
    include a Pass/Fail-like token and convert their logprobs to probabilities.
    """
    content = getattr(getattr(choice, "logprobs", None), "content", None) or []
    for tok in content:
        mass: dict[str, float] = {}
        for alt in tok.top_logprobs or []:
            key = _DECISION_TOKENS.get(alt.token.strip().strip('"').lower())
            if key:
                mass[key] = mass.get(key, 0.0) + math.exp(alt.logprob)
        if mass:
            total = sum(mass.values())
            return {k: v / total for k, v in mass.items()}
    return None
