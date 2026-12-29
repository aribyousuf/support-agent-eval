"""Provider-agnostic LLM interface.

Every call carries a ``purpose`` tag (e.g. ``"agent"``, ``"judge.faithfulness"``).
Real providers ignore it except for logging; the offline mock uses it to route
the request to a deterministic handler, which is what lets the full evaluation
lifecycle run in CI without an API key.
"""

from __future__ import annotations

import json
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, Field

Role = Literal["system", "user", "assistant", "tool"]


class ToolCall(BaseModel):
    id: str
    name: str
    arguments: str = "{}"  # raw JSON string exactly as the model produced it

    def parsed_arguments(self) -> dict[str, Any]:
        """Parse arguments; raises ``ValueError`` on malformed JSON."""
        try:
            value = json.loads(self.arguments or "{}")
        except json.JSONDecodeError as exc:
            raise ValueError(f"malformed tool arguments: {exc}") from exc
        if not isinstance(value, dict):
            raise ValueError("tool arguments must be a JSON object")
        return value


class Message(BaseModel):
    role: Role
    content: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_call_id: str | None = None
    name: str | None = None

    def to_openai(self) -> dict[str, Any]:
        out: dict[str, Any] = {"role": self.role, "content": self.content}
        if self.tool_calls:
            out["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.name, "arguments": tc.arguments},
                }
                for tc in self.tool_calls
            ]
        if self.tool_call_id:
            out["tool_call_id"] = self.tool_call_id
        if self.name and self.role == "tool":
            out["name"] = self.name
        return out


class Usage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0


class Completion(BaseModel):
    message: Message
    model: str
    usage: Usage = Usage()
    # Probability of each candidate first token (normalised), when requested.
    # Used for judge confidence in model cascades (Chapter 12).
    token_probs: dict[str, float] | None = None
    cached: bool = False
    # Offline mock only: which faults it deliberately injected (ground truth for demos).
    debug_faults: list[str] = Field(default_factory=list)

    @property
    def text(self) -> str:
        return self.message.content or ""

    def json(self) -> dict[str, Any]:  # type: ignore[override]
        return parse_json_object(self.text)


def parse_json_object(text: str) -> dict[str, Any]:
    """Extract the first JSON object from model text (tolerates code fences)."""
    s = text.strip()
    if s.startswith("```"):
        s = s.strip("`")
        s = s[s.find("{") :] if "{" in s else s
    start, end = s.find("{"), s.rfind("}")
    if start == -1 or end == -1:
        raise ValueError(f"no JSON object in model output: {text[:200]!r}")
    value = json.loads(s[start : end + 1])
    if not isinstance(value, dict):
        raise ValueError("expected a JSON object")
    return value


@runtime_checkable
class LLMClient(Protocol):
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
    ) -> Completion: ...

    def embed(self, texts: list[str], *, model: str) -> list[list[float]]: ...
