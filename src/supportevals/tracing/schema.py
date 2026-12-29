"""Trace data model: trace = full record of one request; span = one step; session = many traces.

Log everything from day one (inputs, tool args, tool results, errors, retrieved
chunks, guardrail trips). Evaluators and error analysis are only as good as
the traces they read.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from ..llm.base import Message

SpanKind = Literal["llm", "tool", "retrieval", "guardrail"]

# Discrete agent states used by the transition-failure heatmap (Chapter 8).
AgentState = Literal[
    "ParseReq", "Retrieve", "SelectTool", "GenArgs", "ExecTool", "HandleOut", "Respond"
]


def _now() -> str:
    return datetime.now(UTC).isoformat()


def new_id(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:10]}"


class Span(BaseModel):
    id: str = Field(default_factory=lambda: new_id("sp"))
    kind: SpanKind
    name: str
    state: AgentState | None = None
    input: dict[str, Any] = Field(default_factory=dict)
    output: Any = None
    error: str | None = None
    latency_ms: float = 0.0
    started_at: str = Field(default_factory=_now)


class Trace(BaseModel):
    id: str = Field(default_factory=lambda: new_id("tr"))
    session_id: str | None = None
    query: str
    customer_id: str | None = None
    messages: list[Message] = Field(default_factory=list)
    spans: list[Span] = Field(default_factory=list)
    final_output: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)  # dimensions tuple, language, version...
    feedback: Literal["up", "down"] | None = None
    created_at: str = Field(default_factory=_now)
    # Ground truth that the offline mock injected. Never shown to evaluators;
    # used only to simulate an expert labeller in the offline demo.
    debug_injected_faults: list[str] = Field(default_factory=list)

    # --- convenience accessors -------------------------------------------------
    def tool_spans(self) -> list[Span]:
        return [s for s in self.spans if s.kind == "tool"]

    def tool_names(self) -> list[str]:
        return [s.name for s in self.tool_spans()]

    def retrieved_chunk_ids(self) -> list[str]:
        ids: list[str] = []
        for s in self.spans:
            if s.kind == "retrieval" and isinstance(s.output, list):
                ids.extend(str(h["chunk_id"]) for h in s.output if isinstance(h, dict))
        return ids

    def retrieved_text(self) -> str:
        parts: list[str] = []
        for s in self.spans:
            if s.kind == "retrieval" and isinstance(s.output, list):
                parts.extend(str(h.get("text", "")) for h in s.output if isinstance(h, dict))
            if s.kind == "tool" and s.output is not None and s.error is None:
                parts.append(str(s.output))
        return "\n".join(parts)

    def render(self, include_system: bool = False) -> str:
        """Human/judge-readable transcript of the trace."""
        lines: list[str] = []
        for m in self.messages:
            if m.role == "system" and not include_system:
                continue
            if m.role == "tool":
                lines.append(f"[tool:{m.name}] {m.content}")
            elif m.tool_calls:
                calls = ", ".join(f"{tc.name}({tc.arguments})" for tc in m.tool_calls)
                lines.append(f"assistant -> {calls}")
                if m.content:
                    lines.append(f"assistant: {m.content}")
            else:
                lines.append(f"{m.role}: {m.content}")
        return "\n".join(lines)


class Session(BaseModel):
    id: str = Field(default_factory=lambda: new_id("se"))
    goal: str = ""
    persona: str = ""
    traces: list[Trace] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def n_turns(self) -> int:
        return len(self.traces)

    def transcript(self) -> str:
        out = []
        for i, t in enumerate(self.traces, 1):
            out.append(f"--- turn {i} ---")
            out.append(f"user: {t.query}")
            out.append(f"assistant: {t.final_output}")
        return "\n".join(out)
