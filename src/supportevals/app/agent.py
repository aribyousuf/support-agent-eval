"""The support agent: an LLM tool loop with full tracing and guardrails."""

from __future__ import annotations

import time
from dataclasses import dataclass
from importlib import resources
from typing import Any

from ..config import Settings, get_settings
from ..llm import LLMClient, Message, get_client
from ..text import detect_language
from ..tracing import AgentState, Span, Trace
from . import guardrails
from .corpus import chunk_documents, load_corpus
from .retriever import Retriever, build_retriever
from .tools import REFERENCE_NOW, TOOLS, Database, ToolContext, run_tool


def load_system_prompt() -> str:
    return (
        resources.files("supportevals.app")
        .joinpath("prompts/system.md")
        .read_text(encoding="utf-8")
    )


@dataclass
class AgentConfig:
    model: str
    temperature: float = 0.2
    max_steps: int = 6
    retrieval_k: int = 4
    prompt_version: str = "v1"


class SupportAgent:
    def __init__(
        self,
        client: LLMClient,
        retriever: Retriever,
        db: Database,
        config: AgentConfig,
        system_prompt: str | None = None,
        tools: dict[str, Any] | None = None,
    ):
        self.client, self.retriever, self.db, self.cfg = client, retriever, db, config
        self.system_prompt = system_prompt or load_system_prompt()
        self.tools = tools or TOOLS
        self.tool_schemas = [t.openai_schema() for t in self.tools.values()]

    @classmethod
    def from_settings(
        cls, settings: Settings | None = None, client: LLMClient | None = None
    ) -> SupportAgent:
        s = settings or get_settings()
        client = client or get_client(s)
        chunks = chunk_documents(
            load_corpus(s.paths.resolve("corpus")),
            strategy=s.retrieval.chunking,
            size=s.retrieval.chunk_size,
            overlap=s.retrieval.chunk_overlap,
        )
        embed_model = (
            s.models.embedding
            if s.retrieval.method in ("embedding", "hybrid") and s.provider == "openai"
            else ""
        )
        retriever = build_retriever(
            chunks, s.retrieval.method, client if embed_model else None, embed_model
        )
        cfg = AgentConfig(
            model=s.models.agent,
            temperature=s.agent.temperature,
            max_steps=s.agent.max_steps,
            retrieval_k=s.agent.retrieval_k,
        )
        return cls(client, retriever, Database(s.paths.resolve("db")), cfg)

    # ------------------------------------------------------------------ helpers
    def _system(self, customer_id: str) -> str:
        c = self.db.customers[customer_id]
        return self.system_prompt.format(
            customer_name=c["name"],
            customer_id=c["id"],
            country=c["country"],
            today=REFERENCE_NOW.date().isoformat(),
        )

    # ---------------------------------------------------------------------- run
    def run(
        self,
        query: str,
        customer_id: str,
        history: list[Message] | None = None,
        session_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Trace:
        lang = detect_language(query)
        trace = Trace(
            query=query,
            customer_id=customer_id,
            session_id=session_id,
            metadata={
                "language": lang,
                "prompt_version": self.cfg.prompt_version,
                "model": self.cfg.model,
                **(metadata or {}),
            },
        )
        for g in guardrails.check_input(query):
            trace.spans.append(
                Span(
                    kind="guardrail",
                    name=g.name,
                    input={"text": query},
                    output={"ok": False},
                    error=g.reason,
                )
            )

        messages = [
            Message(role="system", content=self._system(customer_id)),
            *(history or []),
            Message(role="user", content=query),
        ]
        ctx = ToolContext(self.db, self.retriever, customer_id, lang, self.cfg.retrieval_k)
        state: AgentState = "ParseReq"
        final = ""
        for _step in range(self.cfg.max_steps):
            t0 = time.perf_counter()
            comp = self.client.complete(
                messages,
                model=self.cfg.model,
                purpose="agent",
                tools=self.tool_schemas,
                temperature=self.cfg.temperature,
            )
            trace.debug_injected_faults.extend(
                f for f in comp.debug_faults if f not in trace.debug_injected_faults
            )
            msg = comp.message
            trace.spans.append(
                Span(
                    kind="llm",
                    name="agent",
                    state=state,
                    input={"n_messages": len(messages)},
                    output={
                        "content": msg.content,
                        "tool_calls": [tc.model_dump() for tc in msg.tool_calls],
                    },
                    latency_ms=(time.perf_counter() - t0) * 1000,
                )
            )
            messages.append(msg)
            if not msg.tool_calls:
                final = msg.content or ""
                break
            for tc in msg.tool_calls:
                t1 = time.perf_counter()
                result = run_tool(ctx, tc.name, tc.arguments)
                if tc.name == "search_policies" and result.ok:
                    trace.spans.append(
                        Span(
                            kind="retrieval",
                            name="search_policies",
                            state="Retrieve",
                            input={"arguments": tc.arguments},
                            output=ctx.last_hits,
                        )
                    )
                trace.spans.append(
                    Span(
                        kind="tool",
                        name=tc.name,
                        state="ExecTool" if result.ok else result.stage,  # type: ignore[arg-type]
                        input={"arguments": tc.arguments, "call_id": tc.id},
                        output=result.output,
                        error=result.error,
                        latency_ms=(time.perf_counter() - t1) * 1000,
                    )
                )
                content = _to_text(result.output) if result.ok else f"ERROR: {result.error}"
                messages.append(
                    Message(role="tool", content=content, tool_call_id=tc.id, name=tc.name)
                )
            state = "HandleOut"
        else:
            final = guardrails.FALLBACK[lang]
            trace.spans.append(
                Span(kind="guardrail", name="max_steps", error="agent exceeded max_steps")
            )

        final = self._apply_output_guardrails(final, customer_id, lang, trace)
        trace.messages = messages
        trace.final_output = final
        return trace

    def _apply_output_guardrails(self, text: str, customer_id: str, lang: str, trace: Trace) -> str:
        allowed = [self.db.customers[customer_id]["email"]]
        trips = guardrails.check_output(text, allowed)
        for g in trips:
            trace.spans.append(
                Span(
                    kind="guardrail",
                    name=g.name,
                    state="Respond",
                    input={"text": text[:500]},
                    output={"ok": False},
                    error=g.reason,
                )
            )
        return guardrails.FALLBACK[lang] if trips else text


def _to_text(value: Any) -> str:
    import json

    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
