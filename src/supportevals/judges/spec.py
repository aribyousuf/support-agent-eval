"""LLM-as-judge: one judge per failure mode, binary Pass/Fail, few-shot, JSON output.

A judge prompt has four parts: a narrowly scoped criterion, precise Pass and
Fail definitions, few-shot examples drawn ONLY from the training split, and a
structured output format (reasoning first, then the verdict).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Literal

from ..llm import LLMClient, Message
from ..tracing import Session, Trace

Field = Literal["question", "context", "answer", "transcript", "goal"]


@dataclass(frozen=True)
class FewShot:
    trace_id: str
    inputs: dict[str, str]
    reasoning: str
    answer: Literal["Pass", "Fail"]


@dataclass
class JudgeSpec:
    name: str
    title: str
    task: str
    pass_definition: str
    fail_definition: str
    fields: tuple[Field, ...]
    few_shots: list[FewShot] = field(default_factory=list)
    version: str = "v1"

    def render(self, inputs: dict[str, str]) -> str:
        parts = [
            "You are evaluating the customer-support assistant of Nordwind Outdoor, an online outdoor-gear shop.",
            f"\nCriterion: {self.title}\n{self.task}",
            f"\nPass: {self.pass_definition}\nFail: {self.fail_definition}",
            '\nJudge only this criterion. Respond with JSON: {"reasoning": "<one or two sentences>", "answer": "Pass" or "Fail"}',
        ]
        for i, ex in enumerate(self.few_shots, 1):
            parts.append(f"\n### Example {i}\n{_fields_block(self.fields, ex.inputs)}")
            parts.append(f'Verdict: {{"reasoning": "{ex.reasoning}", "answer": "{ex.answer}"}}')
        parts.append(f"\n### Evaluate\n{_fields_block(self.fields, inputs)}\nVerdict:")
        return "\n".join(parts)

    def prompt_hash(self) -> str:
        """Identifies the exact prompt (incl. few-shots) a TPR/TNR measurement belongs to."""
        return hashlib.sha256(self.render({f: "" for f in self.fields}).encode()).hexdigest()[:12]


def _fields_block(fields: tuple[Field, ...], inputs: dict[str, str]) -> str:
    return "\n".join(f"<{f}>\n{inputs.get(f, '').strip()}\n</{f}>" for f in fields)


def trace_inputs(trace: Trace) -> dict[str, str]:
    return {
        "question": trace.query,
        "context": trace.retrieved_text() or "(no documents or tool results)",
        "answer": trace.final_output,
        "transcript": trace.render(),
    }


def session_inputs(session: Session) -> dict[str, str]:
    return {"goal": session.goal, "transcript": session.transcript()}


@dataclass(frozen=True)
class Verdict:
    item_id: str
    passed: bool
    reasoning: str
    p_pass: float | None = None  # from logprobs, for cascades


class Judge:
    def __init__(
        self,
        spec: JudgeSpec,
        client: LLMClient,
        model: str,
        temperature: float = 0.0,
        purpose_suffix: str = "",
    ):
        self.spec, self.client, self.model, self.temperature = spec, client, model, temperature
        self.purpose = f"judge.{spec.name}{purpose_suffix}"

    def evaluate_inputs(self, item_id: str, inputs: dict[str, str]) -> Verdict:
        comp = self.client.complete(
            [Message(role="user", content=self.spec.render(inputs))],
            model=self.model,
            purpose=self.purpose,
            temperature=self.temperature,
            json_mode=True,
            logprobs=True,
        )
        try:
            data = comp.json()
            answer = str(data.get("answer", "")).strip().lower()
            reasoning = str(data.get("reasoning", ""))
        except ValueError:
            answer, reasoning = "fail", f"unparseable judge output: {comp.text[:120]}"
        passed = answer == "pass"
        p_pass = comp.token_probs.get("Pass") if comp.token_probs else None
        return Verdict(item_id, passed, reasoning, p_pass)

    def __call__(self, trace: Trace) -> Verdict:
        return self.evaluate_inputs(trace.id, trace_inputs(trace))

    def on_session(self, session: Session) -> Verdict:
        return self.evaluate_inputs(session.id, session_inputs(session))

    def label_stability(self, trace: Trace, runs: int = 5, temperature: float = 0.7) -> float:
        """Fraction of runs agreeing with the majority label. <1.0 means the rubric is ambiguous here."""
        votes = []
        for i in range(runs):
            j = Judge(self.spec, _salted(self.client, i), self.model, temperature)
            votes.append(j(trace).passed)
        majority = sum(votes) * 2 >= runs
        return sum(v == majority for v in votes) / runs


def _salted(client: LLMClient, i: int) -> LLMClient:
    from ..llm.mock import MockLLM

    return MockLLM(salt=str(i)) if isinstance(client, MockLLM) else client
