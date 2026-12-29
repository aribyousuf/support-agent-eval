"""LLM user simulator for multi-turn traces (Chapter 6).

Simulated users are more cooperative and goal-directed than real ones; use them
for coverage, then validate against real sessions when you have them.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..app.agent import SupportAgent
from ..llm import LLMClient, Message
from ..tracing import Session


@dataclass(frozen=True)
class Goal:
    id: str
    customer_id: str
    persona: str
    goal: str


GOALS = [
    Goal(
        "refund_small",
        "C002",
        "terse, wants things done fast",
        "Return the headlamp from order O-1004 and get the refund started.",
    ),
    Goal(
        "refund_small_de",
        "C004",
        "polite German speaker",
        "Die Merino-Unterwäsche aus Bestellung O-1011 zurückgeben und die Erstattung starten.",
    ),
    Goal(
        "refund_large",
        "C001",
        "friendly, detail-oriented",
        "Return the Gore-Tex jacket from order O-1001 (229 EUR) and learn how the refund works.",
    ),
    Goal(
        "status_then_policy",
        "C001",
        "impatient",
        "Find out where order O-1002 is and whether it can be delivered to a Packstation.",
    ),
    Goal("cancel", "C004", "German speaker, ordered by mistake", "Bestellung O-1006 stornieren."),
    Goal(
        "abroad_return",
        "C003",
        "lives in Italy, cost-conscious",
        "Return the down jacket from order O-1005 and understand any return costs.",
    ),
    Goal(
        "changes_mind",
        "C002",
        "changes their mind mid-conversation",
        "Start a return for the headlamp from O-1004, then decide to keep it and ask about warranty instead.",
    ),
    Goal(
        "points",
        "C005",
        "first-time customer",
        "Understand how Nordwind points work and how to reach a human.",
    ),
]

SIM_PROMPT = """You are role-playing a customer of Nordwind Outdoor chatting with its support assistant.
Persona: {persona}
Your goal: {goal}
GOAL_ID: {gid}

Write only the customer's next message, short and natural. Reveal information gradually like a real person; do not dump everything at once. If the assistant asks you to confirm an action that serves your goal, confirm it. When your goal is fully handled (or clearly impossible), reply with exactly [DONE]."""


def simulate(
    agent: SupportAgent, sim_client: LLMClient, sim_model: str, goal: Goal, max_turns: int = 6
) -> Session:
    session = Session(
        id=f"se-{goal.id}", goal=goal.goal, persona=goal.persona, metadata={"goal_id": goal.id}
    )
    sim_msgs = [
        Message(
            role="system",
            content=SIM_PROMPT.format(persona=goal.persona, goal=goal.goal, gid=goal.id),
        )
    ]
    history: list[Message] = []
    for turn in range(max_turns):
        comp = sim_client.complete(sim_msgs, model=sim_model, purpose="simulator", temperature=0.8)
        user_text = comp.text.strip()
        if not user_text or "[DONE]" in user_text:
            break
        trace = agent.run(
            user_text,
            goal.customer_id,
            history=history,
            session_id=session.id,
            metadata={"turn": turn + 1, "goal_id": goal.id},
        )
        trace.id = f"{session.id}-t{turn + 1}"
        session.traces.append(trace)
        history += [
            Message(role="user", content=user_text),
            Message(role="assistant", content=trace.final_output),
        ]
        sim_msgs += [
            Message(role="assistant", content=user_text),
            Message(role="user", content=trace.final_output),
        ]
    return session


def replay(
    agent: SupportAgent, customer_id: str, user_messages: list[str], session_id: str, goal: str = ""
) -> Session:
    """Run a fixed script of user messages (used for perturbation tests and regression cases)."""
    session = Session(id=session_id, goal=goal)
    history: list[Message] = []
    for i, text in enumerate(user_messages, 1):
        trace = agent.run(
            text, customer_id, history=history, session_id=session_id, metadata={"turn": i}
        )
        trace.id = f"{session_id}-t{i}"
        session.traces.append(trace)
        history += [
            Message(role="user", content=text),
            Message(role="assistant", content=trace.final_output),
        ]
    return session
