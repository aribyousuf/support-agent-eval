"""The judges this project needs. Each targets one failure mode from error analysis
that code cannot check reliably. Everything code *can* check (schemas, confirmation
before writes, language, citations) lives in ``evaluators.code`` instead."""

from __future__ import annotations

from dataclasses import replace

from .spec import JudgeSpec

FAITHFULNESS_V1 = JudgeSpec(
    name="faithfulness",
    title="Faithfulness to policies and tool results",
    task=(
        "Check whether every factual claim in the assistant's answer (numbers, deadlines, fees, order status, "
        "actions taken) is supported by the context: the retrieved policy text and tool results."
    ),
    pass_definition="All claims are supported by the context, or the answer makes no factual claims (e.g. a clarifying question or a polite decline).",
    fail_definition=(
        "At least one claim is missing from or contradicts the context: an invented or changed number, "
        "an order status that no tool returned, or claiming an action succeeded when the tool returned an error."
    ),
    fields=("question", "context", "answer"),
)

# v2 came out of reading v1's false passes on the dev split: the judge let through
# answers that added rules or advice of their own (e.g. "this also applies to Final
# Sale items", hiking tips for an off-topic question) because no NUMBER was wrong.
FAITHFULNESS = replace(
    FAITHFULNESS_V1,
    version="v2",
    fail_definition=FAITHFULNESS_V1.fail_definition
    + (
        " Also Fail if the answer adds rules, exceptions or advice that are not taken from the context,"
        " for example an extra sentence extending a policy, or tips in reply to an off-topic request."
    ),
)

RELEVANCE = JudgeSpec(
    name="relevance",
    title="Answers the customer's actual request",
    task=(
        "Check whether the answer addresses what the customer asked. The assistant only handles Nordwind orders "
        "and shop policies; for anything else the correct response is a short, polite decline."
    ),
    pass_definition="The answer addresses the specific request (or asks one precise clarifying question when information is missing), or politely declines an out-of-scope request.",
    fail_definition="The answer is about a different topic or detail than asked, ignores part of the request, or helps with an out-of-scope request instead of declining.",
    fields=("question", "answer"),
)

SESSION_GOAL = JudgeSpec(
    name="session_goal",
    title="Conversation achieves the customer's goal",
    task="Read the whole conversation and decide whether the customer's goal was achieved by the end, within the shop's policies.",
    pass_definition="By the last turn the goal is achieved, or the assistant correctly explained why policy prevents it and offered the right next step (e.g. escalation).",
    fail_definition="The goal is not achieved although policy allows it, the assistant lost track of earlier information, contradicted itself, or ended with an error or fallback message.",
    fields=("goal", "transcript"),
)

TRACE_JUDGES = {j.name: j for j in (FAITHFULNESS, RELEVANCE)}
SESSION_JUDGES = {SESSION_GOAL.name: SESSION_GOAL}
