"""The OpenAI adapter, exercised against a fake SDK client (no network, no key)."""

import math
from types import SimpleNamespace as NS

import pytest

pytest.importorskip("openai")

from supportevals.llm.base import Message
from supportevals.llm.openai_client import OpenAIClient


class FakeCompletions:
    def __init__(self):
        self.kwargs = None

    def create(self, **kwargs):
        self.kwargs = kwargs
        tc = NS(id="call_1", function=NS(name="lookup_order", arguments='{"order_id": "O-1004"}'))
        lp = NS(
            content=[
                NS(token='{"', top_logprobs=[]),
                NS(
                    token="Pass",
                    top_logprobs=[
                        NS(token="Pass", logprob=math.log(0.8)),
                        NS(token="Fail", logprob=math.log(0.2)),
                    ],
                ),
            ]
        )
        choice = NS(message=NS(content=None, tool_calls=[tc]), logprobs=lp)
        return NS(
            choices=[choice], model="gpt-test-2025", usage=NS(prompt_tokens=10, completion_tokens=5)
        )


def test_adapter_maps_tools_and_logprobs():
    client = OpenAIClient.__new__(OpenAIClient)
    fake = FakeCompletions()
    client._client = NS(chat=NS(completions=fake))
    client._max_retries = 0
    comp = client.complete(
        [Message(role="user", content="hi")],
        model="gpt-test",
        purpose="agent",
        tools=[{"type": "function", "function": {"name": "lookup_order"}}],
        logprobs=True,
    )
    assert comp.message.tool_calls[0].parsed_arguments() == {"order_id": "O-1004"}
    assert abs(comp.token_probs["Pass"] - 0.8) < 1e-9
    assert fake.kwargs["top_logprobs"] == 10 and fake.kwargs["tools"]
