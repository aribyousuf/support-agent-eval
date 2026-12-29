import pytest

from supportevals.app import mock_agent
from supportevals.app.agent import SupportAgent


@pytest.fixture
def agent() -> SupportAgent:
    return SupportAgent.from_settings()


@pytest.fixture
def perfect_agent(monkeypatch: pytest.MonkeyPatch) -> SupportAgent:
    """The mock agent with every fault rate set to zero: it should follow the spec exactly."""
    monkeypatch.setattr(mock_agent, "FAULT_RATES", {k: 0.0 for k in mock_agent.FAULT_RATES})
    return SupportAgent.from_settings()
