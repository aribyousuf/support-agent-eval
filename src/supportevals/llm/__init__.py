from __future__ import annotations

from ..config import Settings, get_settings
from .base import Completion, LLMClient, Message, ToolCall, parse_json_object
from .cache import CachedClient
from .mock import MockLLM


def get_client(
    settings: Settings | None = None, *, cache: bool = True, salt: str = ""
) -> LLMClient:
    """Build the configured client. Mock is the default so CI never needs a key."""
    s = settings or get_settings()
    inner: LLMClient
    if s.provider == "openai":
        from .openai_client import OpenAIClient

        inner = OpenAIClient()
    else:
        inner = MockLLM(salt=salt)
    if cache and s.provider != "mock":
        return CachedClient(inner, s.paths.resolve("cache"))
    return inner


__all__ = [
    "CachedClient",
    "Completion",
    "LLMClient",
    "Message",
    "MockLLM",
    "ToolCall",
    "get_client",
    "parse_json_object",
]
