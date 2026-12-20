"""Minimal LLM interface for the public LODGE-Bench eval — no provider lock-in.

The reference agent, user simulator, and judges depend only on ``LLMClient``. Ship your own adapter
(OpenAI, Anthropic, a local server, ...) implementing ``chat``. ``FakeLLMClient`` drives the unit
tests deterministically with no network.

Function-calling shape follows OpenAI: pass ``tools`` (a list of function schemas) and the model may
return ``tool_calls``; omit ``tools`` and it returns text in ``content``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable


@dataclass
class ToolCall:
    name: str
    arguments: dict
    id: str | None = None


@dataclass
class ChatResult:
    content: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)


@runtime_checkable
class LLMClient(Protocol):
    def chat(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        temperature: float = 0.0,
    ) -> ChatResult:
        """Return one completion. With ``tools`` the model may emit ``tool_calls``."""
        ...


class FakeLLMClient:
    """Deterministic client for tests: replays a scripted list of ``ChatResult`` in order.

    Records every call in ``self.calls`` so tests can assert on the messages/tools the caller sent.
    """

    def __init__(self, script: list[ChatResult]):
        self._script = list(script)
        self.calls: list[dict] = []

    def chat(self, messages, tools=None, temperature=0.0) -> ChatResult:
        self.calls.append({"messages": messages, "tools": tools, "temperature": temperature})
        return self._script.pop(0) if self._script else ChatResult(content="")
