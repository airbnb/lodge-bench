"""Example ``LLMClient`` adapter for any OpenAI-compatible endpoint (OpenAI, Azure, a local vLLM /
Ollama server, ...). This is the reference adapter the public benchmark ships: set ``api_key`` /
``base_url`` (or the ``OPENAI_API_KEY`` / ``OPENAI_BASE_URL`` env vars) and pass ``OpenAIClient`` into
``evaluate_task`` / ``run_catalog``.

``complete()`` — the OpenAI-style call + tool-call parsing — is factored out so any adapter built on an
OpenAI-compatible client (including ones with a different transport) can reuse it and only
differ in how the client is constructed.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from .llm import ChatResult, ToolCall


def _loads(s):
    try:
        return json.loads(s) if isinstance(s, str) else (s or {})
    except (ValueError, TypeError):
        return {}


def complete(
    client: Any,
    model: str,
    messages: list[dict],
    tools: list[dict] | None = None,
    temperature: float = 0.0,
    *,
    use_max_completion_tokens: bool = False,
    omit_temperature: bool = False,
    max_tokens: int | None = None,
    extra_body: dict | None = None,
) -> ChatResult:
    """One OpenAI-compatible chat completion -> ChatResult. ``client`` is anything exposing
    ``chat.completions.create`` (an ``openai.OpenAI`` or any compatible client).

    ``extra_body`` is passed straight through to the API call — used by self-hosted vLLM servers for
    non-OpenAI knobs (e.g. ``{"chat_template_kwargs": {"enable_thinking": False}}``)."""
    kwargs: dict = {"model": model, "messages": messages}
    if not omit_temperature:
        kwargs["temperature"] = temperature
    if max_tokens is not None:
        kwargs["max_completion_tokens" if use_max_completion_tokens else "max_tokens"] = max_tokens
    if extra_body is not None:
        kwargs["extra_body"] = extra_body
    if tools:
        kwargs["tools"] = tools
        kwargs["tool_choice"] = "auto"
    msg = client.chat.completions.create(**kwargs).choices[0].message
    tool_calls = [
        ToolCall(name=tc.function.name, arguments=_loads(tc.function.arguments), id=tc.id)
        for tc in (msg.tool_calls or [])
    ]
    return ChatResult(content=msg.content, tool_calls=tool_calls)


@dataclass
class OpenAIClient:
    """An ``LLMClient`` over an OpenAI-compatible endpoint. Provide a ready ``client``, or leave it
    None to build ``openai.OpenAI(base_url=..., api_key=...)`` (falling back to env vars).

    ``use_max_completion_tokens`` / ``omit_temperature`` accommodate models (e.g. GPT-5 / o-series)
    that require ``max_completion_tokens`` and reject a ``temperature`` argument. ``extra_body`` is sent
    with every request, e.g. ``{"chat_template_kwargs": {"enable_thinking": False}}`` for a vLLM server.
    """

    model: str
    base_url: str | None = None
    api_key: str | None = None
    max_tokens: int | None = None
    use_max_completion_tokens: bool = False
    omit_temperature: bool = False
    extra_body: dict | None = None
    client: Any = None
    _retries: int = field(default=4, repr=False)

    def __post_init__(self):
        if self.client is None:
            from openai import OpenAI

            self.client = OpenAI(base_url=self.base_url, api_key=self.api_key)

    def chat(self, messages: list[dict], tools: list[dict] | None = None, temperature: float = 0.0):
        import time

        for attempt in range(self._retries):
            try:
                return complete(
                    self.client,
                    self.model,
                    messages,
                    tools,
                    temperature,
                    use_max_completion_tokens=self.use_max_completion_tokens,
                    omit_temperature=self.omit_temperature,
                    max_tokens=self.max_tokens,
                    extra_body=self.extra_body,
                )
            except Exception:
                if attempt == self._retries - 1:
                    raise
                time.sleep((attempt + 1) * 2.0)
