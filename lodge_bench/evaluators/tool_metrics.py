"""Tool-calling metrics.

``has_tool_call`` is mechanical (did the agent call any tool during the episode). ``tool_call_success``
is deliberately NOT here: it is a dialogue-grounded judgment produced by ``ToolCallJudge``
(see ``tool_judge.py``) — kept separate from both this module and the outcome judge so each grader
stays single-purpose.
"""

from __future__ import annotations


def has_tool_call(transcript: list[dict]) -> float:
    """1.0 if any assistant turn in the transcript carries a tool call, else 0.0."""
    for msg in transcript:
        if msg.get("role") == "assistant" and msg.get("tool_calls"):
            return 1.0
    return 0.0
