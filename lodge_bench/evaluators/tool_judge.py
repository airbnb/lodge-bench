"""ToolCallJudge — dialogue-grounded ``tool_call_success``.

A SEPARATE LLM grader (kept out of the outcome ``Judge`` so each stays single-purpose). It reads
the guest's requests + the tools the agent actually called, and decides whether the agent called the
RIGHT tool for what the guest asked (fetch_price for a price question, create_reservation when told to
book, ...). Only meaningful with fine-grained tools (fetch_*), which the reference agent uses.

``has_tool_call`` (did it call anything) stays mechanical in ``tool_metrics``; this adds the
correctness verdict. One extra LLM call per episode — negligible vs the ~2·max_turns agent/user calls.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from ..models.llm import LLMClient

RUBRIC = """You grade an assistant's TOOL USE in a travel booking conversation. Given the guest's
requests and the tools the assistant called, decide whether the assistant called the RIGHT tools for
what the guest asked — e.g. fetch_price when asked about price, fetch_amenity for amenities,
fetch_location for where it is, create_reservation when told to book. Missing a clearly-warranted tool,
or calling an irrelevant one in its place, is a FAIL. A conversation that needed no tool and used none
is a PASS.

## Tools available to the assistant
{tool_names}

## Conversation (guest turns + the assistant's tool calls)
{transcript}

## Output EXACTLY
TOOL_CALL_SUCCESS: PASS|FAIL — <brief>
REASON: <one sentence>"""


def render_tool_transcript(messages: list[dict]) -> str:
    """Guest turns + the assistant's tool calls (names + args), in order. Skips system/tool-results."""
    lines = []
    for m in messages:
        role = m.get("role")
        if role == "user":
            lines.append(f"GUEST: {m.get('content', '')}")
        elif role == "assistant":
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function") or {}
                lines.append(f"ASSISTANT_CALLS: {fn.get('name')}({fn.get('arguments', '{}')})")
            if m.get("content"):
                lines.append(f"ASSISTANT: {m['content']}")
    return "\n".join(lines)


def parse_tool_judge_output(raw: str) -> dict:
    m = re.search(r"TOOL_CALL_SUCCESS:\s*(PASS|FAIL)", raw, re.IGNORECASE)
    reason = re.search(r"REASON:\s*(.+)", raw, re.IGNORECASE)
    return {
        "tool_call_success": 1.0 if (m and m.group(1).upper() == "PASS") else 0.0,
        "reason": reason.group(1).strip() if reason else "",
    }


@dataclass
class ToolCallJudge:
    llm: LLMClient
    temperature: float = 0.0

    def evaluate(self, *, transcript: list[dict], tool_names: list[str]) -> dict:
        prompt = RUBRIC.format(
            tool_names=", ".join(tool_names),
            transcript=render_tool_transcript(transcript),
        )
        out = self.llm.chat([{"role": "user", "content": prompt}], temperature=self.temperature)
        return parse_tool_judge_output(out.content or "")
