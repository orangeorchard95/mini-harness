"""Memory: conversation history with budgeted compaction.

The harness keeps every message in a flat list. When the rough token count exceeds
a threshold, early messages are summarized by the LLM and the summary replaces them.

This mirrors what Claude Code calls "compaction" — preserve architectural decisions
and unresolved state, drop verbose intermediate tool outputs.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


def rough_token_count(text: str) -> int:
    """~4 chars per token is good enough for budget decisions."""
    return max(1, len(text) // 4)


def message_tokens(msg: dict[str, Any]) -> int:
    content = msg.get("content") or ""
    tc = msg.get("tool_calls") or []
    extra = sum(rough_token_count(str(c)) for c in tc)
    return rough_token_count(str(content)) + extra


@dataclass
class Memory:
    system_prompt: str
    messages: list[dict[str, Any]] = field(default_factory=list)
    compact_threshold: int = 12000
    keep_recent: int = 6  # always keep this many tail messages uncompacted

    def add_user(self, content: str) -> None:
        self.messages.append({"role": "user", "content": content})

    def add_assistant(
        self,
        content: str | None,
        tool_calls: list[dict[str, Any]] | None = None,
    ) -> None:
        msg: dict[str, Any] = {"role": "assistant", "content": content or ""}
        if tool_calls:
            msg["tool_calls"] = tool_calls
        self.messages.append(msg)

    def add_tool_result(self, tool_call_id: str, name: str, content: str) -> None:
        self.messages.append({
            "role": "tool",
            "tool_call_id": tool_call_id,
            "name": name,
            "content": content,
        })

    def total_tokens(self) -> int:
        return rough_token_count(self.system_prompt) + sum(
            message_tokens(m) for m in self.messages
        )

    def render(self) -> list[dict[str, Any]]:
        """The full message list sent to the model."""
        return [{"role": "system", "content": self.system_prompt}, *self.messages]

    def needs_compaction(self) -> bool:
        return self.total_tokens() > self.compact_threshold

    def compact(self, summarizer: "Summarizer") -> str:
        """Replace early messages with a summary. Returns the summary text.

        Strategy: keep the last `keep_recent` messages verbatim. Summarize the rest.
        Never compact across an assistant/tool boundary — if the cut would split a
        tool_calls/tool_result pair, walk back one more.
        """
        n = len(self.messages)
        if n <= self.keep_recent:
            return ""

        cut = n - self.keep_recent
        # Don't split a tool_calls message from its tool results.
        while cut > 0 and self.messages[cut].get("role") == "tool":
            cut -= 1

        to_summarize = self.messages[:cut]
        kept = self.messages[cut:]

        summary = summarizer.summarize(to_summarize)
        self.messages = [
            {
                "role": "user",
                "content": f"[Earlier turns summarized] {summary}",
            },
            *kept,
        ]
        return summary


class Summarizer:
    """Wraps an LLMClient to produce a compaction summary."""

    PROMPT = (
        "You are summarizing earlier turns of an agent conversation so the agent can "
        "continue without losing critical state. Output a tight summary covering:\n"
        "- The user's goal\n"
        "- Key facts already gathered (with sources where applicable)\n"
        "- Tools already invoked and their useful results\n"
        "- Any unresolved questions or dead ends\n"
        "Drop verbose tool outputs. Aim for under 500 tokens."
    )

    def __init__(self, llm: Any) -> None:
        self.llm = llm

    def summarize(self, messages: list[dict[str, Any]]) -> str:
        # Render the messages as a compact transcript for the summarizer.
        lines: list[str] = []
        for m in messages:
            role = m["role"]
            content = m.get("content") or ""
            if role == "assistant" and m.get("tool_calls"):
                calls = ", ".join(
                    tc["function"]["name"] for tc in m["tool_calls"]
                )
                lines.append(f"[assistant called: {calls}] {content}")
            elif role == "tool":
                lines.append(f"[tool {m.get('name')} result] {content[:500]}")
            else:
                lines.append(f"[{role}] {content}")
        transcript = "\n".join(lines)

        resp = self.llm.complete(
            messages=[
                {"role": "system", "content": self.PROMPT},
                {"role": "user", "content": transcript},
            ],
            temperature=0.1,
        )
        return resp.content or "(summary unavailable)"
