"""The orchestration loop. This is the heartbeat of the harness.

The loop is intentionally "dumb":
    assemble context -> call LLM -> if tool_calls: execute & feed back -> else done

All intelligence lives in the model's tool selection. The harness manages turns,
budgets, compaction, and observability.

This mirrors Anthropic's description of the Claude Code runtime as a "dumb loop
where all intelligence lives in the model".
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any

from .llm import LLMClient
from .memory import Memory, Summarizer
from .registry import ToolRegistry
from .trajectory import Trajectory


DEFAULT_SYSTEM_PROMPT = """You are a capable AI agent operating inside a tool-using harness.

You have access to the tools listed in the tool schema. Use them to make progress on
the user's task. Think briefly before each tool call. When you have enough information
to answer, respond with a final answer (no tool calls).

Guidelines:
- Prefer fewer, higher-signal tool calls over many low-signal ones.
- When searching, refine queries based on what you learned in earlier results.
- If a tool returns an error, read it and adjust — don't retry blindly.
- Stop calling tools once you can answer confidently.
"""


@dataclass
class RunResult:
    final_answer: str
    steps_used: int
    trajectory: Trajectory
    stop_reason: str  # "finish" | "max_steps" | "error"


class Harness:
    """A minimal ReAct/TAO loop with tools, memory, compaction, and trajectory logging."""

    def __init__(
        self,
        registry: ToolRegistry,
        llm: LLMClient | None = None,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        max_steps: int | None = None,
        compact_threshold: int | None = None,
        verbose: bool = True,
    ):
        self.registry = registry
        self.llm = llm or LLMClient()
        self.system_prompt = system_prompt
        self.max_steps = max_steps or int(os.environ.get("HARNESS_MAX_STEPS", "20"))
        self.compact_threshold = compact_threshold or int(
            os.environ.get("HARNESS_COMPACT_THRESHOLD", "12000")
        )
        self.verbose = verbose
        self._summarizer = Summarizer(self.llm)

    def run(self, user_task: str) -> RunResult:
        memory = Memory(
            system_prompt=self.system_prompt,
            compact_threshold=self.compact_threshold,
        )
        memory.add_user(user_task)
        traj = Trajectory()
        traj.log("start", task=user_task, model=self.llm.model)
        self._say(f"[run {traj.run_id}] task: {user_task}")

        tools = self.registry.as_openai_tools()

        for step in range(1, self.max_steps + 1):
            if memory.needs_compaction():
                self._say(f"[step {step}] compacting memory ({memory.total_tokens()} tokens)")
                summary = memory.compact(self._summarizer)
                traj.log("compact", step=step, summary=summary)

            try:
                resp = self.llm.complete(messages=memory.render(), tools=tools)
            except Exception as e:
                traj.log("error", step=step, error=str(e))
                return RunResult(
                    final_answer=f"[error] {e}",
                    steps_used=step,
                    trajectory=traj,
                    stop_reason="error",
                )

            # No tool calls => the model is giving its final answer.
            if not resp.has_tool_calls:
                final = resp.content or "(empty response)"
                memory.add_assistant(final)
                traj.log("finish", step=step, answer=final)
                self._say(f"[step {step}] finish: {self._truncate(final, 200)}")
                return RunResult(
                    final_answer=final,
                    steps_used=step,
                    trajectory=traj,
                    stop_reason="finish",
                )

            # Persist assistant turn (incl. tool_calls) before executing.
            memory.add_assistant(resp.content, tool_calls=resp.tool_calls)
            if resp.content:
                self._say(f"[step {step}] think: {self._truncate(resp.content, 200)}")
            traj.log(
                "assistant",
                step=step,
                content=resp.content,
                tool_calls=resp.tool_calls,
            )

            # Execute each tool call and feed observations back.
            for call in resp.tool_calls:
                self._execute_tool_call(call, memory, traj, step)

        # Fell off the end without the model emitting a final answer.
        traj.log("max_steps_reached", step=self.max_steps)
        return RunResult(
            final_answer="[max steps reached without final answer]",
            steps_used=self.max_steps,
            trajectory=traj,
            stop_reason="max_steps",
        )

    def _execute_tool_call(
        self,
        call: dict[str, Any],
        memory: Memory,
        traj: Trajectory,
        step: int,
    ) -> None:
        call_id = call.get("id", "")
        fn_block = call.get("function", {})
        name = fn_block.get("name", "")
        raw_args = fn_block.get("arguments", "{}")

        try:
            args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
        except json.JSONDecodeError as e:
            obs = f"[harness error] could not parse arguments: {e}"
            memory.add_tool_result(call_id, name, obs)
            traj.log("tool_error", step=step, tool=name, error=obs)
            self._say(f"[step {step}] tool {name}: {obs}")
            return

        tool = self.registry.get(name)
        if tool is None:
            obs = f"[harness error] unknown tool: {name}"
            memory.add_tool_result(call_id, name, obs)
            traj.log("tool_error", step=step, tool=name, error=obs)
            self._say(f"[step {step}] tool {name}: {obs}")
            return

        self._say(f"[step {step}] tool:  {name}({self._fmt_args(args)})")
        obs = tool.call(**args)
        memory.add_tool_result(call_id, name, obs)
        traj.log("tool_result", step=step, tool=name, args=args, observation=obs)
        self._say(f"[step {step}] obs:   {self._truncate(obs, 200)}")

    def _say(self, msg: str) -> None:
        if self.verbose:
            print(msg, flush=True)

    @staticmethod
    def _truncate(s: str, n: int) -> str:
        s = s.replace("\n", " ")
        return s if len(s) <= n else s[:n] + "…"

    @staticmethod
    def _fmt_args(args: dict[str, Any]) -> str:
        parts = []
        for k, v in args.items():
            sv = str(v)
            if len(sv) > 60:
                sv = sv[:60] + "…"
            parts.append(f"{k}={sv!r}")
        return ", ".join(parts)
