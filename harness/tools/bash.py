"""Sandboxed bash execution.

Real production sandboxes use Firecracker / gVisor / Docker. For an educational
harness, we lean on subprocess with a timeout and an output cap. Good enough to
demonstrate the harness side of the contract: every shell command gets a bounded,
observable execution envelope.
"""
from __future__ import annotations

import subprocess

from ..registry import tool


MAX_OUTPUT_CHARS = 4000


@tool(
    "Run a shell command. Returns combined stdout/stderr (truncated). "
    "Use sparingly — prefer dedicated tools when available.",
    command="the shell command to run",
    timeout="seconds before the command is killed (default 30)",
)
def bash(command: str, timeout: int = 30) -> str:
    try:
        proc = subprocess.run(
            command,
            shell=True,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return f"[timeout after {timeout}s]"
    output = (proc.stdout or "") + (proc.stderr or "")
    if len(output) > MAX_OUTPUT_CHARS:
        output = output[:MAX_OUTPUT_CHARS] + f"\n…[truncated, {len(output)} total chars]"
    return f"exit={proc.returncode}\n{output}"


TOOLS = [bash]
