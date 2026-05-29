"""CLI entrypoint. Run a single task end-to-end against the harness.

Usage:
    python -m examples.run "Find the latest Kimi K2.6 release notes and summarize."
"""
from __future__ import annotations

import sys

from dotenv import load_dotenv

from harness import Harness, ToolRegistry
from harness.tools import ALL_TOOLS


def main() -> int:
    load_dotenv()

    if len(sys.argv) < 2:
        print("usage: python -m examples.run \"<your task>\"", file=sys.stderr)
        return 1

    task = " ".join(sys.argv[1:])

    registry = ToolRegistry()
    registry.register_all(ALL_TOOLS)

    print(f"available tools: {', '.join(registry.names())}")
    print("-" * 60)

    harness = Harness(registry=registry, verbose=True)
    result = harness.run(task)

    print("-" * 60)
    print(f"stop reason: {result.stop_reason}")
    print(f"steps used:  {result.steps_used}")
    print(f"trace:       {result.trajectory.path}")
    print()
    print("FINAL ANSWER:")
    print(result.final_answer)
    return 0


if __name__ == "__main__":
    sys.exit(main())
