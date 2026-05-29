"""Sanity tests that don't need an API key.

Run with: python -m pytest tests/ -q
Or:       python -m unittest tests.test_basic
"""
from __future__ import annotations

import unittest

from harness import ToolRegistry, tool
from harness.memory import Memory, message_tokens, rough_token_count


# ---------- Tool registry ----------

@tool("Add two numbers", a="left operand", b="right operand")
def add(a: int, b: int) -> str:
    return str(a + b)


@tool("Greet someone", name="who to greet")
def greet(name: str) -> str:
    return f"hello {name}"


class TestRegistry(unittest.TestCase):
    def test_register_and_schema(self):
        reg = ToolRegistry()
        reg.register(add)
        reg.register(greet)
        self.assertEqual(set(reg.names()), {"add", "greet"})

        schemas = reg.as_openai_tools()
        self.assertEqual(len(schemas), 2)
        add_schema = next(s for s in schemas if s["function"]["name"] == "add")
        params = add_schema["function"]["parameters"]
        self.assertEqual(params["type"], "object")
        self.assertEqual(set(params["required"]), {"a", "b"})
        self.assertEqual(params["properties"]["a"]["type"], "integer")
        self.assertEqual(params["properties"]["a"]["description"], "left operand")

    def test_call(self):
        reg = ToolRegistry()
        reg.register(add)
        out = reg.get("add").call(a=2, b=3)
        self.assertEqual(out, "5")

    def test_unknown_tool_returns_none(self):
        reg = ToolRegistry()
        self.assertIsNone(reg.get("nope"))

    def test_tool_error_is_caught(self):
        @tool("Boom")
        def boom() -> str:
            raise RuntimeError("kaboom")

        reg = ToolRegistry()
        reg.register(boom)
        out = reg.get("boom").call()
        self.assertIn("tool error", out)
        self.assertIn("kaboom", out)


# ---------- Memory ----------

class TestMemory(unittest.TestCase):
    def test_basic_roundtrip(self):
        mem = Memory(system_prompt="sys")
        mem.add_user("hi")
        mem.add_assistant("hello")
        rendered = mem.render()
        self.assertEqual(rendered[0]["role"], "system")
        self.assertEqual(rendered[1]["content"], "hi")
        self.assertEqual(rendered[2]["content"], "hello")

    def test_compaction_keeps_recent(self):
        mem = Memory(
            system_prompt="sys",
            compact_threshold=50,
            keep_recent=2,
        )
        # Stuff in lots of messages.
        for i in range(10):
            mem.add_user(f"long message number {i} with padding " * 5)
            mem.add_assistant(f"reply {i} also padded " * 5)

        self.assertTrue(mem.needs_compaction())

        class FakeSummarizer:
            def summarize(self, msgs):
                return f"summarized {len(msgs)} messages"

        before = len(mem.messages)
        mem.compact(FakeSummarizer())
        after = len(mem.messages)

        self.assertLess(after, before)
        # First message should be the summary stub.
        self.assertTrue(mem.messages[0]["content"].startswith("[Earlier turns summarized]"))
        # Last 2 originals preserved.
        self.assertEqual(after, 1 + 2)  # summary + keep_recent

    def test_token_count_heuristic(self):
        self.assertGreater(rough_token_count("a" * 100), 0)
        msg = {"role": "user", "content": "hello world"}
        self.assertGreaterEqual(message_tokens(msg), 1)


if __name__ == "__main__":
    unittest.main()
