"""Tool registry. Decorator-based registration with auto schema generation.

Production harnesses (Claude Code, OpenAI Agents SDK) all converge on this pattern:
a typed Python function -> JSON schema -> tool definition passed to the model.
"""
from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import Any, Callable, get_type_hints


PY_TO_JSON_TYPE = {
    str: "string",
    int: "integer",
    float: "number",
    bool: "boolean",
    list: "array",
    dict: "object",
}


@dataclass
class Tool:
    name: str
    description: str
    fn: Callable[..., Any]
    schema: dict[str, Any]

    def call(self, **kwargs: Any) -> str:
        """Invoke the tool. Always returns a string (LLM-readable observation)."""
        try:
            result = self.fn(**kwargs)
        except Exception as e:
            # Surface errors to the model — don't crash the loop.
            return f"[tool error] {type(e).__name__}: {e}"
        if isinstance(result, str):
            return result
        return str(result)


def _build_schema(fn: Callable[..., Any]) -> dict[str, Any]:
    """Inspect the function signature and build an OpenAI-compatible parameter schema."""
    sig = inspect.signature(fn)
    hints = get_type_hints(fn)
    properties: dict[str, Any] = {}
    required: list[str] = []

    for name, param in sig.parameters.items():
        py_type = hints.get(name, str)
        json_type = PY_TO_JSON_TYPE.get(py_type, "string")
        prop: dict[str, Any] = {"type": json_type}
        # Pull per-param description from a `__param_docs__` attribute if present.
        param_docs = getattr(fn, "__param_docs__", {})
        if name in param_docs:
            prop["description"] = param_docs[name]
        properties[name] = prop
        if param.default is inspect.Parameter.empty:
            required.append(name)

    return {
        "type": "object",
        "properties": properties,
        "required": required,
    }


def tool(
    description: str,
    **param_docs: str,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Decorator: mark a function as a tool. Param descriptions are passed as kwargs.

    Example:
        @tool("Read a file", path="absolute path to the file")
        def read_file(path: str) -> str:
            return open(path).read()
    """
    def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        fn.__is_tool__ = True  # type: ignore[attr-defined]
        fn.__tool_description__ = description  # type: ignore[attr-defined]
        fn.__param_docs__ = param_docs  # type: ignore[attr-defined]
        return fn
    return decorator


class ToolRegistry:
    """Holds all available tools and renders them to the OpenAI tools[] format."""

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, fn: Callable[..., Any]) -> None:
        if not getattr(fn, "__is_tool__", False):
            raise ValueError(f"{fn.__name__} is not decorated with @tool")
        name = fn.__name__
        self._tools[name] = Tool(
            name=name,
            description=fn.__tool_description__,  # type: ignore[attr-defined]
            fn=fn,
            schema=_build_schema(fn),
        )

    def register_all(self, fns: list[Callable[..., Any]]) -> None:
        for fn in fns:
            self.register(fn)

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def as_openai_tools(self) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.schema,
                },
            }
            for t in self._tools.values()
        ]

    def names(self) -> list[str]:
        return list(self._tools.keys())
