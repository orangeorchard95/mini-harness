"""LLM client. Speaks the OpenAI-compatible /chat/completions protocol.

Kimi K2.5 / K2.6 expose this endpoint at https://api.moonshot.ai/v1.
Swap base_url to point at any OpenAI-compatible provider.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import httpx


@dataclass
class LLMResponse:
    content: str | None
    tool_calls: list[dict[str, Any]]
    raw: dict[str, Any]

    @property
    def has_tool_calls(self) -> bool:
        return bool(self.tool_calls)


class LLMClient:
    """Thin wrapper over /chat/completions. No retry, no streaming — keep it readable."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str = "https://api.moonshot.ai/v1",
        model: str | None = None,
        timeout: float = 120.0,
    ):
        self.api_key = api_key or os.environ["MOONSHOT_API_KEY"]
        self.base_url = base_url.rstrip("/")
        self.model = model or os.environ.get("HARNESS_MODEL", "kimi-k2-turbo-preview")
        self._client = httpx.Client(timeout=timeout)

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.3,
    ) -> LLMResponse:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        r = self._client.post(
            f"{self.base_url}/chat/completions",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json=payload,
        )
        r.raise_for_status()
        data = r.json()
        msg = data["choices"][0]["message"]
        return LLMResponse(
            content=msg.get("content"),
            tool_calls=msg.get("tool_calls") or [],
            raw=data,
        )

    def close(self) -> None:
        self._client.close()
