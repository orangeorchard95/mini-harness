"""Web search via Brave Search API.

Requires BRAVE_API_KEY. If not set, the tool returns a friendly error so the
loop can still run with shell/file tools only.
"""
from __future__ import annotations

import json
import os

import httpx

from ..registry import tool


BRAVE_ENDPOINT = "https://api.search.brave.com/res/v1/web/search"


@tool(
    "Search the web. Returns top results with title, url, and snippet. "
    "Requires the BRAVE_API_KEY environment variable.",
    query="search query string",
    count="number of results to return (1-10, default 5)",
)
def web_search(query: str, count: int = 5) -> str:
    api_key = os.environ.get("BRAVE_API_KEY")
    if not api_key:
        return "[error] BRAVE_API_KEY not set — web_search disabled"

    count = max(1, min(int(count), 10))
    try:
        r = httpx.get(
            BRAVE_ENDPOINT,
            params={"q": query, "count": count},
            headers={
                "Accept": "application/json",
                "X-Subscription-Token": api_key,
            },
            timeout=15.0,
        )
        r.raise_for_status()
    except httpx.HTTPError as e:
        return f"[error] brave search failed: {e}"

    data = r.json()
    results = (data.get("web") or {}).get("results") or []
    if not results:
        return "(no results)"

    out = []
    for i, item in enumerate(results[:count], 1):
        title = item.get("title", "")
        url = item.get("url", "")
        snippet = item.get("description", "")
        out.append(f"[{i}] {title}\n    {url}\n    {snippet}")
    return "\n\n".join(out)


TOOLS = [web_search]
