"""File operations. Bounded by size to protect the context window."""
from __future__ import annotations

from pathlib import Path

from ..registry import tool


MAX_READ_CHARS = 12000


@tool(
    "Read a text file. Output is truncated at 12000 characters.",
    path="absolute or relative path to the file",
)
def read_file(path: str) -> str:
    p = Path(path)
    if not p.exists():
        return f"[error] file not found: {path}"
    if not p.is_file():
        return f"[error] not a file: {path}"
    try:
        text = p.read_text(encoding="utf-8", errors="replace")
    except Exception as e:
        return f"[error] {type(e).__name__}: {e}"
    if len(text) > MAX_READ_CHARS:
        text = text[:MAX_READ_CHARS] + f"\n…[truncated, {len(text)} total chars]"
    return text


@tool(
    "Write text to a file. Creates parent directories. Overwrites existing files.",
    path="path to write to",
    content="full file contents",
)
def write_file(path: str, content: str) -> str:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")
    return f"[ok] wrote {len(content)} chars to {path}"


@tool(
    "List directory entries (non-recursive).",
    path="directory path",
)
def list_dir(path: str) -> str:
    p = Path(path)
    if not p.exists():
        return f"[error] not found: {path}"
    if not p.is_dir():
        return f"[error] not a directory: {path}"
    entries = sorted(p.iterdir())
    lines = []
    for e in entries:
        tag = "d" if e.is_dir() else "f"
        try:
            size = e.stat().st_size if e.is_file() else 0
            lines.append(f"{tag} {size:>10}  {e.name}")
        except OSError:
            lines.append(f"{tag} {'?':>10}  {e.name}")
    return "\n".join(lines) if lines else "(empty)"


TOOLS = [read_file, write_file, list_dir]
