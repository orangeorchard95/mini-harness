"""Built-in tools. Each module exports a list `TOOLS` of @tool-decorated functions."""
from .bash import TOOLS as BASH_TOOLS
from .file_ops import TOOLS as FILE_TOOLS
from .web_search import TOOLS as WEB_TOOLS

ALL_TOOLS = [*BASH_TOOLS, *FILE_TOOLS, *WEB_TOOLS]

__all__ = ["ALL_TOOLS", "BASH_TOOLS", "FILE_TOOLS", "WEB_TOOLS"]
