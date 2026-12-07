"""Provider-native deferred tool loading.

Official Anthropic and OpenAI Responses endpoints can search deferred tools
server-side: every tool is declared up front with ``defer_loading`` and the
provider expands matches inline, so the request prefix never changes when a
tool is discovered. Other endpoints keep BirdCode's client-side ToolSearch.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any
from urllib.parse import urlparse

if TYPE_CHECKING:
    from birdcode.tools import ToolRegistry

ANTHROPIC_TOOL_SEARCH: dict[str, Any] = {
    "type": "tool_search_tool_bm25_20251119",
    "name": "tool_search_tool_bm25",
}
OPENAI_TOOL_SEARCH: dict[str, Any] = {"type": "tool_search"}

_ANTHROPIC_HOST = "api.anthropic.com"
_OPENAI_HOST = "api.openai.com"
# Claude 4.5 and later support tool search; Opus 4.1 and earlier do not.
_CLAUDE_TIER = re.compile(
    r"^claude-(?:opus|sonnet|haiku)-(\d+)(?:-(\d{1,2}))?(?:-\d{8})?$"
)
_GPT = re.compile(r"^gpt-(\d+)(?:\.(\d+))?(?:-|$)")


def _claude_supports_tool_search(model: str) -> bool:
    if model.startswith(("claude-fable-", "claude-mythos-")):
        return True
    match = _CLAUDE_TIER.match(model)
    if match is None:
        return False
    major, minor = int(match.group(1)), int(match.group(2) or 0)
    return (major, minor) >= (4, 5)


def _gpt_supports_tool_search(model: str) -> bool:
    match = _GPT.match(model)
    if match is None:
        return False
    major, minor = int(match.group(1)), int(match.group(2) or 0)
    return (major, minor) >= (5, 4)


def _is_host(url: Any, host: str) -> bool:
    return urlparse(str(url or "")).hostname == host


def native_tool_search_tool(model: Any) -> dict[str, Any] | None:
    """Return the server-side search tool for ``model``, or None to fall back."""

    from langchain_anthropic import ChatAnthropic
    from langchain_openai import ChatOpenAI

    if isinstance(model, ChatAnthropic):
        if _is_host(model.anthropic_api_url, _ANTHROPIC_HOST) and (
            _claude_supports_tool_search(str(model.model))
        ):
            return dict(ANTHROPIC_TOOL_SEARCH)
        return None
    if isinstance(model, ChatOpenAI):
        base_url = model.openai_api_base
        official = base_url is None or _is_host(base_url, _OPENAI_HOST)
        if (
            model.use_responses_api
            and official
            and _gpt_supports_tool_search(str(model.model_name))
        ):
            return dict(OPENAI_TOOL_SEARCH)
    return None


def deferred_tools_prompt(registry: ToolRegistry, *, native: bool) -> str:
    """List every deferred tool; the text must not change as tools are loaded."""

    names = registry.all_deferred_tool_names()
    if not names:
        return ""
    if native:
        header = (
            "These tools are available but not loaded. Use the tool search "
            "tool to load one before calling it:"
        )
    else:
        header = "Deferred tools are available through ToolSearch:"
    return header + "\n" + "\n".join(names)
