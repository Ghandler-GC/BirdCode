"""Provider model capability helpers shared by all runtime adapters."""

from __future__ import annotations

import re
from typing import Any


class AnthropicThinkingConfigurationError(ValueError):
    """Raised when enabled thinking cannot fit within the output budget."""


_ANTHROPIC_MODEL_VERSION = re.compile(
    r"^claude-(?P<family>opus|sonnet)-(?P<major>\d+)"
    r"(?:-(?P<minor>\d+))?(?:-|$)"
)


def _supports_adaptive_thinking(model: str) -> bool:
    match = _ANTHROPIC_MODEL_VERSION.match(model.lower())
    if match is None:
        return False
    major = int(match.group("major"))
    if major >= 5:
        return True
    minor_text = match.group("minor")
    if major != 4 or minor_text is None:
        return False
    # Snapshot dates are numeric too, so only short minor versions identify
    # the 4.6+ generation.
    minor = int(minor_text)
    return 6 <= minor < 100


def anthropic_thinking_config(
    model: str,
    *,
    enabled: bool,
    max_output_tokens: int,
) -> dict[str, Any] | None:
    """Return one consistent Anthropic thinking payload for every runtime."""

    if not enabled:
        return None
    if _supports_adaptive_thinking(model):
        return {"type": "adaptive"}
    if max_output_tokens <= 1024:
        raise AnthropicThinkingConfigurationError(
            "Anthropic max_output_tokens must be greater than 1024 when "
            "thinking is enabled for a model without adaptive thinking."
        )
    return {"type": "enabled", "budget_tokens": max_output_tokens - 1}


__all__ = ["AnthropicThinkingConfigurationError", "anthropic_thinking_config"]
