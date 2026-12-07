from __future__ import annotations

from enum import Enum
from typing import Literal

from birdcode.tools.base import ToolCategory


DecisionEffect = Literal["allow", "deny", "ask"]


class PermissionMode(str, Enum):
    DEFAULT = "default"
    ACCEPT_EDITS = "acceptEdits"
    PLAN = "plan"
    BYPASS = "bypassPermissions"
    CUSTOM = "custom"
    DONT_ASK = "dontAsk"


def permission_mode_label(mode: PermissionMode | str) -> str:
    """Use one public name while retaining existing mode identifiers."""
    try:
        normalized = PermissionMode.BYPASS if mode == "bypass" else PermissionMode(mode)
    except ValueError:
        return str(mode)
    return {
        PermissionMode.DEFAULT: "Default",
        PermissionMode.ACCEPT_EDITS: "Accept Edits",
        PermissionMode.PLAN: "Plan",
        PermissionMode.DONT_ASK: "Auto",
        PermissionMode.BYPASS: "Full Access",
        PermissionMode.CUSTOM: "Custom",
    }[normalized]


_MODE_MATRIX: dict[PermissionMode, dict[ToolCategory, DecisionEffect]] = {
    PermissionMode.DEFAULT: {"read": "allow", "write": "ask", "command": "ask"},
    PermissionMode.ACCEPT_EDITS: {"read": "allow", "write": "allow", "command": "ask"},
    PermissionMode.PLAN: {"read": "allow", "write": "deny", "command": "deny"},
    PermissionMode.BYPASS: {"read": "allow", "write": "allow", "command": "allow"},
    PermissionMode.CUSTOM: {"read": "ask", "write": "ask", "command": "ask"},
    PermissionMode.DONT_ASK: {"read": "allow", "write": "allow", "command": "allow"},
}


def mode_decide(mode: PermissionMode, category: ToolCategory) -> DecisionEffect:
    return _MODE_MATRIX[mode][category]
