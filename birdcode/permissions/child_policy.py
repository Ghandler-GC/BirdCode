"""Derive child-agent permissions without widening the parent's mode."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from birdcode.permissions.modes import PermissionMode, mode_decide
from birdcode.shell_analysis import ShellDialect


class ShellDialectCarrier(Protocol):
    shell_dialect: ShellDialect


@dataclass(frozen=True)
class ChildPermissionSettings:
    mode: PermissionMode
    shell_dialect: ShellDialect | None


_EFFECT_WIDTH = {"deny": 0, "ask": 1, "allow": 2}


def permission_mode_widens(parent: PermissionMode, requested: PermissionMode) -> bool:
    if requested is PermissionMode.BYPASS and parent is not PermissionMode.BYPASS:
        return True
    return any(
        _EFFECT_WIDTH[mode_decide(requested, category)]
        > _EFFECT_WIDTH[mode_decide(parent, category)]
        for category in ("read", "write", "command")
    )


def derive_child_permission_settings(
    parent_mode: PermissionMode,
    parent_checker: ShellDialectCarrier | None,
    requested_mode: PermissionMode,
) -> ChildPermissionSettings:
    mode = parent_mode if permission_mode_widens(parent_mode, requested_mode) else requested_mode
    dialect = parent_checker.shell_dialect if parent_checker is not None else None
    return ChildPermissionSettings(mode=mode, shell_dialect=dialect)
