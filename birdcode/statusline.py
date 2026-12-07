"""Live statusline values and its line-terminal picker."""

from __future__ import annotations

import os  # noqa: F401 - tests and integrations patch os.replace for failure injection
import hashlib
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from birdcode.permissions.modes import permission_mode_label

from birdcode.path_security import (
    absolute_path,
    secure_atomic_write_text,
    secure_read_bytes,
)
from birdcode.locking import state_file_lock

DEFAULT_STATUS_ITEMS = [
    "model", "current-dir", "context-used", "permission-mode", "goal"
]
ALL_STATUS_ITEMS = [
    "model", "current-dir", "context-used", "permission-mode", "goal", "run-state", "permissions", "approval-mode"
]
VALID_STATUS_ITEMS = frozenset(ALL_STATUS_ITEMS)


@dataclass
class StatusLineConfig:
    items: list[str] = field(default_factory=lambda: list(DEFAULT_STATUS_ITEMS))
    warnings: list[str] = field(default_factory=list)
    source_version: str | None = field(default=None, repr=False, compare=False)
    source_observed: bool = field(default=False, repr=False, compare=False)


def _clean_items(value: Any) -> tuple[list[str], list[str]]:
    if not isinstance(value, list):
        return list(DEFAULT_STATUS_ITEMS), ["items must be a list; using defaults"]
    result: list[str] = []
    warnings: list[str] = []
    for item in value:
        if not isinstance(item, str) or item not in VALID_STATUS_ITEMS:
            warnings.append(f"unknown status item: {item!r}")
        elif item in result:
            warnings.append(f"duplicate status item: {item}")
        else:
            result.append(item)
    if any("unknown" in warning for warning in warnings) and any(
        "duplicate" in warning for warning in warnings
    ):
        warnings.append("unknown and duplicate status items were ignored")
    return result, warnings


def _config_path(path: str | Path | None) -> Path:
    return Path(path or (Path.home() / ".birdcode" / "statusline.yaml"))


def _config_root(path: str | Path | None, config_path: Path) -> Path:
    return absolute_path(Path.home()) if path is None else absolute_path(config_path.parent)


def load_statusline_config(path: str | Path | None = None) -> StatusLineConfig:
    config_path = absolute_path(_config_path(path))
    try:
        data = secure_read_bytes(config_path, root=_config_root(path, config_path))
        version = hashlib.sha256(data).hexdigest()
        raw = yaml.safe_load(data.decode("utf-8"))
    except FileNotFoundError:
        return StatusLineConfig(source_observed=True)
    except PermissionError:
        return StatusLineConfig(warnings=["statusline config unreadable; using defaults"])
    except (OSError, UnicodeError) as exc:
        return StatusLineConfig(warnings=[f"statusline config unreadable: {exc}"])
    except yaml.YAMLError as exc:
        return StatusLineConfig(warnings=[f"statusline config damaged: {exc}"])
    if not isinstance(raw, dict) or "items" not in raw:
        return StatusLineConfig(warnings=["statusline config damaged; using defaults"])
    items, warnings = _clean_items(raw["items"])
    return StatusLineConfig(items=items, warnings=warnings, source_version=version, source_observed=True)


def save_statusline_config(path: str | Path | None, config: StatusLineConfig) -> None:
    config_path = absolute_path(_config_path(path))
    root = _config_root(path, config_path)
    with state_file_lock(config_path):
        try:
            data = secure_read_bytes(config_path, root=root)
        except FileNotFoundError:
            data = None
        version = hashlib.sha256(data).hexdigest() if data is not None else None
        if version != config.source_version or (data is not None and not config.source_observed):
            raise ValueError("状态栏配置已变化，请重新打开后再修改")
        raw = yaml.safe_load(data.decode("utf-8")) if data is not None else {}
        raw = raw if isinstance(raw, dict) else {}
        raw["items"] = list(config.items)
        secure_atomic_write_text(config_path, yaml.safe_dump(raw, sort_keys=False), root=root)


@dataclass(frozen=True)
class StatusLinePickerRow:
    key: str
    enabled: bool


@dataclass(frozen=True)
class StatusLinePickerSnapshot:
    rows: tuple[StatusLinePickerRow, ...]
    selected_key: str
    preview: str
    open: bool


class StatusLinePicker:
    """A single-application, single-key statusline editor."""

    def __init__(self, path: str | Path | None = None, items: list[str] | None = None):
        self.path = _config_path(path)
        config = load_statusline_config(self.path)
        self._source_version = config.source_version
        self._source_observed = config.source_observed
        if items is not None:
            config.items = items
        enabled = set(config.items)
        self._order = list(config.items)
        self._order.extend(item for item in ALL_STATUS_ITEMS if item not in self._order)
        self._enabled = enabled
        self.cursor = 0
        self.open = True
        self.error: str | None = None

    def _preview(self) -> str:
        return " · ".join(item for item in self._order if item in self._enabled)

    def snapshot(self) -> StatusLinePickerSnapshot:
        rows = tuple(StatusLinePickerRow(item, item in self._enabled) for item in self._order)
        return StatusLinePickerSnapshot(rows, self._order[self.cursor], self._preview(), self.open)

    def preview(self) -> str:
        return self.snapshot().preview

    def enabled_items(self) -> list[str]:
        return [item for item in self._order if item in self._enabled]

    def handle_key(self, key: str) -> bool:
        if not self.open:
            return False
        if key in {"up", "down"}:
            delta = -1 if key == "up" else 1
            self.cursor = max(0, min(len(self._order) - 1, self.cursor + delta))
            return True
        if key == "space":
            key_name = self._order[self.cursor]
            if key_name in self._enabled:
                self._enabled.remove(key_name)
            else:
                self._enabled.add(key_name)
            return True
        if key in {"left", "right"}:
            delta = -1 if key == "left" else 1
            target = self.cursor + delta
            if 0 <= target < len(self._order):
                self._order[self.cursor], self._order[target] = self._order[target], self._order[self.cursor]
                self.cursor = target
            return True
        if key in {"escape", "esc"}:
            self.open = False
            return False
        if key in {"enter", "return"}:
            try:
                save_statusline_config(
                    self.path,
                    StatusLineConfig(
                        [item for item in self._order if item in self._enabled],
                        source_version=self._source_version,
                        source_observed=self._source_observed,
                    ),
                )
            except (OSError, ValueError) as exc:
                self.error = str(exc)
                return False
            self.open = False
            return True
        return True


StatusLineConfigSession = StatusLinePicker


def _truncate(value: str, width: int) -> str:
    if width <= 0:
        return ""
    from prompt_toolkit.utils import get_cwidth

    if get_cwidth(value) <= width:
        return value

    clusters: list[str] = []
    for char in value:
        if clusters and (
            unicodedata.combining(char)
            or char == "\u200d"
            or clusters[-1].endswith("\u200d")
        ):
            clusters[-1] += char
        else:
            clusters.append(char)
    ellipsis = "…"
    result = ""
    for cluster in clusters:
        if get_cwidth(result + cluster + ellipsis) > width:
            break
        result += cluster
    return result + ellipsis if get_cwidth(ellipsis) <= width else ""


def _compact_directory(value: str) -> str:
    path = Path(value)
    name = path.name or value
    return f"~/…/{name}" if value and value != name else value


class StatusLine:
    def __init__(
        self, *, model: str = "", current_dir: str = "", conversation: Any = None,
        context_window: int = 0, run_state: str = "Ready", permissions: str = "Workspace",
        approval_mode: str = "Ask for approval", items: list[str] | None = None,
        agent: Any = None, cumulative_input_tokens: int = 0, cumulative_output_tokens: int = 0,
    ) -> None:
        self.items = list(items) if items is not None else list(DEFAULT_STATUS_ITEMS)
        self.model, self.current_dir = model, current_dir
        self.conversation, self.context_window = conversation, context_window
        self.run_state, self.permissions, self.approval_mode = run_state, permissions, approval_mode
        self.agent = agent

    def _runtime_values(self) -> dict[str, str]:
        agent = self.agent
        current_dir = str(getattr(agent, "work_dir", self.current_dir)) if agent else self.current_dir
        permissions, approval = self.permissions, self.approval_mode
        mode = "default"
        if agent is not None:
            mode = getattr(getattr(agent, "permission_mode", None), "value", "default")
            approval = permission_mode_label(mode)
            manager = getattr(getattr(agent, "permission_checker", None), "sandbox_manager", None)
            if manager is None:
                permissions = ""
            else:
                try:
                    policy = manager.policy_for(mode, workspace_root=current_dir)
                    policy_mode = getattr(policy, "mode", None)
                    permissions = (
                        getattr(policy_mode, "value", policy_mode) or "Workspace"
                        if manager.status.enforced
                        else ""
                    )
                except (AttributeError, RuntimeError, ValueError):
                    permissions = ""
            if permissions == "full-access":
                permissions = permission_mode_label("bypassPermissions")
        current = self.conversation.current_tokens() if self.conversation is not None else 0
        home = str(Path.home())
        if current_dir == home:
            current_dir = "~"
        elif current_dir.startswith(home + "/") or current_dir.startswith(home + "\\"):
            current_dir = "~" + current_dir[len(home):]
        percent = int(current / self.context_window * 100) if self.context_window else 0
        percent = max(0, min(100, percent))
        goal = getattr(getattr(agent, "goal_store", None), "state", None)
        from birdcode.runtime.goal import LABELS
        goal_text = f"目标 {LABELS.get(goal.status, goal.status)}" if goal is not None else ""
        return {
            "model": self.model, "current-dir": current_dir,
            "context-used": f"Context {percent}% used", "run-state": self.run_state,
            "permissions": permissions, "approval-mode": approval,
            "permission-mode": permission_mode_label(mode),
            "goal": goal_text,
        }

    def render(self, width: int | None = None) -> str:
        values = self._runtime_values()
        items = list(self.items)
        mode_item = next((item for item in items if item in {"permission-mode", "approval-mode"} and values.get(item)), None)
        if mode_item is not None:
            items = [item for item in items if item == mode_item or item not in {"permission-mode", "approval-mode", "permissions"} or values.get(item) != values[mode_item]]
        selected = [values[item] for item in items if values.get(item)]
        rendered = " · ".join(selected)
        from prompt_toolkit.utils import get_cwidth

        if width is None or get_cwidth(rendered) <= width:
            return rendered

        compact = dict(values)
        compact["current-dir"] = _compact_directory(compact["current-dir"])
        compact_rendered = " · ".join(compact[item] for item in items if compact.get(item))
        if get_cwidth(compact_rendered) <= width:
            return compact_rendered

        narrow = dict(compact)
        narrow["context-used"] = (
            narrow["context-used"].replace("Context ", "Ctx ").replace(" used", "")
        )
        narrow["approval-mode"] = {
            "Ask for approval": "Ask approval",
            "Accept edits": "Accept edits",
            "No approval": "No approval",
            "Plan mode": "Plan mode",
            "Don't ask": "Don't ask",
        }.get(narrow["approval-mode"], narrow["approval-mode"])
        narrow["permissions"] = {
            "workspace-write": "Workspace",
            "read-only": "Read-only",
            "full-access": "Full Access",
        }.get(narrow["permissions"], narrow["permissions"])

        narrow_rendered = " · ".join(
            narrow[item] for item in items if narrow.get(item)
        )
        if get_cwidth(narrow_rendered) <= width:
            return narrow_rendered

        priority = [
            "permission-mode", "permissions", "approval-mode", "run-state", "context-used", "model", "current-dir"
        ]
        chosen: list[str] = []
        for item in priority:
            if item not in items or not narrow[item]:
                continue
            candidate = chosen + [item]
            candidate_rendered = " · ".join(
                narrow[key] for key in items if key in candidate
            )
            if get_cwidth(candidate_rendered) <= width:
                chosen.append(item)

        return " · ".join(narrow[item] for item in items if item in chosen)
