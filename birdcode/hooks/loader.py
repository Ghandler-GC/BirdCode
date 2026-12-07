from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import yaml

from birdcode.hooks.conditions import ConditionParseError, parse_condition
from birdcode.hooks.events import LifecycleEvent
from birdcode.hooks.models import Action, Hook, validate_command_hook
from birdcode.path_security import UnsafePathError, secure_read_bytes

_VALID_EVENTS = {e.value for e in LifecycleEvent}
_VALID_ACTION_TYPES = {"command", "prompt", "http"}

_REQUIRED_FIELDS: dict[str, list[str]] = {
    "command": ["command"],
    "prompt": ["message"],
    "http": ["url"],
}

MAX_HOOK_CONFIG_BYTES = 256 * 1024
_PROJECT_FIELDS = frozenset({"version", "hooks"})
_HOOK_FIELDS = frozenset(
    {"id", "event", "action", "if", "reject", "once", "async"}
)
_ACTION_FIELDS = frozenset(
    {"type", "command", "message", "url", "method", "body", "headers", "timeout"}
)


class HookConfigError(Exception):
    pass


def project_fingerprint(project_root: str | Path) -> str:
    """Return the stable identity used by persistent project Hook decisions."""
    root = Path(project_root).expanduser().resolve(strict=False)
    normalized = os.path.normcase(os.path.normpath(os.fspath(root)))
    return "sha256:" + hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _condition_payload(condition) -> dict | None:
    if condition is None:
        return None
    return {
        "logic": condition.logic,
        "conditions": [
            {
                "field": item.field,
                "operator": item.operator,
                "value": item.value,
            }
            for item in condition.conditions
        ],
    }


def hook_fingerprint(hook: Hook) -> str:
    """Hash the canonical semantic Hook, excluding runtime ``executed`` state."""
    payload = {
        "id": hook.id,
        "event": hook.event,
        "action": {
            "type": hook.action.type,
            "command": hook.action.command,
            "message": hook.action.message,
            "url": hook.action.url,
            "method": hook.action.method.upper(),
            "body": hook.action.body,
            "headers": dict(sorted(hook.action.headers.items())),
            "timeout": hook.action.timeout,
        },
        "condition": _condition_payload(hook.condition),
        "reject": hook.reject,
        "once": hook.once,
        "async": hook.async_exec,
    }
    canonical = json.dumps(
        payload, ensure_ascii=True, sort_keys=True, separators=(",", ":")
    )
    return "sha256:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _validate_project_hook_entries(raw_hooks: object) -> list[dict]:
    if not isinstance(raw_hooks, list):
        raise HookConfigError("hooks must be a list")
    seen: set[str] = set()
    validated: list[dict] = []
    for index, entry in enumerate(raw_hooks):
        if not isinstance(entry, dict):
            raise HookConfigError(f"hook #{index + 1}: must be a mapping")
        unknown = set(entry) - _HOOK_FIELDS
        if unknown:
            raise HookConfigError(
                f"hook #{index + 1}: unknown field(s): "
                f"{', '.join(sorted(str(field) for field in unknown))}"
            )
        hook_id = entry.get("id")
        if not isinstance(hook_id, str) or not hook_id.strip():
            raise HookConfigError(f"hook #{index + 1}: id must be a non-empty string")
        if hook_id in seen:
            raise HookConfigError(f"hook '{hook_id}': id must be unique")
        seen.add(hook_id)
        event = entry.get("event")
        if not isinstance(event, str) or not event:
            raise HookConfigError(f"hook '{hook_id}': event must be a non-empty string")
        for field_name in ("if",):
            if field_name in entry and not isinstance(entry[field_name], str):
                raise HookConfigError(
                    f"hook '{hook_id}': '{field_name}' must be a string"
                )
        for field_name in ("reject", "once", "async"):
            if field_name in entry and not isinstance(entry[field_name], bool):
                raise HookConfigError(
                    f"hook '{hook_id}': '{field_name}' must be a boolean"
                )
        action = entry.get("action")
        if not isinstance(action, dict):
            raise HookConfigError(f"hook '{hook_id}': action must be a mapping")
        unknown_action = set(action) - _ACTION_FIELDS
        if unknown_action:
            raise HookConfigError(
                f"hook '{hook_id}': unknown action field(s): "
                f"{', '.join(sorted(str(field) for field in unknown_action))}"
            )
        action_type = action.get("type")
        if not isinstance(action_type, str) or not action_type:
            raise HookConfigError(
                f"hook '{hook_id}': action.type must be a non-empty string"
            )
        for field_name in ("command", "message", "url", "method", "body"):
            if field_name in action and not isinstance(action[field_name], str):
                raise HookConfigError(
                    f"hook '{hook_id}': action.{field_name} must be a string"
                )
        if "headers" in action:
            headers = action["headers"]
            if not isinstance(headers, dict) or not all(
                isinstance(key, str) and isinstance(value, str)
                for key, value in headers.items()
            ):
                raise HookConfigError(
                    f"hook '{hook_id}': action.headers must map strings to strings"
                )
        if "timeout" in action:
            timeout = action["timeout"]
            if isinstance(timeout, bool) or not isinstance(timeout, int) or timeout <= 0:
                raise HookConfigError(
                    f"hook '{hook_id}': action.timeout must be a positive integer"
                )
        validated.append(entry)
    return validated


def load_project_hooks(project_root: str | Path) -> list[Hook]:
    """Load the sole project Hook document from ``.birdcode/hooks/hooks.yaml``.

    This entry point is intentionally stricter than the legacy in-memory
    ``load_hooks`` helper: project files require explicit stable IDs and an
    exact top-level schema.
    """
    root = Path(project_root).expanduser().resolve(strict=False)
    path = root / ".birdcode" / "hooks" / "hooks.yaml"

    if not os.path.lexists(path):
        return []
    try:
        data = secure_read_bytes(path, root=root, max_bytes=MAX_HOOK_CONFIG_BYTES)
    except (OSError, UnicodeError) as exc:
        if "exceeds" in str(exc):
            message = "is too large"
        elif isinstance(exc, UnsafePathError):
            message = "project path contains a link"
        else:
            message = "cannot be read"
        raise HookConfigError(f"Hook config {message}: {path}") from exc
    try:
        raw = yaml.safe_load(data.decode("utf-8"))
    except (UnicodeError, yaml.YAMLError) as exc:
        raise HookConfigError(f"Cannot parse Hook config: {path}") from exc
    if not isinstance(raw, dict):
        raise HookConfigError("Hook config must be a mapping")
    unknown = set(raw) - _PROJECT_FIELDS
    if unknown:
        raise HookConfigError(
            "Hook config has unknown top-level field(s): "
            f"{', '.join(sorted(str(field) for field in unknown))}"
        )
    version = raw.get("version")
    if isinstance(version, bool) or not isinstance(version, int) or version != 1:
        raise HookConfigError("Hook config version must be 1")
    entries = _validate_project_hook_entries(raw.get("hooks"))
    return load_hooks(entries)


def _identify(entry: dict, index: int) -> str:
    hook_id = entry.get("id", "")
    return f"hook '{hook_id}'" if hook_id else f"hook #{index + 1}"


def load_hooks(raw_hooks: list[dict] | None) -> list[Hook]:
    if not raw_hooks:
        return []

    hooks: list[Hook] = []
    for i, entry in enumerate(raw_hooks):
        label = _identify(entry, i)

        if not isinstance(entry, dict):
            raise HookConfigError(f"{label}: must be a mapping")

        event = entry.get("event")
        if not event:
            raise HookConfigError(f"{label}: missing 'event' field")
        if event not in _VALID_EVENTS:
            raise HookConfigError(
                f"{label}: invalid event '{event}', "
                f"must be one of: {', '.join(sorted(_VALID_EVENTS))}"
            )

        raw_action = entry.get("action")
        if not isinstance(raw_action, dict):
            raise HookConfigError(f"{label}: missing or invalid 'action' field")

        action_type = raw_action.get("type")
        if action_type not in _VALID_ACTION_TYPES:
            raise HookConfigError(
                f"{label}: invalid action type '{action_type}', "
                f"must be one of: {', '.join(sorted(_VALID_ACTION_TYPES))}"
            )

        required = _REQUIRED_FIELDS[action_type]
        for field_name in required:
            if not raw_action.get(field_name):
                raise HookConfigError(
                    f"{label}: action type '{action_type}' requires "
                    f"'{field_name}' field"
                )

        reject = bool(entry.get("reject", False))
        if action_type == "command":
            try:
                validate_command_hook(raw_action["command"])
            except ValueError as exc:
                raise HookConfigError(f"{label}: {exc}") from exc
        if reject and event not in ("pre_tool_use", "turn_end"):
            raise HookConfigError(
                f"{label}: 'reject' can only be used with 'pre_tool_use' or 'turn_end' events"
            )

        async_exec = bool(entry.get("async", False))
        if async_exec and event == "pre_tool_use":
            raise HookConfigError(
                f"{label}: 'async' cannot be used with 'pre_tool_use' event"
            )

        condition = None
        raw_if = entry.get("if")
        if raw_if:
            try:
                condition = parse_condition(str(raw_if))
            except ConditionParseError as e:
                raise HookConfigError(f"{label}: condition error: {e}") from e

        hook_id = entry.get("id", f"{event}_{i}")

        timeout = raw_action.get("timeout", 30)
        if not isinstance(timeout, int) or timeout <= 0:
            raise HookConfigError(f"{label}: timeout must be a positive integer")

        action = Action(
            type=action_type,
            command=raw_action.get("command", ""),
            message=raw_action.get("message", ""),
            url=raw_action.get("url", ""),
            method=raw_action.get("method", "POST"),
            body=raw_action.get("body", ""),
            headers=raw_action.get("headers", {}),
            timeout=timeout,
        )

        hooks.append(
            Hook(
                id=hook_id,
                event=event,
                action=action,
                condition=condition,
                reject=reject,
                once=bool(entry.get("once", False)),
                async_exec=async_exec,
            )
        )

    return hooks
