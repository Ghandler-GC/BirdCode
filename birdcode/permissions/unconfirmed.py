"""Side-effecting operations whose outcome is unknown.

A command that timed out, a call cancelled before its process exit was
confirmed, or a call a crash interrupted may or may not have taken effect.
Running it again could repeat the effect (a second deployment, a second
order), so the same operation is not run again without the user: the next
permission decision for it becomes an approval that cannot be made permanent.

An operation is identified by its tool and normalized arguments. For a single
static Shell command the words are compared as a set, so reordered options
(``git push --force origin x`` / ``git push origin x --force``) are the same
operation; this errs toward asking. The record lives in the session directory
and survives a restart.
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
from pathlib import Path
from typing import Any

from birdcode.path_security import secure_atomic_write_text, secure_read_text

log = logging.getLogger(__name__)

UNCONFIRMED_FILE_NAME = "unconfirmed-operations.json"
_MAX_ENTRIES = 200


def operation_key(tool: Any, arguments: dict[str, Any]) -> str | None:
    """A stable identity for a side-effecting call; None for calls without effects."""
    from birdcode.runtime.tool_journal import effect_kind

    if effect_kind(tool) is None:
        return None
    name = str(getattr(tool, "name", ""))
    if name == "Bash":
        command = str(arguments.get("command", ""))
        if _shell_is_read_only(tool, command):
            return None
        identity: Any = _shell_words(tool, command)
    else:
        identity = arguments
    payload = json.dumps([name, identity], sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _dialect(tool: Any) -> Any:
    from birdcode.shell_analysis import ShellDialect, default_shell_dialect

    return ShellDialect(getattr(tool, "dialect", None) or default_shell_dialect())


def _shell_is_read_only(tool: Any, command: str) -> bool:
    from birdcode.shell_analysis import ShellRisk, analyze_shell_command

    try:
        return analyze_shell_command(command, _dialect(tool)).risk is ShellRisk.READ_ONLY
    except Exception:  # noqa: BLE001 - an unparsable command is not read-only
        return False


def _shell_words(tool: Any, command: str) -> Any:
    from birdcode.shell_analysis import analyze_shell_command

    try:
        ast = analyze_shell_command(command, _dialect(tool)).ast
    except Exception:  # noqa: BLE001
        ast = None
    commands = getattr(ast, "commands", ()) if ast is not None else ()
    if len(commands) == 1 and not commands[0].dynamic and commands[0].argv:
        argv = list(commands[0].argv)
        return {"program": argv[0], "words": sorted(argv[1:])}
    return {"text": " ".join(command.split())}


class UnconfirmedOperations:
    """The session's operations whose last run ended with an unknown outcome."""

    def __init__(self, path: Path | None) -> None:
        self._path = path
        self._lock = threading.Lock()
        self._entries: dict[str, dict[str, Any]] = {}
        self._load()

    def contains(self, tool: Any, arguments: dict[str, Any]) -> bool:
        key = operation_key(tool, arguments)
        with self._lock:
            return key is not None and key in self._entries

    def idempotency_key(self, tool: Any, arguments: dict[str, Any]) -> str | None:
        """The key of the unconfirmed operation this call would repeat, if any.

        A repeat must carry the original key, otherwise a receiver that
        deduplicates by key sees two different operations and applies both.
        """
        key = operation_key(tool, arguments)
        if key is None:
            return None
        with self._lock:
            entry = self._entries.get(key)
        value = entry.get("idempotency_key") if entry is not None else None
        return value if isinstance(value, str) and value else None

    def record(
        self,
        tool: Any,
        arguments: dict[str, Any],
        outcome: str | None,
        idempotency_key: str | None = None,
    ) -> None:
        """Remember an unknown outcome; forget the operation once one is known.

        An operation that stays unknown across repeats keeps its first key.
        """
        key = operation_key(tool, arguments)
        if key is None:
            return
        with self._lock:
            if outcome == "unknown":
                previous = self._entries.get(key, {}).get("idempotency_key")
                entry: dict[str, Any] = {
                    "tool": str(getattr(tool, "name", "")),
                    "summary": _summary(arguments),
                    "recorded_at": time.time(),
                }
                original = previous if isinstance(previous, str) and previous else idempotency_key
                if original:
                    entry["idempotency_key"] = original
                self._entries[key] = entry
                while len(self._entries) > _MAX_ENTRIES:
                    self._entries.pop(next(iter(self._entries)))
            elif self._entries.pop(key, None) is None:
                return
            self._save()

    def _load(self) -> None:
        if self._path is None:
            return
        try:
            data = json.loads(secure_read_text(self._path, root=self._path.parent))
        except FileNotFoundError:
            return
        except (OSError, UnicodeError, ValueError):
            log.warning("Ignoring unreadable unconfirmed-operations file %s", self._path)
            return
        if isinstance(data, dict):
            self._entries = {
                str(key): value for key, value in data.items() if isinstance(value, dict)
            }

    def _save(self) -> None:
        if self._path is None:
            return
        try:
            secure_atomic_write_text(
                self._path,
                json.dumps(self._entries, ensure_ascii=False, indent=1),
                root=self._path.parent,
            )
        except OSError:
            log.warning("Could not save unconfirmed operations to %s", self._path, exc_info=True)


def _summary(arguments: dict[str, Any]) -> str:
    text = str(arguments.get("command") or arguments.get("file_path") or arguments)
    return text if len(text) <= 200 else text[:199] + "…"


UNCONFIRMED_REASON = (
    "上次执行这个操作时结果未确认（超时、被中断或进程崩溃），再次执行可能重复产生副作用。"
    "建议先查询实际状态（例如 git log、服务状态或目标文件），确认需要后再执行。"
    "重做会沿用上次的幂等键：按该键去重的接收方不会重复执行，其他工具和命令仍可能重复。"
)
