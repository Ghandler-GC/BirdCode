"""Evidence of what one user turn changed and how the change was checked.

The model decides what to do and writes the reply, but it does not decide
whether its work was verified. This module keeps a per-turn record built only
from tool results the runtime itself executed:

- **changes**: files written by WriteFile/EditFile, plus files a Git snapshot
  shows changed after other side-effecting tools (Shell commands, subagents);
- **checks**: Shell commands that run tests, linters, type checkers or builds,
  with their exit code and whether they ran after the last change. An exit code
  that another command can produce (``pytest | tail``, ``pytest || true``) is
  recorded as masked and proves nothing (see :mod:`birdcode.check_commands`);
- **problems**: failed, refused or unconfirmed tool calls.

From these it derives one status. A passing check proves only that the check
passed, not that the feature is correct, and the rendered text says exactly
that much.
"""

from __future__ import annotations

import asyncio
import contextvars
import logging
import os
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from birdcode.check_commands import CHECK_MASKED, DEFAULT_VERIFY_PATTERN, check_outcome
from birdcode.shell_analysis import ShellDialect, default_shell_dialect
from birdcode.trace_analysis import DOC_SUFFIXES, FILE_WRITE_TOOLS

log = logging.getLogger(__name__)

COMPLETION_CHECK_MODES = ("off", "annotate", "require")

NO_CHANGE = "no_change"
VERIFIED = "verified"
UNVERIFIED = "unverified"
FAILED = "failed"
UNKNOWN = "unknown"
# Statuses that should not be reported as done without saying so.
UNSETTLED_STATUSES = frozenset({UNVERIFIED, FAILED, UNKNOWN})

# Tools that never change files; no Git snapshot is taken after them.
_READ_ONLY_TOOLS = frozenset({
    "ReadFile", "Glob", "Grep", "TodoWrite", "TaskList", "TaskGet",
    "MemoryRead", "AskUserQuestion", "LoadSkill", "ExitPlanMode", "GoalGet", "GoalUpdate",
})
_SHELL_TOOLS = frozenset({"Bash"})
# Reports the exit code of a Bash command that kept running after its yield.
_PROCESS_OUTPUT_TOOL = "ProcessOutput"
# CheckRun.outcome and ToolResult.outcome of a command still running.
CHECK_RUNNING = "running"
# A Git snapshot slower than this stops snapshots for the rest of the turn.
GIT_SNAPSHOT_BUDGET_S = 1.0

STATUS_LABELS = {
    NO_CHANGE: "无代码改动",
    VERIFIED: "改动后的检查通过",
    UNVERIFIED: "改动后没有运行检查",
    FAILED: "改动后的检查没有通过",
    UNKNOWN: "有检查或操作的结果未确认",
}

# The recorder of the turn the current task belongs to. Tools that report work
# as done (TaskUpdate) read it; an agent sets it when its turn starts.
current_turn_evidence: contextvars.ContextVar[TurnEvidenceRecorder | None] = (
    contextvars.ContextVar("birdcode_turn_evidence", default=None)
)


@dataclass(frozen=True)
class CheckRun:
    command: str
    # "ok", "failed", "unknown" (timed out or interrupted), "masked" (the exit
    # code belongs to a pipe or a following command, not to the check) or
    # "running" (still running in the background after its yield).
    outcome: str
    exit_code: int | None = None

    def describe(self) -> str:
        command = _short(self.command)
        if self.outcome == "unknown":
            return f"`{command}` → 结果未确认（超时或被中断）"
        if self.outcome == CHECK_RUNNING:
            return f"`{command}` → 仍在后台运行，结果未确认"
        if self.outcome == CHECK_MASKED:
            return (
                f"`{command}` → 退出码 {self.exit_code}，但管道或后续命令掩盖了检查本身的退出码，"
                "结果未确认"
            )
        return f"`{command}` → 退出码 {self.exit_code}"


@dataclass(frozen=True)
class TurnEvidence:
    status: str
    changed_files: tuple[str, ...] = ()
    # Files a Git snapshot showed changed that no write tool reported.
    other_changed_files: tuple[str, ...] = ()
    # The latest run of each check command after the last change.
    checks: tuple[CheckRun, ...] = ()
    problems: tuple[str, ...] = ()

    @property
    def settled(self) -> bool:
        return self.status not in UNSETTLED_STATUSES

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "changed_files": list(self.changed_files),
            "other_changed_files": list(self.other_changed_files),
            "checks": [
                {"command": c.command, "outcome": c.outcome, "exit_code": c.exit_code}
                for c in self.checks
            ],
            "problems": list(self.problems),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TurnEvidence:
        checks = tuple(
            CheckRun(
                command=str(item.get("command", "")),
                outcome=str(item.get("outcome", "unknown")),
                exit_code=item.get("exit_code") if isinstance(item.get("exit_code"), int) else None,
            )
            for item in data.get("checks", [])
            if isinstance(item, Mapping)
        )
        return cls(
            status=str(data.get("status", UNKNOWN)),
            changed_files=tuple(str(p) for p in data.get("changed_files", [])),
            other_changed_files=tuple(str(p) for p in data.get("other_changed_files", [])),
            checks=checks,
            problems=tuple(str(p) for p in data.get("problems", [])),
        )

    def summary(self) -> str:
        """One line for task boards and acceptance notes."""
        label = STATUS_LABELS.get(self.status, self.status)
        if self.status == NO_CHANGE:
            return label
        details = "；".join(check.describe() for check in self.checks)
        return f"{label}" + (f"（{details}）" if details else "")

    def render(self) -> str:
        """The user-facing footer; empty for a turn that changed nothing."""
        if self.status == NO_CHANGE and not self.problems:
            return ""
        lines = ["── 本轮证据（由 BirdCode 根据工具执行记录生成）──"]
        if self.changed_files:
            lines.append("改动：" + _file_list(self.changed_files))
        if self.other_changed_files:
            lines.append(
                "工作区另有文件变化（来自命令、子 Agent 或其他进程）："
                + _file_list(self.other_changed_files)
            )
        if self.checks:
            lines.append("检查（最后一次改动之后）：" + "；".join(c.describe() for c in self.checks))
        mark = "" if self.status in (VERIFIED, NO_CHANGE) else "⚠ "
        conclusion = STATUS_LABELS.get(self.status, self.status)
        if self.status == VERIFIED:
            conclusion += "（只说明这些检查通过，不代表全部功能正确）"
        lines.append(f"{mark}结论：{conclusion}")
        for problem in self.problems:
            lines.append(f"⚠ {problem}")
        return "\n".join(lines)

    def continuation_prompt(self) -> str:
        """What the model is told when the turn may not end unverified."""
        files = ", ".join((self.changed_files + self.other_changed_files)[:10]) or "files"
        if self.status == FAILED:
            failing = [c for c in self.checks if c.outcome == "failed"]
            reason = "; ".join(
                f"`{_short(c.command)}` exited with code {c.exit_code}" for c in failing
            )
            reason = f"The latest check after the change failed: {reason}."
        elif self.status == UNKNOWN and any(c.outcome == CHECK_RUNNING for c in self.checks):
            running = "; ".join(
                f"`{_short(c.command)}`" for c in self.checks if c.outcome == CHECK_RUNNING
            )
            reason = (
                f"A check after the change is still running in the background: {running}. "
                "Wait for its exit code with ProcessOutput (wait_seconds) before deciding."
            )
        elif self.status == UNKNOWN and any(c.outcome == CHECK_MASKED for c in self.checks):
            masked = "; ".join(
                f"`{_short(c.command)}`" for c in self.checks if c.outcome == CHECK_MASKED
            )
            reason = (
                f"A check ran after the change, but a pipe or a following command hides "
                f"its exit code, so it proves nothing: {masked}. Run the check so that its "
                "own exit code decides the result: drop the pipe, `|| true` or the trailing "
                "command, or start the command with `set -o pipefail;`."
            )
        elif self.status == UNKNOWN:
            reason = (
                "The result of a check or an operation after the change is unconfirmed "
                "(it timed out or was interrupted)."
            )
        else:
            reason = (
                "No check (tests, linter, type checker or build) ran after the last change."
            )
        return (
            "[BirdCode completion check] This turn changed: "
            f"{files}. {reason} Run the relevant checks now. If you cannot verify the "
            "change, say plainly in your reply what was not verified and why. Do not "
            "say the change works or that tests pass without a passing check."
        )


@dataclass
class _Step:
    kind: str  # "change" or "check"
    path: str = ""
    other: bool = False
    check: CheckRun | None = None


@dataclass
class TurnEvidenceRecorder:
    """Collects one turn's evidence from the tool calls the runtime executed."""

    workspace: Path
    verify_pattern: str = DEFAULT_VERIFY_PATTERN
    use_git: bool = True
    # The dialect the Shell tool runs commands in; it decides how a command's
    # exit code relates to the checks inside it.
    shell_dialect: ShellDialect = field(default_factory=default_shell_dialect)
    # The Bash command behind a managed task ID, for ProcessOutput results.
    process_commands: Callable[[str], str | None] | None = None
    _steps: list[_Step] = field(default_factory=list)
    _problems: list[str] = field(default_factory=list)
    _unknown_writes: list[str] = field(default_factory=list)
    _calls: dict[str, tuple[str, dict[str, Any]]] = field(default_factory=dict)
    _git_root: Path | None = None
    _git_state: dict[str, tuple[str, int, int]] | None = None
    # Paths write tools changed since the last snapshot; not reported twice.
    _written_since_snapshot: set[str] = field(default_factory=set)

    async def start(self) -> None:
        if self.use_git:
            self._git_state = await self._timed_snapshot()

    def inherit_unverified_changes(self, paths: list[str]) -> None:
        """A persistent goal may verify a previous round's changes this round."""
        self._steps.extend(_Step("change", path=path, other=True) for path in paths)

    async def _timed_snapshot(self) -> dict[str, tuple[str, int, int]] | None:
        started = time.monotonic()
        state = await _git_snapshot(self.workspace)
        if time.monotonic() - started > GIT_SNAPSHOT_BUDGET_S:
            self._git_state = None
            self._problems.append("工作区太大，Git 快照太慢，本轮由命令或子 Agent 造成的文件改动未统计")
            return None
        return state

    def _process_command(self, process_id: Any) -> str | None:
        if self.process_commands is None or not isinstance(process_id, str):
            return None
        try:
            return self.process_commands(process_id)
        except Exception:  # noqa: BLE001 - evidence is best effort
            return None

    def record_call(self, tool_id: str, tool_name: str, arguments: Mapping[str, Any]) -> None:
        self._calls[tool_id] = (tool_name, dict(arguments))

    def record_recovered_unknown(self, tool_name: str) -> None:
        """A call from an interrupted turn whose outcome is unknown."""
        self._problems.append(f"{tool_name} 在中断前的执行结果未知")
        if tool_name in FILE_WRITE_TOOLS:
            self._unknown_writes.append(tool_name)

    async def record_result(
        self,
        tool_id: str,
        tool_name: str,
        *,
        is_error: bool,
        executed: bool = True,
        exit_code: int | None = None,
        outcome: str | None = None,
    ) -> None:
        name, arguments = self._calls.get(tool_id, (tool_name, {}))
        name = name or tool_name
        if name == _PROCESS_OUTPUT_TOOL and executed:
            command = self._process_command(arguments.get("process_id"))
            if command is None:
                return
            # The result of the Bash command that kept running in the background.
            name, arguments = "Bash", {"command": command}
        if not executed:
            self._problems.append(f"{name} 没有执行（被拒绝或未运行）")
            return
        if name in FILE_WRITE_TOOLS:
            path = self._display(str(arguments.get("file_path", "")))
            if outcome == "unknown":
                self._unknown_writes.append(path or name)
                self._problems.append(f"{name} {path} 的结果未确认")
            elif is_error:
                self._problems.append(f"{name} {path} 失败")
            elif path:
                self._steps.append(_Step("change", path=path))
                self._written_since_snapshot.add(path)
            return
        command = arguments.get("command")
        if name in _SHELL_TOOLS and isinstance(command, str):
            # What a successful run would prove; None when it is not a check.
            proven = check_outcome(
                command,
                exit_code if exit_code is not None else (1 if is_error else 0),
                verify_pattern=self.verify_pattern,
                dialect=self.shell_dialect,
            )
        else:
            proven = None
        is_check = proven is not None
        if is_check:
            if outcome == CHECK_RUNNING:
                result = CHECK_RUNNING
            elif outcome == "unknown" or (exit_code is None and is_error):
                # Timed out, interrupted, or refused by the tool itself without
                # an exit code: it proves nothing either way.
                result = "unknown"
            else:
                result = str(proven)
            self._steps.append(_Step("check", check=CheckRun(str(command), result, exit_code)))
        elif name in _SHELL_TOOLS and outcome == "unknown":
            self._problems.append(f"命令 `{_short(str(command or ''))}` 的结果未确认")
        if name not in _READ_ONLY_TOOLS:
            # Files a check writes (caches, coverage data) are its by-products,
            # not changes that need checking.
            await self._refresh_git(record=not is_check)

    def checks_run(self) -> tuple[CheckRun, ...]:
        """The latest run of every check command in this turn, changes or not."""
        latest: dict[str, CheckRun] = {}
        for step in self._steps:
            if step.check is not None:
                latest.pop(step.check.command, None)
                latest[step.check.command] = step.check
        return tuple(latest.values())

    async def current(self) -> TurnEvidence:
        """The evidence so far, with workspace changes up to now."""
        await self._refresh_git(record=True)
        return self.evidence()

    def evidence(self) -> TurnEvidence:
        last_change = max(
            (
                index
                for index, step in enumerate(self._steps)
                if step.kind == "change" and not step.path.lower().endswith(DOC_SUFFIXES)
            ),
            default=None,
        )
        changed = _unique(s.path for s in self._steps if s.kind == "change" and not s.other)
        other = tuple(
            p for p in _unique(s.path for s in self._steps if s.kind == "change" and s.other)
            if p not in changed
        )
        latest: dict[str, CheckRun] = {}
        if last_change is not None:
            for step in self._steps[last_change + 1:]:
                if step.check is not None:
                    latest.pop(step.check.command, None)
                    latest[step.check.command] = step.check
        checks = tuple(latest.values())
        if self._unknown_writes:
            status = UNKNOWN
        elif last_change is None:
            status = NO_CHANGE
        elif any(c.outcome == "failed" for c in checks):
            status = FAILED
        elif any(c.outcome in ("unknown", CHECK_MASKED, CHECK_RUNNING) for c in checks):
            status = UNKNOWN
        elif checks:
            status = VERIFIED
        else:
            status = UNVERIFIED
        return TurnEvidence(
            status=status,
            changed_files=changed,
            other_changed_files=other,
            checks=checks,
            problems=tuple(_unique(self._problems)),
        )

    async def _refresh_git(self, *, record: bool) -> None:
        if self._git_state is None:
            return
        state = await self._timed_snapshot()
        if state is None:
            return
        previous, self._git_state = self._git_state, state
        written, self._written_since_snapshot = self._written_since_snapshot, set()
        if not record:
            return
        for path in sorted(set(previous) | set(state)):
            if previous.get(path) == state.get(path):
                continue
            shown = self._display(path)
            if shown in written:
                continue
            self._steps.append(_Step("change", path=shown, other=True))

    def _display(self, path: str) -> str:
        if not path:
            return ""
        candidate = Path(path)
        if not candidate.is_absolute():
            candidate = self.workspace / candidate
        try:
            return Path(os.path.normpath(candidate)).relative_to(self.workspace).as_posix()
        except ValueError:
            return os.path.normpath(candidate)


async def _git_snapshot(workspace: Path) -> dict[str, tuple[str, int, int]] | None:
    try:
        return await asyncio.to_thread(_git_snapshot_sync, workspace)
    except Exception:  # noqa: BLE001 - evidence is best effort; never fail a turn
        log.debug("Git snapshot for turn evidence failed", exc_info=True)
        return None


def _git_snapshot_sync(workspace: Path) -> dict[str, tuple[str, int, int]] | None:
    """Dirty and untracked files under ``workspace`` with their size and mtime.

    Runs Git with executable filters, hooks and fsmonitor disabled and without
    optional index writes, like the file history does. It does not look inside
    submodules: their own configuration is writable from the sandbox, and a
    filter defined there would run here, on the host.
    """
    from birdcode.filehistory.git_state import run_git
    from birdcode.git_filters import (
        FILTER_CONFIG_QUERY,
        IGNORE_DIRTY_SUBMODULES,
        NO_SUBMODULE_SUMMARY,
        disabled_filter_args,
    )

    try:
        root = Path(run_git(workspace, "rev-parse", "--show-toplevel").decode().strip())
    except (RuntimeError, OSError, ValueError, UnicodeError):
        return None
    try:
        filter_keys = run_git(workspace, *FILTER_CONFIG_QUERY).decode(errors="replace")
    except RuntimeError:
        filter_keys = ""  # No filters configured: `git config` exits 1.
    raw = run_git(
        workspace,
        *disabled_filter_args(filter_keys), *NO_SUBMODULE_SUMMARY,
        "status", IGNORE_DIRTY_SUBMODULES, "--porcelain=v1", "-z",
        "--untracked-files=all", "--", ".",
    )
    entries = raw.split(b"\0")
    # Git reports paths under the resolved top level.
    real_workspace = workspace.resolve()
    state: dict[str, tuple[str, int, int]] = {}
    index = 0
    while index < len(entries):
        entry = entries[index]
        index += 1
        if len(entry) < 4:
            continue
        code = entry[:2].decode(errors="replace")
        path = root / os.fsdecode(entry[3:])
        if code[0] in "RC":
            index += 1  # The next record is the original path.
        if _is_runtime_data(path, real_workspace):
            continue
        try:
            info = path.stat()
            size, mtime = info.st_size, info.st_mtime_ns
        except OSError:
            size, mtime = -1, -1
        state[str(path)] = (code, size, mtime)
    return state


def _is_runtime_data(path: Path, workspace: Path) -> bool:
    """BirdCode's own sessions, checkpoints and logs are not the user's work."""
    try:
        relative = path.relative_to(workspace)
    except ValueError:
        return False
    return bool(relative.parts) and relative.parts[0] == ".birdcode"


def _unique(items: Any) -> tuple[str, ...]:
    seen: dict[str, None] = {}
    for item in items:
        if item:
            seen.setdefault(item, None)
    return tuple(seen)


def _short(command: str, limit: int = 80) -> str:
    command = " ".join(command.split())
    return command if len(command) <= limit else command[: limit - 1] + "…"


def _file_list(paths: tuple[str, ...], limit: int = 8) -> str:
    shown = "、".join(paths[:limit])
    if len(paths) > limit:
        shown += f" 等 {len(paths)} 个文件"
    return shown


def turn_evidence_notice(event: Any) -> str:
    """The terminal line(s) for a ``TurnEvidenceEvent``."""
    evidence: TurnEvidence = event.evidence
    if event.continued:
        if event.reason == "completion_check":
            label = STATUS_LABELS.get(evidence.status, evidence.status)
            return f"⚠ 完成检查：{label}，已要求模型先核实再结束。"
        hook_id = event.reason.removeprefix("hook:")
        return f"⚠ turn_end Hook '{hook_id}' 拦下了本轮结束，模型继续处理。"
    return evidence.render()
