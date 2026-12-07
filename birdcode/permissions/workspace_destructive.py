"""Find Shell operations that can silently destroy a user's workspace work.

The OS sandbox lets a command write the workspace, so it cannot stop a
command from deleting uncommitted work there.  A command the sandbox would
run without a prompt still needs the user's confirmation when it can lose
that work.  Anything this module cannot fully inspect returns a reason, so
an unknown command asks instead of running.
"""

from __future__ import annotations

import re
from pathlib import PurePath
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from birdcode.shell_analysis import ShellAnalysis

# Programs whose remaining argv is (or contains) another command to run.
_COMMAND_RUNNERS = frozenset(
    {
        "sudo", "doas", "env", "command", "builtin", "exec", "nohup", "nice",
        "ionice", "timeout", "time", "stdbuf", "xargs", "parallel", "watch",
        "chronic", "unbuffer", "setsid", "flock", "find",
    }
)
_REMOVE_PROGRAMS = frozenset({"rm", "shred", "unlink"})
_POWERSHELL_REMOVE_PROGRAMS = frozenset(
    {"remove-item", "ri", "rm", "del", "erase", "rd", "rmdir"}
)
_INSPECTED_PROGRAMS = _REMOVE_PROGRAMS | _COMMAND_RUNNERS | {"git", "eval"}
_GIT_OPTIONS_WITH_VALUE = frozenset(
    {"-C", "-c", "--git-dir", "--work-tree", "--namespace", "--config-env",
     "--super-prefix", "--exec-path"}
)
_FIND_EXEC_ACTIONS = frozenset({"-exec", "-execdir", "-ok", "-okdir"})
_SHORT_OPTIONS = re.compile(r"-[A-Za-z]+")


def _program(value: str) -> str:
    name = PurePath(value.strip("'\"")).name.casefold()
    return name.removesuffix(".exe")


def _has_short_flag(args: list[str], letters: str) -> bool:
    return any(
        _SHORT_OPTIONS.fullmatch(arg) is not None
        and not arg.startswith("--")
        and any(letter in arg[1:] for letter in letters)
        for arg in args
    )


def _rm_reason(args: list[str]) -> str | None:
    options = [arg for arg in args if arg.startswith("-") and arg != "-"]
    if (
        _has_short_flag(options, "rRf")
        or any(arg in {"--recursive", "--force"} for arg in options)
    ):
        return "递归或强制删除文件"
    return None


def _git_reason(args: list[str]) -> str | None:
    index = 0
    while index < len(args):
        arg = args[index]
        if arg in _GIT_OPTIONS_WITH_VALUE:
            index += 2
            continue
        if arg.startswith("-"):
            index += 1
            continue
        break
    if index >= len(args):
        return None
    subcommand, rest = args[index], args[index + 1 :]
    if subcommand == "reset" and "--hard" in rest:
        return "git reset --hard 会丢弃未提交的修改"
    if subcommand == "clean" and not (
        _has_short_flag(rest, "n") or "--dry-run" in rest
    ):
        return "git clean 会删除未跟踪的文件"
    if subcommand == "checkout" and (
        "--" in rest or "." in rest or _has_short_flag(rest, "f") or "--force" in rest
    ):
        return "git checkout 会覆盖工作区修改"
    if subcommand == "restore":
        return "git restore 会覆盖工作区修改"
    if subcommand == "push":
        return "git push 会改动远端仓库"
    if subcommand == "branch" and (
        _has_short_flag(rest, "D")
        or (
            ("--delete" in rest or _has_short_flag(rest, "d"))
            and ("--force" in rest or _has_short_flag(rest, "f"))
        )
    ):
        return "git branch 强制删除分支"
    if subcommand == "stash" and rest[:1] in (["drop"], ["clear"]):
        return "git stash drop/clear 会丢弃暂存的修改"
    return None


def _argv_reason(argv: list[str], powershell: bool, depth: int = 0) -> str | None:
    if not argv or depth > 8:
        return "命令嵌套过深，无法确认是否包含破坏性操作" if argv else None
    program = _program(argv[0])
    args = list(argv[1:])
    if powershell and program in _POWERSHELL_REMOVE_PROGRAMS:
        lowered = [arg.casefold() for arg in args]
        if any(
            arg.startswith(("-r", "-fo")) or arg in {"-force", "-recurse"}
            for arg in lowered
        ):
            return "递归或强制删除文件"
        return None
    if program in _REMOVE_PROGRAMS:
        if program == "shred":
            return "shred 会不可恢复地覆盖文件"
        return _rm_reason(args) if program == "rm" else None
    if program == "git":
        return _git_reason(args)
    if program == "find":
        if "-delete" in args:
            return "find -delete 会删除文件"
        for index, arg in enumerate(args):
            if arg in _FIND_EXEC_ACTIONS:
                reason = _argv_reason(args[index + 1 :], powershell, depth + 1)
                if reason:
                    return reason
        return None
    if program in _COMMAND_RUNNERS:
        # Option parsing differs per runner; inspect every suffix that starts
        # with a known destructive program so an option cannot hide it.
        for index, arg in enumerate(args):
            if _program(arg) in _INSPECTED_PROGRAMS:
                reason = _argv_reason(args[index:], powershell, depth + 1)
                if reason:
                    return reason
        return None
    return None


def destructive_workspace_reason(analysis: ShellAnalysis) -> str | None:
    """Return why the command needs confirmation, or None if it may run."""

    from birdcode.shell_analysis import ShellDialect

    if analysis.ast is None:
        return "命令无法解析，无法确认是否包含破坏性操作"
    powershell = analysis.ast.dialect is ShellDialect.POWERSHELL
    for node in analysis.ast.commands:
        argv = list(node.argv)
        if not argv or node.static_argc == 0:
            return "要执行的命令在运行时才确定，无法确认是否包含破坏性操作"
        program = _program(argv[0])
        if program == "eval":
            return "eval 执行的内容无法确认是否包含破坏性操作"
        if node.dynamic and program in _INSPECTED_PROGRAMS:
            return f"{program} 的参数在运行时才确定，无法确认是否包含破坏性操作"
        reason = _argv_reason(argv, powershell)
        if reason:
            return reason
    for nested in analysis.nested_shells:
        reason = destructive_workspace_reason(nested)
        if reason:
            return f"内联 Shell：{reason}"
    return None
