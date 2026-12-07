"""Keep statically identified Shell Git reads from running configured programs.

``git status``, ``git diff``, ``git blame`` and ``git ls-files`` compare work
tree files with the index, which runs the repository's clean or process
filter on them. The filter configuration is queried before the command runs,
and every configured filter is disabled on each such call in it; status and
diff also stay out of submodules, whose own configuration the query does not
see. A compound command is fine as long as it is known where the call may run
and which Git configuration it reads: its other parts were authorized on
their own (by the user, an allow rule, Full Access, or the sandbox, which
keeps ``.git/config`` read-only), and a plain ``git status`` never makes a
command provably read-only, so refusing them protects nothing.

``git log``, ``show`` and ``whatchanged`` get fixed overrides that keep a
signature check the command did not ask for from running a program; they do
not depend on the directory.
"""

from __future__ import annotations

from collections.abc import Mapping
import os
from pathlib import Path
import re
import shlex

from birdcode.git_filters import (
    FILTER_CONFIG_QUERY,
    IGNORE_DIRTY_SUBMODULES,
    NO_SIGNATURE_PROGRAMS,
    NO_SUBMODULE_SUMMARY,
    disabled_filter_args,
    requests_signature_check,
)
from birdcode.permissions.resources import _literal_powershell, analyze_inline_shell_command
from birdcode.sandbox import ProcessExecutor, SandboxPolicy
from birdcode.shell_analysis import (
    ShellAst,
    ShellCommandNode,
    ShellDialect,
    ShellRisk,
    analyze_shell_command,
)

# Subcommands that may run a filter on work tree files. ``git grep`` reads
# them unfiltered; ``log`` and ``show`` read only committed objects.
_FILTERED_SUBCOMMANDS = frozenset(
    {"status", "diff", "diff-files", "diff-index", "blame", "annotate", "ls-files"}
)
# Those that also look inside checked-out submodules.
_SUBMODULE_SUBCOMMANDS = frozenset({"status", "diff", "diff-files", "diff-index"})
# Those that may check commit signatures (``reflog`` does not).
_SIGNATURE_SUBCOMMANDS = frozenset({"log", "show", "whatchanged"})
_GUARDED_SUBCOMMANDS = _FILTERED_SUBCOMMANDS | _SIGNATURE_SUBCOMMANDS
_MAX_DIRECTORY_CHANGES = 3
# Commands that may change the directory or the Git configuration in ways the
# guard cannot follow.
_SCRIPT_COMMANDS = frozenset({"source", ".", "eval"})
_STACK_COMMANDS = frozenset({"pushd", "popd"})
# ``env`` is absent: it changes only the command it runs.
_ENVIRONMENT_COMMANDS = frozenset(
    {"export", "declare", "typeset", "readonly", "local", "unset"}
)
_GIT_ASSIGNMENT = re.compile(r"(?:^|[\s;&|(])GIT_[A-Za-z0-9_]*=")


def _separately(label: str) -> str:
    return f"Run {label} separately from commands that can change its repository or configuration"


def _read_index(argv: list[str]) -> int | None:
    index = 1
    value_options = {"-C", "-c", "--git-dir", "--work-tree", "--namespace", "--config-env"}
    while index < len(argv):
        arg = argv[index]
        if arg in value_options:
            index += 2
        elif arg.startswith("-"):
            index += 1
        else:
            return index if arg in _GUARDED_SUBCOMMANDS else None
    return None


def _reject_submodule_options(argv: list[str], index: int) -> None:
    """Refuse options that would undo ``--ignore-submodules=dirty``.

    A later option wins, and ``git status`` also accepts abbreviated and
    negated long options (``--ignore-su=none``, ``--no-ignore-submodules``).
    """
    for arg in argv[index + 1:]:
        if arg == "--":
            break
        name, equals, value = arg.partition("=")
        if len(name) >= len("--ignore-s") and "--ignore-submodules".startswith(name):
            if not equals or value in {"dirty", "all"}:
                continue
        elif not (len(name) >= len("--no-ignore-s") and "--no-ignore-submodules".startswith(name)):
            continue
        raise ValueError(
            f"Drop `{arg}`: git {argv[index]} runs with {IGNORE_DIRTY_SUBMODULES} so that it "
            "does not run Git inside submodules, whose own configuration can run programs; "
            "--ignore-submodules=all is also accepted"
        )


def _shell_arguments(argv: list[str], dialect: ShellDialect) -> str:
    if dialect is ShellDialect.BASH:
        return shlex.join(argv)
    return " ".join("'" + value.replace("'", "''") + "'" for value in argv)


async def guard_git_reads(
    command: str, *, dialect: ShellDialect, executor: ProcessExecutor,
    policy: SandboxPolicy, cwd: Path, environment: Mapping[str, str],
) -> str:
    guarded, _reads_work_tree = await _guard(
        command, dialect=dialect, executor=executor, policy=policy, cwd=cwd,
        environment=environment, depth=0,
    )
    return guarded


async def _guard(
    command: str, *, dialect: ShellDialect, executor: ProcessExecutor,
    policy: SandboxPolicy, cwd: Path, environment: Mapping[str, str], depth: int,
) -> tuple[str, bool]:
    """The guarded command, and whether its guard depends on the directory."""
    analysis = analyze_shell_command(command, dialect, environment=environment)
    if analysis.ast is None:
        return command, False  # The permission checker owns parse-failure rejection.
    offset = len(command) - len(command.lstrip())
    compound = len(analysis.ast.commands) > 1
    replacements: list[tuple[int, int, str]] = []
    reads: list[tuple[ShellCommandNode, list[str], int]] = []
    logs: list[tuple[ShellCommandNode, list[str], int]] = []
    nested_reads = False
    for node in analysis.ast.commands:
        argv = list(node.argv)
        inline = analyze_inline_shell_command(
            argv, powershell_literals=dialect is ShellDialect.POWERSHELL,
        )
        if inline is not None and inline.source is not None and not node.dynamic:
            if depth >= 4:
                raise ValueError("Nested Shell command exceeds the Git filter guard limit")
            guarded, reads_work_tree = await _guard(
                inline.source, dialect=ShellDialect.BASH, executor=executor,
                policy=policy, cwd=cwd, environment=environment, depth=depth + 1,
            )
            nested_reads = nested_reads or reads_work_tree
            if guarded != inline.source:
                # The nested shell's directory follows the outer command,
                # which is not tracked; keep the whole command read-only.
                if reads_work_tree and compound and analysis.risk is not ShellRisk.READ_ONLY:
                    raise ValueError(_separately("the nested Git command"))
                if dialect is ShellDialect.POWERSHELL:
                    literals = [_literal_powershell(value) for value in argv]
                    if any(value is None for value in literals):
                        raise ValueError("A nested Git command requires static Shell arguments")
                    argv = [value for value in literals if value is not None]
                for index, value in enumerate(argv):
                    if value == inline.source:
                        if index >= len(node.argument_spans):
                            raise ValueError("Cannot locate nested Git command arguments")
                        start, end = node.argument_spans[index]
                        replacements.append((offset + start, offset + end, _shell_arguments([guarded], dialect)))
                        break
            continue
        if not argv or Path(argv[0].strip("'\"")).name.lower() not in {"git", "git.exe"}:
            continue
        if dialect is ShellDialect.POWERSHELL:
            literals = [_literal_powershell(value) for value in argv]
            if any(value is None for value in literals):
                if any(value in _GUARDED_SUBCOMMANDS for value in argv):
                    raise ValueError("Git read commands require static arguments to disable configured programs")
                continue
            argv = [value for value in literals if value is not None]
        index = _read_index(argv)
        if index is None:
            continue
        if node.dynamic or node.end <= node.start or analysis.ast.source[node.start:node.end] != node.text:
            raise ValueError(f"git {argv[index]} requires a static command to disable configured programs")
        if index >= len(node.argument_spans):
            raise ValueError(f"Cannot locate git {argv[index]} arguments")
        (reads if argv[index] in _FILTERED_SUBCOMMANDS else logs).append((node, argv, index))
    directories = [Path(cwd)]
    if reads:
        _node, first, first_index = reads[0]
        label = f"git {first[first_index]}"
        # Still checked for a lone call: a GIT_* assignment changes the
        # configuration it reads.
        candidates = _read_directories(analysis.ast, dialect, cwd, environment, label)
        if compound:
            directories = candidates
        if compound and dialect is ShellDialect.POWERSHELL and analysis.risk is not ShellRisk.READ_ONLY:
            # PowerShell keeps the earlier rule; its cd forms are not tracked.
            raise ValueError(_separately(label))
    for node, argv, index in reads:
        subcommand = argv[index]
        if subcommand in _SUBMODULE_SUBCOMMANDS:
            _reject_submodule_options(argv, index)
        keys: list[str] = []
        for directory in directories:
            filters = await executor.run(
                (argv[0], *argv[1:index], *FILTER_CONFIG_QUERY),
                policy=policy, cwd=directory, env=environment, timeout=10,
            )
            if filters.returncode not in {0, 1}:
                raise ValueError(f"Cannot inspect Git filters; git {subcommand} was not executed")
            keys.append(filters.stdout.decode("utf-8"))
        # A filter defined in only one of the directories is harmless to
        # disable in the others.
        disabled = disabled_filter_args("\0".join(keys))
        # Append after caller -c options so they cannot re-enable a filter.
        # Also suppress fsmonitor on calls requiring explicit approval.
        overrides = ["-c", "core.fsmonitor=false", *disabled]
        if subcommand == "status":
            overrides.extend(NO_SUBMODULE_SUMMARY)
        # Insert options at the actual argument span, retaining redirections,
        # quoting, pathspec expansion and all other user-written Shell syntax.
        start, end = node.argument_spans[index]
        replacements.append((offset + start, offset + start, _shell_arguments(overrides, dialect) + " "))
        if subcommand in _SUBMODULE_SUBCOMMANDS:
            # Right after the subcommand, before any ``--``.
            replacements.append((offset + end, offset + end, " " + _shell_arguments([IGNORE_DIRTY_SUBMODULES], dialect)))
    for node, argv, index in logs:
        # An explicit request was approved as such and keeps the configured
        # program; the permission checker does not auto-allow it.
        if requests_signature_check(argv[index + 1:]):
            continue
        start = offset + node.argument_spans[index][0]
        replacements.append((start, start, _shell_arguments(list(NO_SIGNATURE_PROGRAMS), dialect) + " "))
    for start, end, replacement in sorted(replacements, reverse=True):
        command = command[:start] + replacement + command[end:]
    return command, bool(reads) or nested_reads


def _read_directories(
    ast: ShellAst, dialect: ShellDialect, cwd: Path, environment: Mapping[str, str], label: str,
) -> list[Path]:
    """Every directory a guarded Git call in ``ast`` may run in.

    The parsed command does not keep subshells and pipelines apart, so a
    ``cd`` may or may not apply to a later call: each directory reachable
    by applying any of the ``cd`` commands in order is included. A directory
    that does not exist yet is replaced by its nearest existing parent, where
    Git's repository discovery would start.
    """
    if dialect is not ShellDialect.BASH:
        return [Path(cwd)]
    if "function" in ast.constructs:
        raise ValueError(f"Run {label} outside Shell functions so its directory is known")
    if "assignment" in ast.constructs and _GIT_ASSIGNMENT.search(ast.source):
        raise ValueError(
            f"Run {label} without setting GIT_* variables; they change which "
            "configuration it reads"
        )
    directories = [Path(cwd)]
    changes = 0
    for node in ast.commands:
        if not node.argv:
            continue
        name = node.argv[0]
        if name in _SCRIPT_COMMANDS:
            raise ValueError(f"Run {label} separately from `{name}`, which can change its directory or configuration")
        if name in _STACK_COMMANDS:
            raise ValueError(f"Use `cd <directory>` instead of `{name}` before {label}")
        if name in _ENVIRONMENT_COMMANDS and any(
            arg.startswith("GIT_") for arg in node.argv[1:]
        ):
            raise ValueError(
                f"Run {label} without setting GIT_* variables; they change which "
                "configuration it reads"
            )
        if name != "cd":
            continue
        target = _cd_target(node, environment, label)
        changes += 1
        if changes > _MAX_DIRECTORY_CHANGES:
            raise ValueError(f"Use at most {_MAX_DIRECTORY_CHANGES} cd commands before {label}")
        for directory in list(directories):
            moved = Path(os.path.normpath(os.path.join(directory, target)))
            if moved not in directories:
                directories.append(moved)
    existing: list[Path] = []
    for directory in directories:
        nearest = _nearest_existing(directory)
        if nearest not in existing:
            existing.append(nearest)
    return existing


def _cd_target(node: ShellCommandNode, environment: Mapping[str, str], label: str) -> str:
    arguments = node.argv[1:]
    if node.dynamic or len(arguments) != 1 or arguments[0] == "-" or arguments[0].startswith(("-", "~")):
        raise ValueError(
            f"Cannot tell which directory `{node.text.strip()}` enters before {label}; "
            f"cd to a literal path or run {label} separately"
        )
    target = arguments[0]
    if not os.path.isabs(target) and environment.get("CDPATH"):
        raise ValueError(
            f"CDPATH can redirect a relative cd; cd to an absolute path before {label}"
        )
    return target


def _nearest_existing(directory: Path) -> Path:
    for candidate in (directory, *directory.parents):
        if candidate.is_dir():
            return candidate
    return Path(directory.anchor)
