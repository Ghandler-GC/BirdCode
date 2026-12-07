"""Which Shell commands are checks, and what their exit code proves about them.

A check is a test run, linter, type checker or build. The turn evidence and the
trace rules need two answers about a Shell command:

1. **Is it a check?** Only a command that *runs* a checker counts. The checker
   word must be the command word of one of the command's simple commands,
   after common wrappers (``env``, ``timeout``, ``uv run``, ``poetry run``,
   ``npx`` ...) are stripped and interpreter paths are reduced to their name.
   ``cat pytest.ini`` or ``pip install pytest`` only mention a checker.
2. **What does the exit code prove?** Bash reports the exit status of the last
   command that ran. Without ``pipefail`` a pipeline reports its last member
   (``pytest | tail`` reports tail), ``|| true`` and ``; echo`` replace the
   status, and a backgrounded command always "succeeds". The structure is read
   from the parsed command, and a check whose status can be replaced by another
   command is reported as ``masked``: its exit code proves nothing either way.

The rules are deliberately conservative. They only claim a pass when exit code
0 can come from nothing but the checks passing, and they only claim a failure
when a non-zero exit code cannot come from a command that runs after a check.
"""

from __future__ import annotations

import ntpath
import posixpath
import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import bashlex

from birdcode.shell_analysis import ShellDialect

# Commands that check a change: tests, linters, type checkers, builds. The
# pattern is matched at the start of each simple command (after wrappers are
# stripped), not anywhere in the command text.
DEFAULT_VERIFY_PATTERN = (
    r"\b(pytest|unittest|tox|nox|ruff|mypy|pyright|flake8|pylint|"
    r"make\s+(test|check|lint)|(npm|pnpm|yarn)\s+(run\s+)?(test|lint|build)|"
    r"cargo\s+(test|check|clippy|build)|go\s+(test|vet|build)|"
    r"python3?\s+-m\s+(pytest|unittest|compileall|py_compile|django\s+test)|"
    # Test entry points repositories ship: Django's tests/runtests.py,
    # SymPy's bin/test, and `manage.py test`.
    r"(python3?\s+(\S+/)?)?(runtests\.py|bin/test)|"
    r"python3?\s+(\S+/)?manage\.py\s+test)\b"
)

CHECK_OK = "ok"
CHECK_FAILED = "failed"
# The exit code belongs to another command (a pipe, ``|| true``, ``; echo``),
# so it proves nothing about the check.
CHECK_MASKED = "masked"

_PYTHON = re.compile(r"(?:python|pypy)(?:\d+(?:\.\d+)*)?")
# ``<tool> run <command>`` runners whose own options come before the command.
_RUNNERS = frozenset({"uv", "poetry", "pipenv", "pdm", "hatch", "rye", "conda"})
# Runner options that take a separate value (``uv run --with pytest-cov pytest``).
_RUNNER_VALUE_OPTIONS = frozenset({
    "--with", "--python", "-p", "--project", "--directory", "--env-file",
    "--extra", "--group", "--package", "--index", "-e", "--env", "-n", "--name",
    "--prefix", "--cwd",
})
# Commands that cannot fail in practice; ``pytest && echo OK`` still fails with
# pytest's own exit code.
_INFALLIBLE = frozenset({"echo", "printf", "true", ":"})
_POWERSHELL_CONTROL = re.compile(r"[|;&\n]|`n")


@dataclass(frozen=True)
class _Check:
    # Exit code 0 can only mean every check passed.
    proves_pass: bool
    # A non-zero exit code can only come from this check (or from a command
    # that ran before it, in which case the check did not pass either).
    proves_fail: bool


@lru_cache(maxsize=16)
def _compiled(pattern: str) -> re.Pattern[str]:
    return re.compile(pattern)


def is_check_command(
    command: str,
    verify_pattern: str = DEFAULT_VERIFY_PATTERN,
    dialect: ShellDialect = ShellDialect.BASH,
) -> bool:
    """Whether ``command`` runs a test, linter, type checker or build."""
    return _checks(command, verify_pattern, dialect) is not None


def check_outcome(
    command: str,
    exit_code: int,
    *,
    verify_pattern: str = DEFAULT_VERIFY_PATTERN,
    dialect: ShellDialect = ShellDialect.BASH,
) -> str | None:
    """``ok``, ``failed`` or ``masked`` for a check; ``None`` for other commands."""
    checks = _checks(command, verify_pattern, dialect)
    if checks is None:
        return None
    if exit_code == 0:
        return CHECK_OK if all(check.proves_pass for check in checks) else CHECK_MASKED
    return CHECK_FAILED if any(check.proves_fail for check in checks) else CHECK_MASKED


def _checks(
    command: str, verify_pattern: str, dialect: ShellDialect
) -> tuple[_Check, ...] | None:
    verify = _compiled(verify_pattern)
    if dialect is ShellDialect.POWERSHELL:
        return _powershell_checks(command, verify)
    try:
        roots = bashlex.parse(command)
    except Exception:  # noqa: BLE001 - bashlex raises several error types
        # Bash itself would reject or misread it; nothing is proven.
        return (_Check(False, False),) if verify.search(command) else None
    return _bash_checks(roots, verify)


def _effective_argv(argv: Sequence[str]) -> list[str]:
    """The command a wrapper runs: ``uv run --with x pytest -q`` → ``pytest -q``."""
    args = list(argv)
    while args:
        head = _program_name(args[0])
        if head == "env":
            args = args[1:]
            while args and ("=" in args[0] or args[0].startswith("-")):
                takes_value = args[0] in ("-u", "--unset", "-C", "--chdir")
                args = args[2:] if takes_value else args[1:]
        elif head in ("time", "nohup", "command", "npx", "bunx"):
            args = args[1:]
            while args and args[0].startswith("-"):
                args = args[1:]
        elif head == "nice":
            args = args[1:]
            if args and args[0] == "-n":
                args = args[2:]
            elif args and args[0].startswith("-"):
                args = args[1:]
        elif head == "timeout":
            args = args[1:]
            while args and args[0].startswith("-"):
                args = args[2:] if args[0] in ("-s", "-k", "--signal", "--kill-after") else args[1:]
            args = args[1:]  # the duration
        elif head in _RUNNERS and len(args) > 1 and args[1] == "run":
            args = args[2:]
            while args and args[0].startswith("-"):
                takes_value = args[0] in _RUNNER_VALUE_OPTIONS
                args = args[2:] if takes_value else args[1:]
        else:
            break
    if args:
        args[0] = _program_name(args[0])
    return args


def _program_name(word: str) -> str:
    if posixpath.normpath(word.replace("\\", "/")).endswith("bin/test") and "/" in word:
        # A repository's test script (SymPy's bin/test), not the `test` builtin.
        return "bin/test"
    name = posixpath.basename(ntpath.basename(word))
    if name.lower().endswith(".exe"):
        name = name[:-4]
    return "python" if _PYTHON.fullmatch(name) else name


def _is_check(argv: Sequence[str], verify: re.Pattern[str]) -> bool:
    effective = _effective_argv(argv)
    return bool(effective) and verify.match(" ".join(effective)) is not None


def _argv(node: Any) -> list[str]:
    return [part.word for part in getattr(node, "parts", ()) if part.kind == "word"]


def _walk(node: Any) -> Iterator[Any]:
    yield node
    for name in ("parts", "list"):
        for child in getattr(node, name, ()) or ():
            if getattr(child, "kind", None):
                yield from _walk(child)
    for name in ("command", "output"):
        child = getattr(node, name, None)
        if getattr(child, "kind", None):
            yield from _walk(child)


def _elements(roots: Sequence[Any]) -> tuple[list[Any], list[str]]:
    """Top-level and-or list members and the operator after each ("" at the end)."""
    elements: list[Any] = []
    operators: list[str] = []
    for root in roots:
        if elements and not operators[-1]:
            operators[-1] = ";"  # separate lines run one after another
        parts = root.parts if root.kind == "list" else [root]
        for part in parts:
            if part.kind == "operator":
                if operators:
                    operators[-1] = part.op
            else:
                elements.append(part)
                operators.append("")
    return elements, operators


def _sets_pipefail(node: Any) -> bool:
    argv = _argv(node) if node.kind == "command" else []
    if len(argv) < 3 or argv[0] != "set":
        return False
    for option, value in zip(argv[1:], argv[2:]):
        if value == "pipefail" and option.startswith("-") and option.endswith("o"):
            return True
    return False


def _bash_checks(roots: Sequence[Any], verify: re.Pattern[str]) -> tuple[_Check, ...] | None:
    every_check = [
        node for root in roots for node in _walk(root)
        if node.kind == "command" and _is_check(_argv(node), verify)
    ]
    if not every_check:
        return None
    elements, operators = _elements(roots)
    last = len(elements) - 1
    pipefail = False
    judged: dict[int, _Check] = {}
    for index, element in enumerate(elements):
        if element.kind == "command":
            members, negated = [element], False
        elif element.kind == "pipeline":
            members = [p for p in element.parts if p.kind == "command"]
            negated = any(p.kind == "reservedword" and p.word == "!" for p in element.parts)
        else:
            continue  # if/for/while/subshell: their status is not read here
        status_members = members if pipefail else members[-1:]
        # Reaching the check is guaranteed, or a failure before it is the result.
        reached = all(op in ("&&", ";", "&") for op in operators[:index])
        # Nothing after the check can turn its failure into success.
        kept = all(op == "&&" for op in operators[index:last]) and operators[last] in ("", ";")
        # Nothing after the check can fail on its own.
        alone = kept and all(
            elements[later].kind == "command"
            and _program_name((_argv(elements[later]) or [""])[0]) in _INFALLIBLE
            for later in range(index + 1, last + 1)
        )
        for member in members:
            if not _is_check(_argv(member), verify):
                continue
            if negated or member not in status_members:
                judged[id(member)] = _Check(False, False)
            else:
                judged[id(member)] = _Check(reached and kept, alone)
        if _sets_pipefail(element):
            pipefail = True
    # Checks nested anywhere else (if bodies, subshells, $(...)) prove nothing.
    return tuple(judged.get(id(node), _Check(False, False)) for node in every_check)


def _powershell_checks(command: str, verify: re.Pattern[str]) -> tuple[_Check, ...] | None:
    first = _POWERSHELL_CONTROL.split(command, maxsplit=1)[0]
    if not _is_check(first.split(), verify):
        return None
    single = _POWERSHELL_CONTROL.search(command) is None
    return (_Check(single, single),)
