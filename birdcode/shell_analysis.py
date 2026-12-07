"""Shell 方言解析、AST 摘要和只读风险分析。"""

from __future__ import annotations

import base64
import json
import os
import re
import shutil
import subprocess
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import Enum
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

import bashlex

if TYPE_CHECKING:
    from birdcode.permissions.resources import ResourceAccess


class ShellDialect(str, Enum):
    """受支持且能保证“解析器与执行器一致”的 Shell 方言。"""

    BASH = "bash"
    POWERSHELL = "powershell"


class ShellRisk(str, Enum):
    READ_ONLY = "read_only"
    NEEDS_CONFIRMATION = "needs_confirmation"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class ShellCommandNode:
    text: str
    argv: tuple[str, ...]
    dynamic: bool = False
    resource_argv: tuple[str, ...] | None = None
    start: int = 0
    end: int = 0
    argument_spans: tuple[tuple[int, int], ...] = ()
    # 开头连续的无展开单词数；None 表示解析器未提供逐词信息。
    static_argc: int | None = None


@dataclass(frozen=True)
class ShellAst:
    """解析器原生 AST 的安全相关、无环摘要。"""

    dialect: ShellDialect
    source: str
    commands: tuple[ShellCommandNode, ...]
    redirections: tuple[str, ...] = ()
    constructs: tuple[str, ...] = ()
    environment_reads: tuple[str, ...] = ()


@dataclass(frozen=True)
class ShellAnalysis:
    risk: ShellRisk
    reasons: tuple[str, ...]
    ast: ShellAst | None
    accesses: tuple["ResourceAccess", ...] = ()
    resources_complete: bool = True
    nested_shells: tuple["ShellAnalysis", ...] = ()


_MAX_SHELL_SOURCE_BYTES = 64 * 1024
_MAX_INLINE_SHELL_DEPTH = 4


def default_shell_dialect() -> ShellDialect:
    return ShellDialect.POWERSHELL if os.name == "nt" else ShellDialect.BASH


def resolve_shell_executable(dialect: ShellDialect) -> str | None:
    if dialect is ShellDialect.BASH:
        if os.name == "nt":
            git = shutil.which("git")
            if git:
                git_bash = Path(git).parent.parent / "bin" / "bash.exe"
                if git_bash.is_file():
                    return str(git_bash)
        executable = shutil.which("bash")
        if executable and os.name == "nt":
            system_root = Path(os.environ.get("SystemRoot", r"C:\Windows"))
            wsl_launcher = system_root / "System32" / "bash.exe"
            if Path(executable).resolve() == wsl_launcher.resolve():
                return None
        return executable
    return shutil.which("pwsh") or shutil.which("powershell")


def shell_argv(dialect: ShellDialect, command: str) -> tuple[str, ...]:
    executable = resolve_shell_executable(dialect)
    if executable is None:
        raise RuntimeError(f"{dialect.value} interpreter is not installed")
    if dialect is ShellDialect.BASH:
        return executable, "-c", command
    return executable, "-NoLogo", "-NoProfile", "-NonInteractive", "-Command", command


_BASE_SHELL_ENVIRONMENT = frozenset(
    {
        "PATH",
        "PATHEXT",
        "SYSTEMROOT",
        "WINDIR",
        "COMSPEC",
        "HOME",
        "USERPROFILE",
        "HOMEDRIVE",
        "HOMEPATH",
        "TEMP",
        "TMP",
        "LANG",
        "LC_ALL",
        "TERM",
    }
)
_SHELL_CONTROL_ENVIRONMENT = frozenset(
    {
        "BASH_ENV",
        "ENV",
        "SHELLOPTS",
        "BASHOPTS",
        "CDPATH",
        "GLOBIGNORE",
        "IFS",
        "PROMPT_COMMAND",
        "PS4",
        "NODE_OPTIONS",
        "NODE_PATH",
        "PYTHONHOME",
        "PYTHONPATH",
        "PYTHONSTARTUP",
        "PYTHONINSPECT",
        "RUBYOPT",
        "RUBYLIB",
        "PERL5OPT",
        "PERL5LIB",
        "PSMODULEPATH",
    }
)
_SHELL_CONTROL_ENVIRONMENT_PREFIXES = ("BASH_FUNC_", "DYLD_", "LD_")


def _can_inherit_requested_environment(
    name: str, *, allow_sensitive: bool = False
) -> bool:
    from birdcode.permissions.resources import is_sensitive_environment

    normalized = name.strip().upper()
    return bool(normalized) and not (
        normalized in _SHELL_CONTROL_ENVIRONMENT
        or normalized.startswith(_SHELL_CONTROL_ENVIRONMENT_PREFIXES)
        or (is_sensitive_environment(normalized) and not allow_sensitive)
    )


def shell_environment(
    dialect: ShellDialect,
    requested_names: Iterable[str] = (),
    *,
    allow_sensitive_requested: bool = False,
) -> dict[str, str]:
    """构造权限分析和执行共用的最小环境快照。"""
    del dialect  # Bash 和 PowerShell 使用同一条最小环境继承策略。
    environment = {
        key: value
        for key, value in os.environ.items()
        if key.upper() in _BASE_SHELL_ENVIRONMENT
    }
    for name in dict.fromkeys(requested_names):
        if not _can_inherit_requested_environment(
            name, allow_sensitive=allow_sensitive_requested
        ):
            continue
        value = os.environ.get(name)
        if value is not None:
            environment[name] = value
    return environment


def _node_text(source: str, node: Any) -> str:
    start, end = node.pos
    return source[start:end]


def _walk_bash(node: Any):
    yield node
    for name in ("parts", "list", "redirects"):
        for child in getattr(node, name, ()) or ():
            yield from _walk_bash(child)
    for name in ("command", "body", "output", "heredoc"):
        child = getattr(node, name, None)
        if getattr(child, "kind", None):
            yield from _walk_bash(child)


_BASH_VARIABLE_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_QUOTED_SIMPLE_PARAMETER = re.compile(
    r'^"\$(?:([A-Za-z_][A-Za-z0-9_]*)|\{([A-Za-z_][A-Za-z0-9_]*)\})"$'
)
_SCRIPT_INTERPRETER = re.compile(r"(?:python|pypy)(?:\d+(?:\.\d+)*)?")
_SHELL_SCRIPT_INTERPRETERS = frozenset({"bash", "sh", "dash", "ksh", "zsh"})
_POWERSHELL_ENV_PARAMETER = re.compile(
    r'^(?:\$env:([A-Za-z_][A-Za-z0-9_]*)|"\$env:([A-Za-z_][A-Za-z0-9_]*)")$',
    re.IGNORECASE,
)


def _bash_program_basename(value: str) -> str:
    normalized = value.strip("'\"").replace("\\", "/").rsplit("/", 1)[-1].lower()
    return normalized.removesuffix(".exe")


def _is_script_interpreter(value: str) -> bool:
    program = _bash_program_basename(value)
    return (
        program in _SHELL_SCRIPT_INTERPRETERS
        or program in {"py", "node"}
        or _SCRIPT_INTERPRETER.fullmatch(program) is not None
    )


def _static_assignment_command(node: Any) -> tuple[bool, dict[str, str] | None]:
    """返回纯赋值命令及其可静态证明的字面量值。"""
    parts = list(getattr(node, "parts", ()) or ())
    if not parts or any(getattr(part, "kind", "") != "assignment" for part in parts):
        return False, None

    values: dict[str, str] = {}
    for assignment in parts:
        if getattr(assignment, "parts", ()):
            return True, None
        word = str(getattr(assignment, "word", ""))
        name, separator, value = word.partition("=")
        if not separator or _BASH_VARIABLE_NAME.fullmatch(name) is None:
            return True, None
        values[name] = value
    return True, values


def _quoted_simple_parameter(source: str, word: Any) -> tuple[str, int] | None:
    parts = list(getattr(word, "parts", ()) or ())
    if len(parts) != 1 or getattr(parts[0], "kind", "") != "parameter":
        return None
    match = _QUOTED_SIMPLE_PARAMETER.fullmatch(_node_text(source, word))
    if match is None:
        return None
    name = match.group(1) or match.group(2)
    if str(getattr(parts[0], "value", "")) != name:
        return None
    return name, id(parts[0])


def _resolved_script_resource_argv(
    source: str,
    command: Any,
    variables: dict[str, str],
    local_variables: set[str],
) -> tuple[tuple[str, ...] | None, set[int]]:
    words = [part for part in command.parts if part.kind == "word"]
    if (
        not words
        or getattr(words[0], "parts", ())
        or not _is_script_interpreter(words[0].word)
    ):
        return None, set()

    argv: list[str] = []
    resolved_parameters: set[int] = set()
    changed = False
    for word in words:
        parameter = _quoted_simple_parameter(source, word)
        if parameter is None:
            argv.append(word.word)
            continue
        name, parameter_id = parameter
        value = variables.get(name)
        if not value:
            argv.append(word.word)
            continue
        argv.append(value)
        if name in local_variables:
            resolved_parameters.add(parameter_id)
        changed = True
    return (tuple(argv) if changed else None), resolved_parameters


def _resolve_bash_script_variables(
    source: str,
    roots: list[Any],
    environment: Mapping[str, str] | None = None,
) -> tuple[dict[int, tuple[str, ...]], set[int]]:
    """仅跨分号传播连续的纯静态赋值，解析带双引号的简单变量。"""
    resolved_argv: dict[int, tuple[str, ...]] = {}
    resolved_parameters: set[int] = set()

    for root in roots:
        variables = dict(environment or {})
        local_variables: set[str] = set()
        parts = list(root.parts) if root.kind == "list" else [root]
        previous_operator: str | None = None
        for part in parts:
            kind = getattr(part, "kind", "")
            if kind == "operator":
                previous_operator = str(getattr(part, "op", ""))
                if previous_operator != ";":
                    variables.clear()
                    local_variables.clear()
                continue

            unconditional = previous_operator in {None, ";"}
            previous_operator = None
            if kind != "command" or not unconditional:
                variables.clear()
                local_variables.clear()
                continue

            assignment_only, assignments = _static_assignment_command(part)
            if assignment_only:
                if assignments is None:
                    variables.clear()
                    local_variables.clear()
                else:
                    variables.update(assignments)
                    local_variables.update(assignments)
                continue

            argv, parameter_ids = _resolved_script_resource_argv(
                source, part, variables, local_variables
            )
            if argv is not None:
                resolved_argv[id(part)] = argv
                resolved_parameters.update(parameter_ids)
            # 任意实际命令都可能改变 Shell 变量；不跨过它继续传播。
            variables.clear()
            local_variables.clear()

    return resolved_argv, resolved_parameters


def _parse_bash(
    source: str,
    environment: Mapping[str, str] | None = None,
) -> ShellAst:
    roots = bashlex.parse(source)
    resource_argv, resolved_parameters = _resolve_bash_script_variables(
        source, roots, environment
    )
    commands: list[ShellCommandNode] = []
    redirections: list[str] = []
    constructs: list[str] = []
    environment_reads: list[str] = []
    seen: set[int] = set()

    for root in roots:
        for node in _walk_bash(root):
            identity = id(node)
            if identity in seen:
                continue
            seen.add(identity)
            kind = node.kind
            if kind == "redirect":
                redirections.append(_node_text(source, node))
            elif kind == "parameter":
                if identity in resolved_parameters:
                    continue
                name = str(getattr(node, "value", "")).strip()
                if name:
                    environment_reads.append(name)
            elif kind in {"assignment", "function", "if", "for", "while", "until"}:
                constructs.append(kind)
            elif kind == "operator" and getattr(node, "op", "") == "&":
                constructs.append("background")
            elif kind == "command":
                words = [part for part in node.parts if part.kind == "word"]
                assignment_only, _ = _static_assignment_command(node)
                if assignment_only:
                    continue
                static_argc = next(
                    (
                        index
                        for index, word in enumerate(words)
                        if getattr(word, "parts", ())
                    ),
                    len(words),
                )
                dynamic = static_argc < len(words)
                argv = tuple(word.word for word in words)
                commands.append(
                    ShellCommandNode(
                        text=_node_text(source, node),
                        argv=argv,
                        dynamic=dynamic or not argv,
                        resource_argv=resource_argv.get(identity),
                        start=node.pos[0],
                        end=node.pos[1],
                        argument_spans=tuple(word.pos for word in words),
                        static_argc=static_argc,
                    )
                )

    return ShellAst(
        dialect=ShellDialect.BASH,
        source=source,
        commands=tuple(commands),
        redirections=tuple(redirections),
        constructs=tuple(constructs),
        environment_reads=tuple(dict.fromkeys(environment_reads)),
    )


_POWERSHELL_PARSER = r"""
$source = [Console]::In.ReadToEnd()
$tokens = $null
$parseErrors = $null
$ast = [System.Management.Automation.Language.Parser]::ParseInput(
    $source, [ref]$tokens, [ref]$parseErrors
)

$commands = @($ast.FindAll({
    param($node)
    $node -is [System.Management.Automation.Language.CommandAst]
}, $true) | ForEach-Object {
    $name = $_.GetCommandName()
    [pscustomobject]@{
        text = $_.Extent.Text
        start = $_.Extent.StartOffset
        end = $_.Extent.EndOffset
        argv = @($_.CommandElements | ForEach-Object { $_.Extent.Text })
        argument_spans = @($_.CommandElements | ForEach-Object {
            @{ start = $_.Extent.StartOffset; end = $_.Extent.EndOffset }
        })
        dynamic = [string]::IsNullOrWhiteSpace($name)
    }
})

$redirections = @($ast.FindAll({
    param($node)
    $node -is [System.Management.Automation.Language.FileRedirectionAst]
}, $true) | ForEach-Object { $_.Extent.Text })

$constructs = @($ast.FindAll({
    param($node)
    $node -is [System.Management.Automation.Language.AssignmentStatementAst] -or
    $node -is [System.Management.Automation.Language.FunctionDefinitionAst] -or
    $node -is [System.Management.Automation.Language.ForEachStatementAst] -or
    $node -is [System.Management.Automation.Language.ForStatementAst] -or
    $node -is [System.Management.Automation.Language.WhileStatementAst] -or
    $node -is [System.Management.Automation.Language.DoWhileStatementAst] -or
    $node -is [System.Management.Automation.Language.DoUntilStatementAst] -or
    $node -is [System.Management.Automation.Language.TrapStatementAst] -or
    $node -is [System.Management.Automation.Language.VariableExpressionAst] -or
    $node -is [System.Management.Automation.Language.InvokeMemberExpressionAst] -or
    $node -is [System.Management.Automation.Language.ScriptBlockExpressionAst]
}, $true) | ForEach-Object { $_.GetType().Name })

$environmentReads = @($ast.FindAll({
    param($node)
    $node -is [System.Management.Automation.Language.VariableExpressionAst] -and
    $node.VariablePath.UserPath -like 'env:*'
}, $true) | ForEach-Object { $_.VariablePath.UserPath.Substring(4) })

[pscustomobject]@{
    errors = @($parseErrors | ForEach-Object { $_.Message })
    commands = $commands
    redirections = $redirections
    constructs = $constructs
    environment_reads = $environmentReads
} | ConvertTo-Json -Depth 6 -Compress
"""


def _lookup_environment(
    environment: Mapping[str, str] | None,
    name: str,
) -> str | None:
    if environment is None:
        return None
    if name in environment:
        return environment[name]
    normalized = name.upper()
    for candidate, value in environment.items():
        if candidate.upper() == normalized:
            return value
    return None


def _powershell_resource_argv(
    argv: tuple[str, ...],
    environment: Mapping[str, str] | None,
) -> tuple[str, ...] | None:
    if not argv or not _is_script_interpreter(argv[0]):
        return None

    resolved = list(argv)
    changed = False
    for index, argument in enumerate(argv[1:], start=1):
        match = _POWERSHELL_ENV_PARAMETER.fullmatch(argument)
        if match is None:
            continue
        name = match.group(1) or match.group(2)
        value = _lookup_environment(environment, name)
        if not value:
            continue
        resolved[index] = value
        changed = True
    return tuple(resolved) if changed else None


def _parse_powershell(
    source: str,
    environment: Mapping[str, str] | None = None,
) -> ShellAst:
    executable = resolve_shell_executable(ShellDialect.POWERSHELL)
    if executable is None:
        raise RuntimeError("PowerShell parser is not installed")

    encoded = base64.b64encode(_POWERSHELL_PARSER.encode("utf-16-le")).decode("ascii")
    completed = subprocess.run(
        [
            executable,
            "-NoLogo",
            "-NoProfile",
            "-NonInteractive",
            "-EncodedCommand",
            encoded,
        ],
        input=source,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=10,
        check=False,
    )
    if completed.returncode != 0:
        detail = completed.stderr.strip() or "native parser failed"
        raise ValueError(detail)
    payload = json.loads(completed.stdout.lstrip("\ufeff"))
    errors = payload.get("errors") or []
    if errors:
        raise ValueError("; ".join(str(error) for error in errors))

    raw_commands = payload.get("commands") or []
    constructs = tuple(str(item) for item in (payload.get("constructs") or []))
    can_resolve_host_environment = "AssignmentStatementAst" not in constructs
    commands = tuple(
        ShellCommandNode(
            text=str(item.get("text", "")),
            argv=(argv := tuple(str(part) for part in (item.get("argv") or []))),
            dynamic=bool(item.get("dynamic", False)),
            resource_argv=(
                _powershell_resource_argv(argv, environment)
                if can_resolve_host_environment
                else None
            ),
            start=len(source.encode("utf-16-le")[:int(item.get("start", 0)) * 2].decode("utf-16-le")),
            end=len(source.encode("utf-16-le")[:int(item.get("end", 0)) * 2].decode("utf-16-le")),
            argument_spans=tuple(
                (
                    len(source.encode("utf-16-le")[:int(span["start"]) * 2].decode("utf-16-le")),
                    len(source.encode("utf-16-le")[:int(span["end"]) * 2].decode("utf-16-le")),
                )
                for span in item.get("argument_spans", [])
            ),
        )
        for item in raw_commands
    )
    return ShellAst(
        dialect=ShellDialect.POWERSHELL,
        source=source,
        commands=commands,
        redirections=tuple(str(item) for item in (payload.get("redirections") or [])),
        constructs=constructs,
        environment_reads=tuple(
            dict.fromkeys(
                str(item) for item in (payload.get("environment_reads") or [])
            )
        ),
    )


def _analyze_shell_command(
    command: str,
    selected: ShellDialect,
    environment: Mapping[str, str] | None,
    depth: int = 0,
) -> ShellAnalysis:
    from birdcode.permissions.dangerous import is_safe_argv
    from birdcode.permissions.resources import (
        AccessKind,
        ResourceAccess,
        analyze_command_resources,
        analyze_inline_shell_command,
    )

    source = command.strip()
    if not source:
        return ShellAnalysis(
            ShellRisk.UNKNOWN,
            ("Parse failed: empty command",),
            None,
            resources_complete=False,
        )
    if len(source.encode("utf-8", errors="replace")) > _MAX_SHELL_SOURCE_BYTES:
        return ShellAnalysis(
            ShellRisk.UNKNOWN,
            ("Parse failed: command exceeds analysis size limit",),
            None,
            resources_complete=False,
        )
    try:
        ast = (
            _parse_bash(source, environment)
            if selected is ShellDialect.BASH
            else _parse_powershell(source, environment)
        )
    except Exception as exc:
        return ShellAnalysis(
            ShellRisk.UNKNOWN,
            (f"Parse failed: {exc}",),
            None,
            resources_complete=False,
        )

    reasons: list[str] = []
    resources_complete = True
    nested_shells: list[ShellAnalysis] = []
    accesses: list[ResourceAccess] = [
        ResourceAccess(
            kind=AccessKind.ENV_READ,
            target=name,
            source_command="shell variable expansion",
        )
        for name in ast.environment_reads
    ]
    if ast.redirections:
        reasons.append("Shell redirection can read or write data")
    if ast.constructs:
        reasons.append(f"Complex shell construct: {', '.join(ast.constructs)}")
    if not ast.commands:
        reasons.append("AST contains no statically identifiable command")

    for node in ast.commands:
        if node.dynamic:
            reasons.append(f"Dynamic shell expression: {node.text}")
        elif not is_safe_argv(list(node.argv), selected):
            reasons.append(f"Command is not in the read-only policy: {node.text}")
        resource_arguments = (
            node.resource_argv if node.resource_argv is not None else node.argv
        )
        inline_shell = analyze_inline_shell_command(
            list(resource_arguments),
            powershell_literals=selected is ShellDialect.POWERSHELL,
        )
        if inline_shell is not None:
            if node.dynamic and node.resource_argv is None:
                resources_complete = False
                reasons.append(
                    "Inline Shell command string is not statically identifiable"
                )
                nested_shells.append(
                    ShellAnalysis(
                        ShellRisk.UNKNOWN,
                        ("Inline Shell command string is not statically identifiable",),
                        None,
                        resources_complete=False,
                    )
                )
            elif not inline_shell.complete or inline_shell.source is None:
                resources_complete = False
                reasons.append(
                    inline_shell.reason or "Inline Shell command is incomplete"
                )
                nested_shells.append(
                    ShellAnalysis(
                        ShellRisk.UNKNOWN,
                        (inline_shell.reason or "Inline Shell command is incomplete",),
                        None,
                        resources_complete=False,
                    )
                )
            elif depth >= _MAX_INLINE_SHELL_DEPTH:
                resources_complete = False
                reasons.append("Inline Shell recursion limit exceeded")
                nested_shells.append(
                    ShellAnalysis(
                        ShellRisk.UNKNOWN,
                        ("Inline Shell recursion limit exceeded",),
                        None,
                        resources_complete=False,
                    )
                )
            else:
                nested = _analyze_shell_command(
                    inline_shell.source,
                    ShellDialect.BASH,
                    environment,
                    depth + 1,
                )
                nested_shells.append(nested)
                accesses.extend(nested.accesses)
                if not nested.resources_complete:
                    resources_complete = False
                if nested.risk is not ShellRisk.READ_ONLY:
                    reasons.extend(
                        f"Nested Shell: {reason}" for reason in nested.reasons
                    )
        resource_analysis = analyze_command_resources(
            list(resource_arguments), selected
        )
        accesses.extend(resource_analysis.accesses)
        if not resource_analysis.complete:
            resources_complete = False
            reasons.append(
                f"Resource access is not statically identifiable: {resource_analysis.reason}"
            )

    unique_accesses = tuple(dict.fromkeys(accesses))

    if reasons:
        return ShellAnalysis(
            ShellRisk.NEEDS_CONFIRMATION,
            tuple(reasons),
            ast,
            unique_accesses,
            resources_complete,
            tuple(nested_shells),
        )
    return ShellAnalysis(
        ShellRisk.READ_ONLY,
        (),
        ast,
        unique_accesses,
        resources_complete,
        tuple(nested_shells),
    )


@lru_cache(maxsize=512)
def _analyze_shell_command_cached(
    command: str,
    selected: ShellDialect,
) -> ShellAnalysis:
    return _analyze_shell_command(command, selected, None)


def analyze_shell_command(
    command: str,
    dialect: ShellDialect | str | None = None,
    *,
    environment: Mapping[str, str] | None = None,
) -> ShellAnalysis:
    selected = ShellDialect(dialect or default_shell_dialect())
    if environment is None:
        return _analyze_shell_command_cached(command, selected)
    # 环境值属于每次授权的状态，不进入全局缓存，也不保留其中可能包含的数据。
    return _analyze_shell_command(command, selected, environment)
