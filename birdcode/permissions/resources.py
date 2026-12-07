"""将静态命令参数转换为可授权的资源访问。"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from birdcode.shell_analysis import ShellDialect


class AccessKind(str, Enum):
    FILE_READ = "file_read"
    ENV_READ = "env_read"


@dataclass(frozen=True)
class ResourceAccess:
    kind: AccessKind
    target: str
    source_command: str


@dataclass(frozen=True)
class CommandResourceAnalysis:
    accesses: tuple[ResourceAccess, ...] = ()
    complete: bool = True
    reason: str = ""


@dataclass(frozen=True)
class InlineShellCommandAnalysis:
    source: str | None
    complete: bool = True
    reason: str = ""


@dataclass(frozen=True)
class _ScriptOperandAnalysis:
    paths: tuple[str, ...] = ()
    complete: bool = True
    reason: str = ""


_SENSITIVE_ENV_EXACT = frozenset(
    {
        "AWS_SESSION_TOKEN",
        "DATABASE_URL",
        "GITHUB_TOKEN",
        "NPM_TOKEN",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "SSH_AUTH_SOCK",
    }
)
_SENSITIVE_ENV_MARKERS = (
    "API_KEY",
    "ACCESS_KEY",
    "AUTH_TOKEN",
    "CLIENT_SECRET",
    "CREDENTIAL",
    "DATABASE_URL",
    "PASSWORD",
    "PRIVATE_KEY",
    "SECRET",
    "TOKEN",
)


def is_sensitive_environment(name: str) -> bool:
    normalized = name.strip().upper()
    return normalized in _SENSITIVE_ENV_EXACT or any(
        marker in normalized for marker in _SENSITIVE_ENV_MARKERS
    )


def _access(kind: AccessKind, target: str, argv: list[str]) -> ResourceAccess:
    return ResourceAccess(kind=kind, target=target, source_command=" ".join(argv))


def _literal_powershell(value: str) -> str | None:
    value = value.strip()
    if not value:
        return None
    if value[0:1] == value[-1:] == "'":
        return value[1:-1].replace("''", "'")
    if value[0:1] == value[-1:] == '"':
        inner = value[1:-1]
        if "$" in inner or "`" in inner:
            return None
        return inner
    if any(char in value for char in ("$", "`", "*", "?", "[", "]", ",", "(", ")")):
        return None
    return value


def _bash_paths_are_static(paths: list[str]) -> bool:
    return not any(
        any(char in path for char in ("$", "`", "*", "?", "[", "]", "{", "}"))
        or path.startswith("~")
        for path in paths
    )


def _bash_file_result(paths: list[str], argv: list[str]) -> CommandResourceAnalysis:
    accesses = tuple(_access(AccessKind.FILE_READ, path, argv) for path in paths)
    if not _bash_paths_are_static(paths):
        return CommandResourceAnalysis(
            accesses,
            complete=False,
            reason="文件路径包含变量、通配符或 Shell 展开",
        )
    return CommandResourceAnalysis(accesses)


def _program_basename(value: str) -> str:
    normalized = value.strip("'\"").replace("\\", "/").rsplit("/", 1)[-1].lower()
    return normalized.removesuffix(".exe")


def _shell_script_operands(args: list[str]) -> _ScriptOperandAnalysis:
    startup_files: list[str] = []
    index = 0
    while index < len(args):
        raw = args[index]
        option = raw.strip("'\"")
        if option == "--":
            return _ScriptOperandAnalysis(
                tuple(startup_files + args[index + 1 : index + 2])
            )
        if option in {"-c", "-s"} or (
            option.startswith("-")
            and not option.startswith("--")
            and any(flag in option[1:] for flag in "cs")
        ):
            return _ScriptOperandAnalysis(tuple(startup_files))
        if option in {"-O", "-o"}:
            if index + 1 >= len(args):
                return _ScriptOperandAnalysis(
                    tuple(startup_files), False, "Shell 解释器选项参数不完整"
                )
            index += 2
            continue
        if option in {"--init-file", "--rcfile"}:
            if index + 1 >= len(args):
                return _ScriptOperandAnalysis(
                    tuple(startup_files), False, "Shell 启动脚本路径缺失"
                )
            startup_files.append(args[index + 1])
            index += 2
            continue
        if option.startswith(("--init-file=", "--rcfile=")):
            startup_files.append(raw.partition("=")[2])
            index += 1
            continue
        if option.startswith("-"):
            index += 1
            continue
        return _ScriptOperandAnalysis(tuple(startup_files + [raw]))
    return _ScriptOperandAnalysis(tuple(startup_files))


def analyze_inline_shell_command(
    argv: list[str], *, powershell_literals: bool = False
) -> InlineShellCommandAnalysis | None:
    """提取 POSIX Shell 的 -c 命令字符串；非内联 Shell 调用返回 None。"""
    if not argv or _program_basename(argv[0]) not in {
        "bash",
        "sh",
        "dash",
        "ksh",
        "zsh",
    }:
        return None

    args = argv[1:]
    index = 0
    while index < len(args):
        option = args[index].strip("'\"")
        if option == "--":
            return None
        if option in {"-O", "-o", "--init-file", "--rcfile"}:
            if index + 1 >= len(args):
                return InlineShellCommandAnalysis(
                    None, False, "Shell 解释器选项参数不完整"
                )
            index += 2
            continue
        has_command_string = option == "-c" or (
            option.startswith("-") and not option.startswith("--") and "c" in option[1:]
        )
        if has_command_string:
            if index + 1 >= len(args):
                return InlineShellCommandAnalysis(
                    None, False, "Shell -c 命令字符串缺失"
                )
            source = args[index + 1]
            if powershell_literals:
                source = _literal_powershell(source)
                if source is None:
                    return InlineShellCommandAnalysis(
                        None, False, "PowerShell 中的 Shell -c 参数不是静态字面量"
                    )
            return InlineShellCommandAnalysis(source)
        if option.startswith("-"):
            index += 1
            continue
        return None
    return None


_PYTHON_PROGRAM = re.compile(r"(?:python|pypy)(?:\d+(?:\.\d+)*)?")
_PYTHON_FLAGS = frozenset(
    {
        "-b",
        "-B",
        "-d",
        "-E",
        "-h",
        "--help",
        "-i",
        "-I",
        "-O",
        "-OO",
        "-P",
        "-q",
        "-R",
        "-s",
        "-S",
        "-u",
        "-v",
        "-V",
        "--version",
        "-x",
    }
)


def _python_script_operands(program: str, args: list[str]) -> _ScriptOperandAnalysis:
    index = 0
    while index < len(args):
        raw = args[index]
        option = raw.strip("'\"")
        if option == "--":
            return _ScriptOperandAnalysis(tuple(args[index + 1 : index + 2]))
        if option == "-" or option in {"-c", "-m"} or option.startswith(("-c", "-m")):
            return _ScriptOperandAnalysis()
        if option in {"-W", "-X", "--check-hash-based-pycs"}:
            if index + 1 >= len(args):
                return _ScriptOperandAnalysis(
                    complete=False, reason="Python 解释器选项参数不完整"
                )
            index += 2
            continue
        if option.startswith(("-W", "-X", "--check-hash-based-pycs=")):
            index += 1
            continue
        if program == "py" and re.fullmatch(r"-\d+(?:\.\d+)?(?:-\d+)?", option):
            index += 1
            continue
        if option in _PYTHON_FLAGS:
            index += 1
            continue
        if option.startswith("-"):
            return _ScriptOperandAnalysis(
                complete=False, reason=f"无法静态识别 Python 解释器选项: {option}"
            )
        return _ScriptOperandAnalysis((raw,))
    return _ScriptOperandAnalysis()


def _node_script_operands(args: list[str]) -> _ScriptOperandAnalysis:
    index = 0
    while index < len(args):
        raw = args[index]
        option = raw.strip("'\"")
        if option == "--":
            return _ScriptOperandAnalysis(tuple(args[index + 1 : index + 2]))
        if option == "-" or option in {"-e", "--eval", "-p", "--print"}:
            return _ScriptOperandAnalysis()
        if option.startswith(("--eval=", "--print=")):
            return _ScriptOperandAnalysis()
        if option in {"-v", "--version", "-h", "--help", "-c", "--check", "--watch"}:
            index += 1
            continue
        if option.startswith("-"):
            return _ScriptOperandAnalysis(
                complete=False, reason=f"无法静态识别 Node.js 解释器选项: {option}"
            )
        return _ScriptOperandAnalysis((raw,))
    return _ScriptOperandAnalysis()


def _script_interpreter_operands(argv: list[str]) -> _ScriptOperandAnalysis | None:
    program = _program_basename(argv[0])
    args = argv[1:]
    if program in {"bash", "sh", "dash", "ksh", "zsh"}:
        return _shell_script_operands(args)
    if program == "py" or _PYTHON_PROGRAM.fullmatch(program):
        return _python_script_operands(program, args)
    if program == "node":
        return _node_script_operands(args)
    return None


def _script_resource_analysis(
    argv: list[str], *, powershell_literals: bool = False
) -> CommandResourceAnalysis | None:
    operands = _script_interpreter_operands(argv)
    if operands is None:
        return None

    paths: list[str] = []
    for raw_path in operands.paths:
        if powershell_literals:
            path = _literal_powershell(raw_path)
            if path is None:
                return CommandResourceAnalysis(
                    complete=False,
                    reason="PowerShell 中的脚本路径不是静态字面量",
                )
            paths.append(path)
        else:
            paths.append(raw_path)

    result = _bash_file_result(paths, argv)
    if not operands.complete:
        return CommandResourceAnalysis(
            result.accesses,
            complete=False,
            reason=operands.reason,
        )
    return result


def _bash_file_operands(
    argv: list[str], *, skip_value_options: set[str] | None = None
) -> list[str] | None:
    operands: list[str] = []
    skip_next = False
    options_done = False
    for arg in argv[1:]:
        if skip_next:
            skip_next = False
            continue
        if not options_done and arg == "--":
            options_done = True
            continue
        if not options_done and arg in (skip_value_options or set()):
            skip_next = True
            continue
        if not options_done and arg.startswith("-"):
            continue
        operands.append(arg)
    if skip_next:
        return None
    return operands


def _grep_file_operands(argv: list[str]) -> list[str] | None:
    operands: list[str] = []
    option_files: list[str] = []
    pattern_supplied = False
    skip_next = False
    capture_next_file = False
    options_done = False
    value_options = {
        "-A",
        "-B",
        "-C",
        "--after-context",
        "--before-context",
        "--context",
        "-m",
        "--max-count",
        "-f",
        "--file",
        "--exclude",
        "--exclude-from",
        "--exclude-dir",
        "--include",
        "--label",
        "--binary-files",
        "-D",
        "--devices",
        "-d",
        "--directories",
    }
    for arg in argv[1:]:
        if skip_next:
            if capture_next_file:
                option_files.append(arg)
                capture_next_file = False
            skip_next = False
            continue
        if not options_done and arg == "--":
            options_done = True
            continue
        if not options_done and arg in {"-e", "--regexp"}:
            pattern_supplied = True
            skip_next = True
            continue
        if not options_done and (arg.startswith("-e") or arg.startswith("--regexp=")):
            pattern_supplied = True
            continue
        if not options_done and arg in {"-f", "--file", "--exclude-from"}:
            pattern_supplied = pattern_supplied or arg in {"-f", "--file"}
            skip_next = True
            capture_next_file = True
            continue
        if not options_done and arg.startswith("--file="):
            pattern_supplied = True
            option_files.append(arg.partition("=")[2])
            continue
        if not options_done and arg.startswith("--exclude-from="):
            option_files.append(arg.partition("=")[2])
            continue
        if not options_done and arg.startswith("-f") and len(arg) > 2:
            pattern_supplied = True
            option_files.append(arg[2:])
            continue
        if not options_done and arg in value_options:
            skip_next = True
            continue
        if not options_done and arg.startswith("-"):
            continue
        operands.append(arg)
    if skip_next:
        return None
    if pattern_supplied:
        return option_files + operands
    if not operands:
        return None
    return option_files + operands[1:]


def _analyze_bash(argv: list[str]) -> CommandResourceAnalysis:
    program = argv[0].lower()

    script_analysis = _script_resource_analysis(argv)
    if script_analysis is not None:
        return script_analysis

    if program == "printenv":
        if len(argv) < 2 or any(arg.startswith("-") for arg in argv[1:]):
            return CommandResourceAnalysis(
                complete=False, reason="动态或批量环境变量读取"
            )
        return CommandResourceAnalysis(
            tuple(_access(AccessKind.ENV_READ, name, argv) for name in argv[1:])
        )

    if program in {"cat", "file", "stat", "readlink", "realpath", "du"}:
        paths = _bash_file_operands(argv)
        if not paths:
            if program == "cat":
                return CommandResourceAnalysis()  # 无路径时只从 stdin 读取。
            if program == "du":
                paths = ["."]
            else:
                return CommandResourceAnalysis(
                    complete=False, reason=f"{program} 的输入路径不明确"
                )
        return _bash_file_result(paths, argv)

    if program in {"head", "tail"}:
        paths = _bash_file_operands(
            argv,
            skip_value_options={"-n", "--lines", "-c", "--bytes"},
        )
        if paths is None:
            return CommandResourceAnalysis(
                complete=False, reason=f"{program} 参数不完整"
            )
        return _bash_file_result(paths, argv)

    if program == "wc":
        if any(arg.startswith("--files0-from") for arg in argv[1:]):
            return CommandResourceAnalysis(
                complete=False, reason="wc 文件列表来源不明确"
            )
        paths = _bash_file_operands(argv)
        return _bash_file_result(paths or [], argv)

    if program in {"ls", "dir"}:
        paths = _bash_file_operands(
            argv,
            skip_value_options={
                "--block-size",
                "--color",
                "--format",
                "--sort",
                "--time",
                "--time-style",
            },
        )
        if paths is None:
            return CommandResourceAnalysis(
                complete=False, reason=f"{program} 参数不完整"
            )
        targets = paths or ["."]
        return _bash_file_result(targets, argv)

    if program in {"grep", "egrep", "fgrep"}:
        paths = _grep_file_operands(argv)
        if paths is None:
            return CommandResourceAnalysis(complete=False, reason="grep 搜索模式不明确")
        return _bash_file_result(paths, argv)

    return CommandResourceAnalysis()


def _analyze_powershell(argv: list[str]) -> CommandResourceAnalysis:
    program = argv[0].strip("'\"").lower()

    script_analysis = _script_resource_analysis(argv, powershell_literals=True)
    if script_analysis is not None:
        return script_analysis
    aliases = {
        "cat": "get-content",
        "gc": "get-content",
        "type": "get-content",
        "gi": "get-item",
        "gci": "get-childitem",
        "ls": "get-childitem",
        "dir": "get-childitem",
        "rvpa": "resolve-path",
        "sls": "select-string",
    }
    program = aliases.get(program, program)

    external_file_commands = {
        "file",
        "stat",
        "readlink",
        "realpath",
        "du",
        "head",
        "tail",
        "wc",
        "grep",
        "egrep",
        "fgrep",
    }
    if program in external_file_commands:
        normalized = [program]
        for arg in argv[1:]:
            if arg.startswith("-"):
                normalized.append(arg)
                continue
            literal = _literal_powershell(arg)
            if literal is None:
                return CommandResourceAnalysis(
                    complete=False, reason="PowerShell 外部命令路径不是静态字面量"
                )
            normalized.append(literal)
        return _analyze_bash(normalized)

    file_commands = {
        "get-content",
        "get-item",
        "get-childitem",
        "resolve-path",
        "test-path",
    }
    if program not in file_commands and program != "select-string":
        return CommandResourceAnalysis()

    raw_args = argv[1:]
    if program == "select-string" and not any(
        arg.lower() in {"-path", "-literalpath"} for arg in raw_args
    ):
        return CommandResourceAnalysis()

    values: list[str] = []
    skip_next = False
    for index, arg in enumerate(raw_args):
        lower = arg.lower()
        if skip_next:
            literal = _literal_powershell(arg)
            if literal is None:
                return CommandResourceAnalysis(
                    complete=False, reason="PowerShell 路径不是静态字面量"
                )
            values.append(literal)
            skip_next = False
            continue
        if lower in {"-path", "-literalpath"}:
            skip_next = True
            continue
        if arg.startswith("-"):
            continue
        if program == "select-string" and index == 0:
            continue  # pipeline form's first operand is the search pattern
        literal = _literal_powershell(arg)
        if literal is None:
            return CommandResourceAnalysis(
                complete=False, reason="PowerShell 路径不是静态字面量"
            )
        values.append(literal)
    if skip_next:
        return CommandResourceAnalysis(
            complete=False, reason="PowerShell 路径参数不完整"
        )

    if not values and program in {"get-childitem", "get-item"}:
        values = ["."]
    if not values and program == "get-content":
        return CommandResourceAnalysis()
    if not values:
        return CommandResourceAnalysis(
            complete=False, reason=f"{program} 的输入路径不明确"
        )

    accesses: list[ResourceAccess] = []
    for value in values:
        lower = value.lower()
        if lower.startswith("env:"):
            name = value[4:].lstrip("\\/")
            if not name or any(char in name for char in "*?[]"):
                return CommandResourceAnalysis(
                    complete=False, reason="批量环境变量读取"
                )
            accesses.append(_access(AccessKind.ENV_READ, name, argv))
        elif ":" in value and not (len(value) >= 2 and value[1] == ":"):
            return CommandResourceAnalysis(
                complete=False, reason="不支持的 PowerShell Provider"
            )
        else:
            accesses.append(_access(AccessKind.FILE_READ, value, argv))
    return CommandResourceAnalysis(tuple(accesses))


def analyze_command_resources(
    argv: list[str], dialect: ShellDialect
) -> CommandResourceAnalysis:
    if not argv:
        return CommandResourceAnalysis(complete=False, reason="空命令")
    selected = getattr(dialect, "value", dialect)
    if selected == "powershell":
        return _analyze_powershell(argv)
    return _analyze_bash(argv)
