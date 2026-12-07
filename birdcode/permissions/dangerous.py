from __future__ import annotations

import base64
import binascii
import re
import shlex
from typing import TYPE_CHECKING

from birdcode.git_filters import requests_signature_check

if TYPE_CHECKING:
    from birdcode.shell_analysis import ShellDialect

_DANGEROUS_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r":\(\)\{\s*:\|:&\s*\};:"), "fork bomb"),
]

_DELETE_PROGRAMS = frozenset(
    {"rm", "rmdir", "rd", "del", "erase", "remove-item"}
)
_RECURSIVE_FLAGS = frozenset(
    {"-r", "--recursive", "--recurse", "-recurse", "/s", "/s/"}
)
_FORCE_FLAGS = frozenset(
    {"-f", "--force", "-force", "/q", "/f", "/q/"}
)
_COMMAND_WRAPPERS = frozenset({"sudo", "command", "env"})
_POSIX_SHELLS = frozenset({"bash", "sh", "dash", "zsh", "ksh", "fish"})
_POWERSHELLS = frozenset({"powershell", "pwsh"})
_MAX_COMMAND_NESTING = 12
_POWERSHELL_COMMAND_OPTIONS = frozenset({"-command", "/command", "-c", "/c"})
_POWERSHELL_ENCODED_OPTIONS = frozenset(
    {
        "-encodedcommand",
        "/encodedcommand",
        "-e",
        "/e",
        "-en",
        "/en",
        "-ec",
        "/ec",
        "-enc",
        "/enc",
        "-enco",
        "-encod",
        "-encode",
        "-encoded",
    }
)
_ENV_OPTIONS_WITH_VALUE = frozenset(
    {"-u", "--unset", "-c", "--chdir", "-C"}
)
_SUDO_OPTIONS_WITH_VALUE = frozenset(
    {"-u", "--user", "-g", "--group", "-h", "--host", "-r", "--role", "-t", "--type"}
)
_BLOCK_DEVICE = re.compile(
    r"^/dev/(?:sd[a-z]+\d*|hd[a-z]+\d*|vd[a-z]+\d*|"
    r"xvd[a-z]+\d*|nvme\d+n\d+(?:p\d+)?|mmcblk\d+(?:p\d+)?|"
    r"dm-\d+|loop\d+)$",
    re.IGNORECASE,
)
_WINDOWS_BLOCK_DEVICE = re.compile(
    r"^//[.]/physicaldrive\d+$", re.IGNORECASE
)
_WINDOWS_VOLUME_ROOT = re.compile(r"^[a-z]:\\+$", re.IGNORECASE)
_WINDOWS_VOLUME_NAME = re.compile(r"^[a-z]:$", re.IGNORECASE)
_SHELL_SEPARATOR = re.compile(r"&&|\|\||[|;&\n]")
_REDIRECTION_TARGET = re.compile(r"(?:^|\s)(?:\d+)?>{1,2}\s*([^\s|;&]+)")


# These programs do not execute another program or expose a known write option.
_SAFE_READ_ONLY_PROGRAMS = frozenset({
    "ls", "dir", "pwd", "echo", "cat", "head", "tail", "wc",
    "which", "whereis", "whoami", "uname", "cal", "uptime", "free",
    "printenv", "stat", "readlink", "realpath", "basename", "dirname", "tr",
    "grep", "egrep", "fgrep", "true", "false",
})

_POWERSHELL_READ_ONLY_PROGRAMS = frozenset({
    "get-content", "get-item", "get-childitem", "get-location", "resolve-path",
    "test-path", "select-string", "measure-object", "sort-object", "format-list",
    "format-table", "out-string", "convertto-json", "write-output", "write-host",
})

_SAFE_EXACT_COMMANDS = frozenset({
    ("hostname",),
    ("date",),
    ("node", "-v"),
    ("npm", "-v"),
    ("python", "--version"),
    ("cargo", "--version"),
    ("rustc", "--version"),
    ("java", "-version"),
    ("java", "--version"),
})

_GIT_UNSAFE_READ_OPTIONS = frozenset({"--ext-diff", "--textconv"})
_GIT_UNSAFE_READ_PREFIXES = ("--output=",)


def _contains_all(args: list[str], required: frozenset[str]) -> bool:
    return required.issubset(args)


def _has_unsafe_git_read_option(args: list[str]) -> bool:
    return any(
        arg in _GIT_UNSAFE_READ_OPTIONS
        or arg == "--output"
        or arg.startswith(_GIT_UNSAFE_READ_PREFIXES)
        for arg in args
    )


def _is_safe_git_list_command(kind: str, args: list[str]) -> bool:
    if not args:
        return True

    if kind == "branch" and args == ["--show-current"]:
        return True

    list_flags = {"--list"}
    if kind == "tag":
        list_flags.add("-l")
    if not any(flag in args for flag in list_flags):
        return False

    allowed_flags = {
        "--list", "-l", "-a", "--all", "-r", "--remotes", "-v", "-vv",
        "--ignore-case", "--omit-empty", "--no-color",
    }
    allowed_prefixes = (
        "--color=", "--format=", "--sort=", "--contains=",
        "--no-contains=", "--merged=", "--no-merged=", "--points-at=",
        "--column=", "--no-column",
    )
    for arg in args:
        if not arg.startswith("-"):
            continue  # Pattern used with --list/-l.
        if arg in allowed_flags or arg.startswith(allowed_prefixes):
            continue
        return False
    return True


def _is_safe_git(args: list[str]) -> bool:
    if not args:
        return False

    no_optional_locks = False
    fsmonitor_disabled = False
    while args:
        if args[0] == "--no-optional-locks":
            no_optional_locks = True
            args = args[1:]
        elif args[:2] == ["-c", "core.fsmonitor=false"]:
            # This exact override disables a repository-selected executable.
            # No other config override is accepted by the read-only shortcut.
            fsmonitor_disabled = True
            args = args[2:]
        else:
            break
    if not args:
        return False

    subcommand, *rest = args
    if _has_unsafe_git_read_option(rest):
        return False
    if subcommand == "status":
        # status 可以刷新 index；显式禁用 optional locks 才可自动放行。
        return no_optional_locks and fsmonitor_disabled
    if subcommand in {"diff", "blame"}:
        # 同时禁止外部 diff 驱动和 textconv 过滤器执行任意程序。
        return fsmonitor_disabled and _contains_all(
            rest, frozenset({"--no-ext-diff", "--no-textconv"})
        )
    if subcommand in {"log", "show"}:
        # 执行时会禁用签名校验程序，但命令自己要求校验时保留它，需要审批。
        return _contains_all(
            rest, frozenset({"--no-ext-diff", "--no-textconv"})
        ) and not requests_signature_check(rest)
    if subcommand == "ls-files":
        return fsmonitor_disabled
    if subcommand == "rev-parse":
        return True
    if subcommand in {"branch", "tag"}:
        return _is_safe_git_list_command(subcommand, rest)
    if subcommand == "remote":
        return rest in ([], ["-v"], ["--verbose"])
    if subcommand == "stash":
        return rest == ["list"]
    return False


def _is_safe_go(args: list[str]) -> bool:
    if not args:
        return False
    subcommand, *rest = args
    if subcommand == "version":
        return True
    if subcommand != "env":
        return False
    return not any(arg in {"-w", "-u"} or "=" in arg for arg in rest)


def is_safe_argv(tokens: list[str], dialect: ShellDialect | None = None) -> bool:
    if not tokens:
        return False

    program = tokens[0].strip("'\"").lower()
    args = tokens[1:]
    normalized = (program, *args)

    if program in _SAFE_READ_ONLY_PROGRAMS:
        return True
    selected_dialect = getattr(dialect, "value", dialect)
    if (
        selected_dialect == "powershell"
        and program in _POWERSHELL_READ_ONLY_PROGRAMS
    ):
        return True
    if normalized in _SAFE_EXACT_COMMANDS:
        return True
    if program == "git":
        return _is_safe_git(args)
    if program == "go":
        return _is_safe_go(args)
    if program == "pip":
        return bool(args) and args[0] == "list"
    return False


def is_safe_command(command: str, dialect: ShellDialect | str | None = None) -> bool:
    """兼容入口：通过选定方言的 AST 判断整个 Shell 表达式。"""
    from birdcode.shell_analysis import ShellRisk, analyze_shell_command

    return analyze_shell_command(command, dialect).risk is ShellRisk.READ_ONLY


def _split_shell_commands(command: str) -> list[str]:
    """Split command lists/pipelines without treating quoted separators as syntax."""

    parts: list[str] = []
    start = 0
    quote = ""
    escaped = False
    index = 0
    while index < len(command):
        char = command[index]
        if escaped:
            escaped = False
            index += 1
            continue
        if quote:
            if char == "\\" and quote == '"':
                escaped = True
            elif char == quote:
                quote = ""
            index += 1
            continue
        if char in "'\"`":
            quote = char
            index += 1
            continue
        if command.startswith("&&", index) or command.startswith("||", index):
            parts.append(command[start:index])
            index += 2
            start = index
            continue
        if char in "|;&\n":
            parts.append(command[start:index])
            index += 1
            start = index
            continue
        index += 1
    parts.append(command[start:])
    return parts


def _tokenize(command: str) -> list[str]:
    try:
        return shlex.split(command, posix=False)
    except ValueError:
        # A malformed command is not silently classified as catastrophic.  The
        # normal shell parser still handles malformed input conservatively.
        return re.findall(r'''(?:[^\s"']+|"[^"]*"|'[^']*')+''', command)


def _program_name(value: str) -> str:
    normalized = value.strip().strip("'\"").replace("\\", "/")
    return normalized.rsplit("/", 1)[-1].casefold().removesuffix(".exe")


def _target_value(value: str) -> str:
    return value.strip().strip("'\"").replace("/", "\\")


def _is_posix_root(value: str) -> bool:
    return value.strip().strip("'\"") == "/"


def _is_windows_volume_root(value: str) -> bool:
    normalized = _target_value(value)
    normalized = re.sub(r"^\\\\\?\\", "", normalized)
    return _WINDOWS_VOLUME_ROOT.fullmatch(normalized) is not None


def _is_windows_volume_name(value: str) -> bool:
    return _WINDOWS_VOLUME_NAME.fullmatch(_target_value(value)) is not None


def _is_root_target(value: str) -> bool:
    return _is_posix_root(value) or _is_windows_volume_root(value)


def _is_block_device(value: str) -> bool:
    normalized = _target_value(value).replace("\\", "/")
    if _BLOCK_DEVICE.fullmatch(normalized):
        return True
    return _WINDOWS_BLOCK_DEVICE.fullmatch(normalized) is not None


def _flag_sets(tokens: list[str]) -> tuple[set[str], set[str]]:
    recursive: set[str] = set()
    force: set[str] = set()
    for token in tokens:
        normalized = token.strip("'\"").casefold()
        if normalized in _RECURSIVE_FLAGS:
            recursive.add(normalized)
        if normalized in _FORCE_FLAGS:
            force.add(normalized)
        if normalized.startswith("-") and not normalized.startswith("--"):
            short = normalized[1:]
            if "r" in short:
                recursive.add("-r")
            if "f" in short:
                force.add("-f")
    return recursive, force


def _non_option_targets(tokens: list[str]) -> list[str]:
    targets: list[str] = []
    options_ended = False
    for token in tokens[1:]:
        value = token.strip("'\"")
        if not options_ended and value == "--":
            options_ended = True
            continue
        if not options_ended and (
            value.startswith("-")
            or value.casefold() in {"/s", "/q", "/f", "/t"}
        ):
            continue
        targets.append(value)
    return targets


def _has_recursive_force_root_delete(tokens: list[str]) -> bool:
    if not tokens or _program_name(tokens[0]) not in _DELETE_PROGRAMS:
        return False
    recursive, force = _flag_sets(tokens)
    if not recursive or not force:
        return False
    return any(_is_root_target(target) for target in _non_option_targets(tokens))


def _has_filesystem_format(tokens: list[str]) -> bool:
    if not tokens:
        return False
    program = _program_name(tokens[0])
    targets = _non_option_targets(tokens)
    if program == "format":
        return any(
            _is_windows_volume_name(target) or _is_windows_volume_root(target)
            for target in targets
        )
    if program == "format-volume":
        return bool(targets)
    if program == "mkfs" or program.startswith("mkfs."):
        return any(_is_block_device(target) for target in targets)
    return False


def _has_direct_block_write(tokens: list[str]) -> bool:
    if not tokens:
        return False
    program = _program_name(tokens[0])
    if program not in {"dd", "write", "write-output", "set-content", "out-file"}:
        return False
    for token in tokens[1:]:
        key, separator, value = token.partition("=")
        if separator and key.casefold() in {"of", "output", "path", "literalpath"}:
            if _is_block_device(value):
                return True
    return False


def _has_recursive_root_permission_change(tokens: list[str]) -> bool:
    if not tokens:
        return False
    program = _program_name(tokens[0])
    recursive, _ = _flag_sets(tokens)
    targets = _non_option_targets(tokens)
    if program in {"chmod", "chown"}:
        return bool(recursive) and any(_is_root_target(target) for target in targets)
    if program == "icacls":
        has_recursive = any(token.strip("'\"").casefold() == "/t" for token in tokens)
        return has_recursive and any(_is_root_target(target) for target in targets)
    return False


def _unquote(value: str) -> str:
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
        return value[1:-1]
    return value


def _unwrap_wrapper(tokens: list[str], program: str) -> list[str]:
    """Return the wrapped argv after consuming wrapper options and assignments."""

    index = 1
    options_with_value = (
        _ENV_OPTIONS_WITH_VALUE if program == "env" else _SUDO_OPTIONS_WITH_VALUE
    )
    while index < len(tokens):
        value = _unquote(tokens[index])
        if value == "--":
            return tokens[index + 1 :]
        if program == "env" and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*=.*", value):
            index += 1
            continue
        if value in options_with_value:
            index += 2
            continue
        if value.startswith("--") and "=" in value:
            index += 1
            continue
        if value.startswith("-"):
            index += 1
            continue
        break
    return tokens[index:]


def unwrap_command_wrapper(argv: list[str] | tuple[str, ...]) -> list[str] | None:
    """Return the command run by ``sudo``/``command``/``env``; None if not wrapped."""

    if not argv or _program_name(argv[0]) not in _COMMAND_WRAPPERS:
        return None
    return _unwrap_wrapper(list(argv), _program_name(argv[0]))


def _normalize_powershell_scriptblock(payload: str) -> str:
    """Return the body of a literal ``& { ... }`` or ``. { ... }`` block."""

    normalized = _unquote(payload).strip()
    if normalized.startswith(("&", ".")):
        normalized = normalized[1:].lstrip()
    if normalized.startswith("{") and normalized.endswith("}"):
        normalized = normalized[1:-1].strip()
    return normalized


def _decode_powershell_command(value: str) -> str:
    encoded = _unquote(value).strip()
    if not encoded or len(encoded) > 1024 * 1024:
        raise ValueError("PowerShell EncodedCommand is empty or too large")
    try:
        raw = base64.b64decode(encoded, validate=True)
        if not raw or len(raw) % 2:
            raise ValueError("PowerShell EncodedCommand is not UTF-16LE")
        return raw.decode("utf-16-le", errors="strict")
    except (binascii.Error, UnicodeError, ValueError) as exc:
        raise ValueError("PowerShell EncodedCommand cannot be decoded") from exc


def _shell_payload(tokens: list[str], program: str) -> tuple[str | None, str | None]:
    """Extract a static nested command, returning an error for opaque forms."""

    for index, token in enumerate(tokens[1:], start=1):
        value = _unquote(token).casefold()
        if program in _POWERSHELLS:
            if value in _POWERSHELL_ENCODED_OPTIONS:
                if index + 1 >= len(tokens):
                    return None, "PowerShell EncodedCommand 缺少内容"
                try:
                    return _decode_powershell_command(tokens[index + 1]), None
                except ValueError:
                    return None, "PowerShell EncodedCommand 无法安全解析"
            if value not in _POWERSHELL_COMMAND_OPTIONS:
                continue
            if index + 1 >= len(tokens):
                return None, "PowerShell Command 缺少内容"
            payload = " ".join(tokens[index + 1 :])
            return _normalize_powershell_scriptblock(payload), None
        if value not in {"-c", "--command"} and not (
            value.startswith("-")
            and value.endswith("c")
            and set(value[1:]) <= {"i", "l", "c"}
        ):
            continue
        if index + 1 >= len(tokens):
            return None, "Shell -c 缺少命令内容"
        return _unquote(tokens[index + 1]), None
    return None, None

def _detect_tokens(tokens: list[str], depth: int) -> tuple[bool, str]:
    if not tokens:
        return False, ""
    if depth > _MAX_COMMAND_NESTING:
        return True, "命令包装层级过深，无法证明安全"

    program = _program_name(tokens[0])
    if program in _COMMAND_WRAPPERS:
        return _detect_tokens(_unwrap_wrapper(tokens, program), depth + 1)

    if program in _POSIX_SHELLS or program in _POWERSHELLS:
        payload, error = _shell_payload(tokens, program)
        if error is not None:
            return True, error
        if payload is not None:
            return _detect_builtin_catastrophe(payload, depth=depth + 1)
        return False, ""

    if _has_recursive_force_root_delete(tokens):
        return True, "递归强制删除根目录"
    if _has_filesystem_format(tokens):
        return True, "格式化磁盘"
    if _has_direct_block_write(tokens):
        return True, "直接写磁盘设备"
    if _has_recursive_root_permission_change(tokens):
        return True, "递归修改根目录权限"
    return False, ""


def _detect_builtin_catastrophe(
    command: str, *, depth: int = 0
) -> tuple[bool, str]:
    if depth > _MAX_COMMAND_NESTING:
        return True, "命令包装层级过深，无法证明安全"
    for segment in _split_shell_commands(command):
        tokens = _tokenize(segment)
        hit, reason = _detect_tokens(tokens, depth)
        if hit:
            return hit, reason

    for match in _REDIRECTION_TARGET.finditer(command):
        if _is_block_device(match.group(1)):
            return True, "直接写磁盘设备"
    return False, ""


class DangerousCommandDetector:


    def __init__(self, extra_patterns: list[tuple[str, str]] | None = None) -> None:
        self._patterns = list(_DANGEROUS_PATTERNS)
        if extra_patterns:
            for regex_str, reason in extra_patterns:
                self._patterns.append((re.compile(regex_str), reason))


    def detect(self, command: str) -> tuple[bool, str]:
        hit, reason = _detect_builtin_catastrophe(command)
        if hit:
            return hit, reason
        for pattern, reason in self._patterns:
            if pattern.search(command):
                return True, reason
        return False, ""
