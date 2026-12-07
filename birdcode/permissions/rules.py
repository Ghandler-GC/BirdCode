from __future__ import annotations

import ast
import difflib
import json
import os
import re
import shutil
from dataclasses import dataclass, replace
from fnmatch import fnmatch
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

import yaml

from birdcode.locking import state_file_lock
from birdcode.path_security import (
    absolute_path,
    ensure_no_link_components,
    is_link_like,
    secure_atomic_write_text,
    secure_read_text,
)

if TYPE_CHECKING:
    from birdcode.shell_analysis import ShellAnalysis, ShellAst, ShellDialect

Effect = Literal["allow", "deny"]
PolicyEffect = Literal["allow", "deny", "ask"]
ExecDecision = Literal["allow", "prompt", "forbidden"]

_RULE_RE = re.compile(r"^(\w+)\((.+)\)$")
_MAX_POLICY_BYTES = 1024 * 1024
_MAX_PREFIX_TOKENS = 128
_MAX_TOKEN_LENGTH = 4096

_CONTENT_FIELDS: dict[str, str] = {
    "Bash": "command",
    "ReadFile": "file_path",
    "WriteFile": "file_path",
    "EditFile": "file_path",
    "Glob": "pattern",
    "Grep": "pattern",
}

_PATH_FIELDS: dict[str, tuple[str, ...]] = {
    "ReadFile": ("file_path",),
    "WriteFile": ("file_path",),
    "EditFile": ("file_path",),
    "Glob": ("path",),
    "Grep": ("path",),
}


@dataclass(frozen=True)
class Rule:
    tool_name: str
    pattern: str
    effect: Effect

    def matches(self, tool_name: str, content: str) -> bool:
        if self.tool_name != tool_name:
            return False
        return fnmatch(content, self.pattern)


def _program_name(value: str) -> str:
    name = Path(value.strip("'\"")).name.lower()
    return name.removesuffix(".exe")


def _is_path_qualified(value: str) -> bool:
    return "/" in value or "\\" in value


def _canonical_path(value: str | Path) -> str:
    return os.path.normcase(str(Path(value).expanduser().resolve(strict=False)))


@dataclass(frozen=True)
class HostExecutable:
    """将前缀规则约束到指定名称和宿主文件或目录。"""

    name: str
    paths: tuple[str, ...]

    def matches(self, invoked_as: str) -> bool:
        if _program_name(invoked_as) != _program_name(self.name):
            return False
        resolved = shutil.which(invoked_as)
        if resolved is None:
            candidate = Path(invoked_as).expanduser()
            if not candidate.is_file():
                return False
            resolved = str(candidate)
        executable = Path(resolved).expanduser().resolve(strict=False)
        executable_key = _canonical_path(executable)
        for configured in self.paths:
            allowed = Path(configured).expanduser().resolve(strict=False)
            if allowed.is_dir():
                if _canonical_path(executable.parent) == _canonical_path(allowed):
                    return True
            elif executable_key == _canonical_path(allowed):
                return True
        return False


@dataclass(frozen=True)
class PrefixRule:
    pattern: tuple[str, ...]
    decision: ExecDecision
    host_executable: HostExecutable | None = None
    # Match the whole command, not just its leading words. Rules saved from an
    # "always allow" answer are exact: they cover the command the user saw.
    exact: bool = False

    def matches(self, shell_ast: ShellAst | None) -> bool:
        argv = _single_static_command_argv(shell_ast)
        return argv is not None and self.matches_argv(argv)

    def matches_argv(self, argv: tuple[str, ...]) -> bool:
        """Match the static leading words of one command the shell will run."""
        if len(argv) < len(self.pattern):
            return False
        if self.exact and len(argv) != len(self.pattern):
            return False
        if argv[1 : len(self.pattern)] != self.pattern[1:]:
            return False
        program = argv[0]
        if program != self.pattern[0]:
            # 限制类规则同样拦截用路径调用的同名程序（如 /usr/bin/git）；
            # 放行规则仍要求逐字匹配，避免把授权扩大到其他可执行文件。
            if (
                self.decision == "allow"
                or not _is_path_qualified(program)
                or _is_path_qualified(self.pattern[0])
                or _program_name(program) != _program_name(self.pattern[0])
            ):
                return False
        if self.host_executable is not None:
            return self.host_executable.matches(program)
        return True


PolicyRule = Rule | PrefixRule


def _single_static_command_argv(shell_ast: ShellAst | None) -> tuple[str, ...] | None:
    if shell_ast is None or len(shell_ast.commands) != 1:
        return None
    if shell_ast.redirections or shell_ast.constructs:
        return None
    command = shell_ast.commands[0]
    if command.dynamic or not command.argv:
        return None
    if command.text.strip() != shell_ast.source.strip():
        return None
    return command.argv


def _nested_shells_have_static_structure(
    shell_analysis: ShellAnalysis | None,
) -> bool:
    """Reject inline Shell syntax that a legacy text rule cannot bind safely."""
    if shell_analysis is None:
        return False
    for nested in shell_analysis.nested_shells:
        if _single_static_command_argv(nested.ast) is None:
            return False
        if not _nested_shells_have_static_structure(nested):
            return False
    return True


_MAX_INVOCATION_DEPTH = 12


@dataclass(frozen=True)
class _ShellInvocation:
    """One command the shell will run, as a rule would see it on its own."""

    argv: tuple[str, ...]
    """Leading words without expansions; later words cannot be matched."""
    text: str
    normalized_text: str
    """Program basename and words joined by single spaces, for legacy denies."""

    @classmethod
    def build(
        cls, argv: tuple[str, ...], static_argc: int, text: str
    ) -> _ShellInvocation:
        words = list(argv)
        if words:
            words[0] = words[0].replace("\\", "/").rsplit("/", 1)[-1]
        return cls(argv[:static_argc], text, " ".join(words))

    def matches_legacy(self, rule: Rule) -> bool:
        if rule.matches("Bash", self.text):
            return True
        # 旧版文本规则只在拒绝时放宽到规范化形式（/bin/rm、制表符分隔等），
        # 放行仍要求原文匹配。
        return rule.effect == "deny" and rule.matches("Bash", self.normalized_text)


def _shell_invocations(shell_analysis: ShellAnalysis | None) -> list[_ShellInvocation]:
    """Collect every command, including nested ``-c`` shells and wrapped commands."""
    invocations: list[_ShellInvocation] = []
    _collect_analysis_invocations(shell_analysis, invocations, depth=0)
    return invocations


def _collect_analysis_invocations(
    analysis: ShellAnalysis | None,
    invocations: list[_ShellInvocation],
    *,
    depth: int,
) -> None:
    if analysis is None or depth > _MAX_INVOCATION_DEPTH:
        return
    if analysis.ast is not None:
        for command in analysis.ast.commands:
            if command.static_argc is not None:
                static_argc = command.static_argc
            else:
                static_argc = 0 if command.dynamic else len(command.argv)
            _collect_command_invocations(
                command.argv, static_argc, command.text, invocations, depth=depth
            )
    for nested in analysis.nested_shells:
        _collect_analysis_invocations(nested, invocations, depth=depth + 1)


def _collect_command_invocations(
    argv: tuple[str, ...],
    static_argc: int,
    text: str,
    invocations: list[_ShellInvocation],
    *,
    depth: int,
) -> None:
    from birdcode.permissions.dangerous import unwrap_command_wrapper
    from birdcode.permissions.resources import analyze_inline_shell_command
    from birdcode.shell_analysis import ShellDialect, analyze_shell_command

    invocations.append(_ShellInvocation.build(argv, static_argc, text))
    if depth >= _MAX_INVOCATION_DEPTH:
        return
    unwrapped = unwrap_command_wrapper(argv[:static_argc])
    if not unwrapped:
        return
    # 只展开静态部分里的包装命令；被包装的命令同样按单独执行时的规则判断。
    wrapped = tuple(unwrapped) + argv[static_argc:]
    wrapped_static = len(unwrapped)
    _collect_command_invocations(
        wrapped, wrapped_static, " ".join(wrapped), invocations, depth=depth + 1
    )
    if wrapped_static < len(wrapped):
        return
    # 直接出现的 bash -c 已由 Shell 分析展开；env/sudo 包装后的需要在此解析。
    inline = analyze_inline_shell_command(list(wrapped))
    if inline is not None and inline.complete and inline.source is not None:
        _collect_analysis_invocations(
            analyze_shell_command(inline.source, ShellDialect.BASH),
            invocations,
            depth=depth + 1,
        )


def _strictest_restriction(effects: list[PolicyEffect | None]) -> PolicyEffect | None:
    if "deny" in effects:
        return "deny"
    if "ask" in effects:
        return "ask"
    return None


def build_shell_prefix_rule(
    command: str, dialect: ShellDialect, *, exact: bool = True
) -> PrefixRule | None:
    """仅为单个、静态、无重定向的完整 Shell 命令创建规则。

    默认是精确规则：用户批准的是这条完整命令，追加参数（如 ``--force``）
    或路径后不再匹配。
    """
    from birdcode.shell_analysis import analyze_shell_command

    analysis = analyze_shell_command(command, dialect)
    argv = _single_static_command_argv(analysis.ast)
    if argv is None or not _nested_shells_have_static_structure(analysis):
        return None
    return PrefixRule(pattern=argv, decision="allow", exact=exact)


def _literal_string(node: ast.AST, field: str) -> str:
    try:
        value = ast.literal_eval(node)
    except (ValueError, TypeError, SyntaxError) as exc:
        raise ValueError(f"{field} 必须是字符串字面量") from exc
    if not isinstance(value, str) or not value:
        raise ValueError(f"{field} 必须是非空字符串")
    return value


def _literal_string_list(node: ast.AST, field: str) -> tuple[str, ...]:
    try:
        value = ast.literal_eval(node)
    except (ValueError, TypeError, SyntaxError) as exc:
        raise ValueError(f"{field} 必须是字符串列表") from exc
    if not isinstance(value, (list, tuple)) or not value:
        raise ValueError(f"{field} 必须是非空字符串列表")
    if not all(isinstance(item, str) and item for item in value):
        raise ValueError(f"{field} 只能包含非空字符串")
    if len(value) > _MAX_PREFIX_TOKENS:
        raise ValueError(f"{field} token 数超过上限")
    if any(len(item) > _MAX_TOKEN_LENGTH for item in value):
        raise ValueError(f"{field} token 长度超过上限")
    return tuple(value)


def _keyword_arguments(call: ast.Call, allowed: set[str]) -> dict[str, ast.AST]:
    if any(keyword.arg is None for keyword in call.keywords):
        raise ValueError("规则不允许 **kwargs")
    names = [str(keyword.arg) for keyword in call.keywords]
    if len(names) != len(set(names)):
        raise ValueError("规则参数不能重复")
    unknown = set(names) - allowed
    if unknown:
        raise ValueError(f"未知规则参数: {', '.join(sorted(unknown))}")
    return {str(keyword.arg): keyword.value for keyword in call.keywords}


def _parse_host_executable(node: ast.AST) -> HostExecutable:
    if not isinstance(node, ast.Call):
        raise ValueError("host_executable 必须是函数调用")
    if not isinstance(node.func, ast.Name) or node.func.id != "host_executable":
        raise ValueError("只允许 host_executable(...) 约束")
    if len(node.args) > 1:
        raise ValueError("host_executable 最多接受一个位置参数")
    keywords = _keyword_arguments(node, {"name", "paths"})
    if node.args and "name" in keywords:
        raise ValueError("host_executable 的 name 不能重复")
    name_node = node.args[0] if node.args else keywords.get("name")
    paths_node = keywords.get("paths")
    if name_node is None or paths_node is None:
        raise ValueError("host_executable 需要 name 和 paths")
    paths = _literal_string_list(paths_node, "host_executable.paths")
    if any(not Path(path).expanduser().is_absolute() for path in paths):
        raise ValueError("host_executable.paths 必须使用绝对路径")
    return HostExecutable(
        name=_literal_string(name_node, "host_executable.name"),
        paths=paths,
    )


def parse_exec_policy(source: str) -> list[PrefixRule]:
    """安全解析 .rules DSL；只读取字面量，绝不 eval。"""
    if len(source.encode("utf-8")) > _MAX_POLICY_BYTES:
        raise ValueError("规则文件超过大小上限")
    try:
        module = ast.parse(source, mode="exec")
    except SyntaxError as exc:
        raise ValueError(f"无效的 exec policy 语法: {exc.msg}") from exc

    rules: list[PrefixRule] = []
    for statement in module.body:
        if not isinstance(statement, ast.Expr) or not isinstance(
            statement.value, ast.Call
        ):
            raise ValueError(".rules 只能包含 prefix_rule(...) 调用")
        call = statement.value
        if not isinstance(call.func, ast.Name) or call.func.id != "prefix_rule":
            raise ValueError(".rules 只支持 prefix_rule(...) ")
        if call.args:
            raise ValueError("prefix_rule 只接受关键字参数")
        keywords = _keyword_arguments(
            call, {"pattern", "decision", "host_executable", "exact"}
        )
        pattern_node = keywords.get("pattern")
        decision_node = keywords.get("decision")
        if pattern_node is None or decision_node is None:
            raise ValueError("prefix_rule 需要 pattern 和 decision")
        decision_text = _literal_string(decision_node, "decision")
        if decision_text not in {"allow", "prompt", "forbidden"}:
            raise ValueError("decision 必须是 allow、prompt 或 forbidden")
        decision = cast(ExecDecision, decision_text)
        host_node = keywords.get("host_executable")
        exact_node = keywords.get("exact")
        exact = False
        if exact_node is not None:
            try:
                exact = ast.literal_eval(exact_node)
            except (ValueError, TypeError, SyntaxError) as exc:
                raise ValueError("exact 必须是 True 或 False") from exc
            if not isinstance(exact, bool):
                raise ValueError("exact 必须是 True 或 False")
        rules.append(
            PrefixRule(
                pattern=_literal_string_list(pattern_node, "pattern"),
                decision=decision,
                host_executable=(
                    _parse_host_executable(host_node) if host_node is not None else None
                ),
                exact=exact,
            )
        )
    return rules


def parse_rule(raw: str, effect: Effect) -> Rule:
    m = _RULE_RE.match(raw.strip())
    if not m:
        raise ValueError(f"无效的规则语法: {raw}")
    return Rule(tool_name=m.group(1), pattern=m.group(2), effect=effect)


def extract_content(tool_name: str, arguments: dict[str, Any]) -> str:
    field = _CONTENT_FIELDS.get(tool_name)
    if field is None:
        return ""
    return str(arguments.get(field, ""))


def extract_path_targets(tool_name: str, arguments: dict[str, Any]) -> list[str]:
    return [
        str(arguments[field])
        for field in _PATH_FIELDS.get(tool_name, ())
        if arguments.get(field) not in (None, "")
    ]


def _managed_root(path: Path) -> Path:
    candidate = absolute_path(path)
    for parent in candidate.parents:
        if parent.name == ".birdcode":
            return parent.parent
    return candidate.parent


class InvalidRulesError(ValueError):
    """An existing rule file could not be loaded in its entirety."""


class PermissionRulesChangedError(ValueError):
    """Full-access changes need a user review before restricted execution."""


def _effective_yaml_path(path: Path) -> Path:
    """Read the former filename until the canonical file has been created."""
    legacy_name = {"rules.yaml": "permissions.yaml", "rules.local.yaml": "permissions.local.yaml"}.get(path.name)
    if legacy_name is not None and not os.path.lexists(path):
        legacy = path.with_name(legacy_name)
        if os.path.lexists(legacy):
            return legacy
    return path


def _load_rules_file(path: Path) -> list[Rule]:
    try:
        content = secure_read_text(path, root=_managed_root(path))
        raw = yaml.safe_load(content)
    except FileNotFoundError:
        return []
    except (yaml.YAMLError, OSError, UnicodeError) as exc:
        raise InvalidRulesError(f"Unable to load permission rules: {path}") from exc
    if raw is None:
        if all(not line.strip() or line.lstrip().startswith("#") for line in content.splitlines()):
            return []
        raise InvalidRulesError(f"Permission rules must be a list: {path}")
    if not isinstance(raw, list):
        raise InvalidRulesError(f"Permission rules must be a list: {path}")
    rules: list[Rule] = []
    for entry in raw:
        if not isinstance(entry, dict):
            raise InvalidRulesError(f"Invalid permission rule: {path}")
        rule_str = entry.get("rule", "")
        effect = entry.get("effect", "")
        if effect not in ("allow", "deny") or not isinstance(rule_str, str):
            raise InvalidRulesError(f"Invalid permission rule: {path}")
        try:
            rules.append(parse_rule(rule_str, effect))
        except ValueError as exc:
            raise InvalidRulesError(f"Invalid permission rule: {path}") from exc
    return rules


def _load_exec_rules_file(path: Path) -> list[PrefixRule]:
    try:
        return parse_exec_policy(
            secure_read_text(
                path,
                root=_managed_root(path),
                max_bytes=_MAX_POLICY_BYTES,
            )
        )
    except FileNotFoundError:
        return []
    except (OSError, UnicodeError, ValueError) as exc:
        raise InvalidRulesError(f"Unable to load execution rules: {path}") from exc


def _load_exec_rules_dir(
    path: Path | None, *, exclude: Path | None = None
) -> list[PrefixRule]:
    if path is None:
        return []
    excluded = _canonical_path(exclude) if exclude is not None else None
    rules: list[PrefixRule] = []
    try:
        ensure_no_link_components(
            path, root=_managed_root(path), allow_missing=False
        )
        candidates = sorted(path.glob("*.rules"))
    except FileNotFoundError:
        return []
    except OSError as exc:
        raise InvalidRulesError(f"Unable to load rules directory: {path}") from exc
    for candidate in candidates:
        if is_link_like(candidate):
            raise InvalidRulesError(f"Rule file cannot be a link: {candidate}")
        if excluded is not None and _canonical_path(candidate) == excluded:
            continue
        rules.extend(_load_exec_rules_file(candidate))
    return rules


def _prefix_rule_effect(decision: ExecDecision) -> PolicyEffect:
    if decision == "prompt":
        return "ask"
    if decision == "forbidden":
        return "deny"
    return "allow"


def format_policy_rule(rule: PolicyRule) -> str:
    if isinstance(rule, Rule):
        return f"{rule.tool_name}({rule.pattern}) → {rule.effect}"
    prefix = json.dumps(list(rule.pattern), ensure_ascii=False)
    if rule.exact:
        prefix += "（精确）"
    host = ""
    if rule.host_executable is not None:
        host = f", host={rule.host_executable.name}"
    return f"prefix_rule({prefix}{host}) → {rule.decision}"


def _serialize_prefix_rules(rules: list[PrefixRule]) -> str:
    blocks: list[str] = []
    for rule in rules:
        lines = [
            "prefix_rule(",
            f"    pattern = {json.dumps(list(rule.pattern), ensure_ascii=False)},",
            f"    decision = {json.dumps(rule.decision)},",
        ]
        if rule.exact:
            lines.append("    exact = True,")
        if rule.host_executable is not None:
            lines.extend(
                [
                    "    host_executable = host_executable(",
                    f"        {json.dumps(rule.host_executable.name, ensure_ascii=False)},",
                    (
                        "        paths = "
                        f"{json.dumps(list(rule.host_executable.paths), ensure_ascii=False)},"
                    ),
                    "    ),",
                ]
            )
        lines.append(")")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks) + ("\n" if blocks else "")


class RuleEngine:
    def __init__(
        self,
        user_rules_path: Path | None = None,
        project_rules_path: Path | None = None,
        local_rules_path: Path | None = None,
    ) -> None:
        # ``user_rules_path`` remains in the constructor for callers/plugins
        # written against the old API.  Project permissions are intentionally
        # self-contained now: a user-level rules file must not affect the
        # authorization decision for the current project.
        del user_rules_path
        self._project_path = project_rules_path
        self._local_path = local_rules_path
        self._project_exec_dir = (
            project_rules_path.parent / "rules"
            if project_rules_path is not None
            else None
        )
        self._local_exec_path = (
            local_rules_path.parent / "rules" / "auto.rules"
            if local_rules_path is not None
            else None
        )

    @property
    def project_root(self) -> Path | None:
        """Return the configured project root when paths use .birdcode layout."""

        for path in (self._local_path, self._project_path):
            if path is not None and path.parent.name == ".birdcode":
                return path.parent.parent.resolve(strict=False)
        return None

    def derive_for_worktree(self, worktree_root: str | Path) -> RuleEngine:
        """Use the checkout's shared rules while retaining source-local policy."""

        root = Path(worktree_root)
        return RuleEngine(
            project_rules_path=root / ".birdcode" / "rules.yaml",
            local_rules_path=self._local_path,
        )

    def _load_tiers(self) -> list[list[PolicyRule]]:
        project_rules: list[PolicyRule] = []
        if self._project_path:
            project_rules.extend(_load_rules_file(_effective_yaml_path(self._project_path)))
        project_rules.extend(
            _load_exec_rules_dir(self._project_exec_dir, exclude=self._local_exec_path)
        )

        local_rules: list[PolicyRule] = []
        if self._local_path:
            local_rules.extend(_load_rules_file(_effective_yaml_path(self._local_path)))
        if self._local_exec_path is not None:
            # auto.rules only holds "always allow" answers, which cover the
            # approved command exactly; entries written before rules carried
            # ``exact`` are read the same way.
            local_rules.extend(
                replace(rule, exact=True)
                for rule in _load_exec_rules_file(self._local_exec_path)
            )
        # More-specific project-local rules must win over shared project
        # rules.  ``auto.rules`` is excluded from the project tier and loaded
        # as part of the local tier below.
        return [local_rules, project_rules]

    def snapshot_sources(self) -> dict[str, str]:
        paths = {path for path in (self._project_path, self._local_path, self._local_exec_path) if path is not None}
        for path in tuple(paths):
            if path.name in {"rules.yaml", "rules.local.yaml"}:
                paths.add(path.with_name(path.name.replace("rules", "permissions", 1)))
        if self._project_exec_dir is not None:
            paths.update(self._project_exec_dir.glob("*.rules"))
        snapshot = {}
        for path in sorted(paths):
            if os.path.lexists(path):
                snapshot[str(path)] = secure_read_text(path, root=_managed_root(path), max_bytes=_MAX_POLICY_BYTES)
        return snapshot

    @staticmethod
    def source_diff(before: dict[str, str], after: dict[str, str]) -> str:
        changes = []
        for path in sorted(before.keys() | after.keys()):
            if before.get(path) == after.get(path):
                continue
            diff = "\n".join(difflib.unified_diff(
                before.get(path, "").splitlines(), after.get(path, "").splitlines(),
                fromfile=path + " (before)", tofile=path + " (after)", lineterm="",
            ))
            changes.append(diff or f"{'added' if path in after else 'removed'}: {path}")
        return "\n".join(changes)

    def evaluate(
        self,
        tool_name: str,
        content: str,
        *,
        shell_analysis: ShellAnalysis | None = None,
    ) -> PolicyEffect | None:
        try:
            tiers = self._load_tiers()
        except InvalidRulesError:
            return "deny"
        ordered = [rule for rules in tiers for rule in reversed(rules)]
        effect = self._evaluate_whole_command(
            ordered, tool_name, content, shell_analysis
        )
        if tool_name != "Bash" or effect == "deny":
            return effect
        # 放行规则只授权单条静态命令；禁止/确认规则则对组合命令、嵌套 Shell
        # 和包装命令里的每条子命令生效，取最严格的结果（与 Codex 的
        # check_multiple 一致）。每条子命令按它单独执行时的规则优先级判断，
        # 因此本地 allow 仍可覆盖项目级 forbidden。
        restriction = _strictest_restriction(
            [
                self._evaluate_invocation(ordered, invocation)
                for invocation in _shell_invocations(shell_analysis)
            ]
        )
        return restriction or effect

    @staticmethod
    def _evaluate_invocation(
        ordered: list[PolicyRule], invocation: _ShellInvocation
    ) -> PolicyEffect | None:
        for rule in ordered:
            if isinstance(rule, Rule):
                if invocation.matches_legacy(rule):
                    return rule.effect
            elif rule.matches_argv(invocation.argv):
                return _prefix_rule_effect(rule.decision)
        return None

    @staticmethod
    def _evaluate_whole_command(
        ordered: list[PolicyRule],
        tool_name: str,
        content: str,
        shell_analysis: ShellAnalysis | None,
    ) -> PolicyEffect | None:
        for rule in ordered:
            if isinstance(rule, Rule):
                if not rule.matches(tool_name, content):
                    continue
                # Legacy YAML rules match the raw command text.  A raw-text
                # allow must not authorize shell syntax that was not
                # represented by the matched command itself (for example
                # redirections, command lists, or expansions).  The AST is
                # therefore a mandatory second gate for Bash allows.  A
                # legacy deny remains text-based so it can still fail
                # closed when parsing is unavailable or incomplete.
                if tool_name == "Bash" and rule.effect == "allow":
                    ast = shell_analysis.ast if shell_analysis is not None else None
                    if (
                        _single_static_command_argv(ast) is None
                        or not _nested_shells_have_static_structure(shell_analysis)
                    ):
                        continue
                return rule.effect
            elif tool_name == "Bash" and rule.matches(
                shell_analysis.ast if shell_analysis is not None else None
            ):
                if rule.decision == "allow" and not _nested_shells_have_static_structure(
                    shell_analysis
                ):
                    continue
                return _prefix_rule_effect(rule.decision)
        return None

    def append_local_rule(self, rule: Rule) -> bool:
        if self._local_path is None:
            return False
        try:
            with state_file_lock(self._local_path):
                existing = _load_rules_file(_effective_yaml_path(self._local_path))
                existing.append(rule)
                entries = [
                    {"rule": f"{r.tool_name}({r.pattern})", "effect": r.effect}
                    for r in existing
                ]
                secure_atomic_write_text(
                    self._local_path,
                    yaml.dump(entries, allow_unicode=True),
                    root=_managed_root(self._local_path),
                )
        except (OSError, InvalidRulesError, UnicodeError):
            return False
        return True

    def append_local_prefix_rule(self, rule: PrefixRule) -> bool:
        if self._local_exec_path is None:
            return False
        try:
            with state_file_lock(self._local_exec_path):
                existing = _load_exec_rules_file(self._local_exec_path)
                if os.path.lexists(self._local_exec_path) and not existing:
                    if secure_read_text(
                        self._local_exec_path,
                        root=_managed_root(self._local_exec_path),
                    ).strip():
                        return False
                if rule in existing:
                    return True
                existing.append(rule)
                secure_atomic_write_text(
                    self._local_exec_path,
                    _serialize_prefix_rules(existing),
                    root=_managed_root(self._local_exec_path),
                )
        except (OSError, UnicodeError, InvalidRulesError):
            return False
        return True

    def clear_local_rules(self) -> bool:
        configured = False
        for path in (self._local_path, self._local_exec_path):
            if path is None:
                continue
            configured = True
            if os.path.lexists(_effective_yaml_path(path)):
                try:
                    with state_file_lock(path):
                        if os.path.lexists(_effective_yaml_path(path)):
                            secure_atomic_write_text(path, "", root=_managed_root(path))
                except OSError:
                    return False
        return configured


def escape_glob(value: str) -> str:
    """``value`` as an fnmatch pattern that matches only ``value`` itself."""
    return "".join(f"[{char}]" if char in "*?[" else char for char in value)
