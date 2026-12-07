from __future__ import annotations

import os
import re
from collections.abc import Iterable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from birdcode.permissions.dangerous import DangerousCommandDetector
from birdcode.permissions.mcp_policy import MCPToolPolicy
from birdcode.permissions.modes import DecisionEffect, PermissionMode, mode_decide
from birdcode.permissions.protected import (
    is_exact_project_hook_config_path,
    is_protected_rule_path,
    shell_may_modify_protected_rules,
)
from birdcode.permissions.resources import AccessKind, is_sensitive_environment
from birdcode.permissions.rules import RuleEngine, extract_content, extract_path_targets
from birdcode.permissions.sandbox import PathSandbox
from birdcode.permissions.unconfirmed import UnconfirmedOperations
from birdcode.permissions.workspace_destructive import destructive_workspace_reason
from birdcode.shell_analysis import (
    ShellDialect,
    ShellRisk,
    analyze_shell_command,
    default_shell_dialect,
    shell_environment,
)
from birdcode.tools.base import Tool, ToolExecutionContext

if TYPE_CHECKING:
    from birdcode.sandbox import SandboxManager

_PLAN_MODE_ALLOWED_TOOLS = frozenset({"Agent", "ToolSearch", "AskUserQuestion", "ExitPlanMode"})
# Modes in which an enforced OS sandbox, not a read-only proof, bounds Shell.
_SANDBOXED_SHELL_MODES = frozenset({PermissionMode.DEFAULT, PermissionMode.ACCEPT_EDITS})


@dataclass
class Decision:
    effect: DecisionEffect
    reason: str
    execution_context: ToolExecutionContext | None = None
    persistence_allowed: bool = True


DEFAULT_APPROVAL_TTL_SECONDS = 1800



def _tool_resource_reads(tool: Any, arguments: dict[str, Any]) -> list[tuple[str, bool]]:
    """``tool.read_resources(arguments)``: (path, contained) pairs, fail closed."""
    reads = getattr(type(tool), "read_resources", None)
    if not callable(reads):
        return []
    try:
        result = tool.read_resources(arguments)
    except Exception:
        return [("<unresolved>", False)]
    if not isinstance(result, list):
        return [("<unresolved>", False)]
    return [
        (str(item[0]), item[1] is True)
        if isinstance(item, tuple) and len(item) == 2
        else ("<unresolved>", False)
        for item in result
    ]

class PermissionChecker:


    def __init__(
        self,
        detector: DangerousCommandDetector,
        sandbox: PathSandbox,
        rule_engine: RuleEngine,
        mode: PermissionMode = PermissionMode.DEFAULT,
        shell_dialect: ShellDialect | str | None = None,
        mcp_policy: MCPToolPolicy | None = None,
        sandbox_manager: SandboxManager | None = None,
        control_roots: Iterable[str | Path] | None = None,
        parent_checker: PermissionChecker | None = None,
        mode_ceiling: PermissionMode | None = None,
    ) -> None:
        self.detector = detector
        self.sandbox = sandbox
        self.rule_engine = rule_engine
        # How long an approval request stays valid; set from configuration.
        self.approval_ttl_seconds: int = DEFAULT_APPROVAL_TTL_SECONDS
        # Side-effecting calls whose outcome is unknown; the runtime attaches
        # the session's record. Repeating one needs a fresh approval.
        self.unconfirmed_operations: UnconfirmedOperations | None = None
        self._mode = mode
        self.parent_checker = parent_checker
        self.mode_ceiling = mode_ceiling
        self.shell_dialect = ShellDialect(shell_dialect or default_shell_dialect())
        self.mcp_policy = mcp_policy or MCPToolPolicy()
        self.sandbox_manager = sandbox_manager
        self.control_roots = tuple(
            dict.fromkeys(
                Path(root).expanduser().resolve(strict=False)
                for root in (control_roots or (sandbox.project_root,))
            )
        )
        self.plan_file_path: str = ""

    @property
    def mode(self) -> PermissionMode:
        from birdcode.permissions.child_policy import derive_child_permission_settings

        mode = self._mode
        for ceiling in self.permission_ceilings():
            mode = derive_child_permission_settings(ceiling, None, mode).mode
        return mode

    @mode.setter
    def mode(self, mode: PermissionMode) -> None:
        self._mode = PermissionMode(mode)

    def permission_ceilings(self) -> tuple[PermissionMode, ...]:
        return (
            *((self.parent_checker.mode,) if self.parent_checker is not None else ()),
            *((self.mode_ceiling,) if self.mode_ceiling is not None else ()),
        )

    def validate_mode(self, mode: PermissionMode) -> None:
        from birdcode.permissions.child_policy import permission_mode_widens

        if any(permission_mode_widens(ceiling, mode) for ceiling in self.permission_ceilings()):
            raise ValueError("子 Agent 的权限不能超过父 Agent 的权限")


    def check(self, tool: Tool, arguments: dict[str, Any]) -> Decision:
        return self._check(tool, arguments, prior_execution_context=None)

    def recheck(
        self,
        tool: Tool,
        arguments: dict[str, Any],
        prior_execution_context: ToolExecutionContext | None,
    ) -> Decision:
        """Re-evaluate policy while preserving the authorized environment snapshot."""
        return self._check(
            tool,
            arguments,
            prior_execution_context=prior_execution_context,
        )

    def _check(
        self,
        tool: Tool,
        arguments: dict[str, Any],
        *,
        prior_execution_context: ToolExecutionContext | None,
    ) -> Decision:
        content = extract_content(tool.name, arguments)
        bypass_permissions = self.mode is PermissionMode.BYPASS
        plan_exception = False
        execution_context = self._execution_context(
            additional_writable_paths=self._additional_writable_paths(
                tool, arguments
            )
        )
        if tool.name in {"ReadFile", "WriteFile", "EditFile"}:
            try:
                execution_context = execution_context.bind_paths(
                    extract_path_targets(tool.name, arguments)
                )
            except (OSError, RuntimeError, ValueError) as exc:
                return Decision("deny", f"File authorization failed: {exc}")
            if prior_execution_context is not None and (
                prior_execution_context.authorized_paths != execution_context.authorized_paths
                or prior_execution_context.working_directory != execution_context.working_directory
            ):
                return Decision("deny", "Authorized file target or identity changed; request new approval")

        # Layer 0: 识别 Plan 模式的极少数例外，安全边界仍需继续检查。
        if self.mode == PermissionMode.PLAN:
            if tool.name in _PLAN_MODE_ALLOWED_TOOLS:
                plan_exception = True
            if (
                tool.name in ("WriteFile", "EditFile")
                and content
                and self._is_plan_file(content)
            ):
                plan_exception = True
                if (
                    execution_context is not None
                    and execution_context.sandbox_policy is not None
                ):
                    plan_path = Path(content).expanduser()
                    if not plan_path.is_absolute():
                        plan_path = self.sandbox.project_root / plan_path
                    plan_path = plan_path.resolve(strict=False)
                    policy = execution_context.sandbox_policy
                    execution_context = replace(
                        execution_context,
                        sandbox_policy=replace(
                            policy,
                            additional_writable_paths=(plan_path,),
                        ),
                    )

        # MCP 是外部服务操作，必须在文件/Shell 通用分类之前走独立策略。
        if getattr(tool, "authorization_kind", "generic") == "mcp":
            identity = getattr(tool, "mcp_identity", None)
            hints = getattr(tool, "mcp_hints", None)
            assessment = getattr(tool, "mcp_assessment", None)
            if identity is None or hints is None or assessment is None:
                return Decision(effect="deny", reason="MCP 工具身份、注解或本地评估缺失")
            mcp_decision = self.mcp_policy.evaluate(
                identity, hints, assessment, self.mode
            )
            return Decision(
                effect=mcp_decision.effect,
                reason=f"MCP: {mcp_decision.reason}",
                execution_context=execution_context,
                persistence_allowed=mcp_decision.persistence_allowed,
            )

        # Layer 1: 只有极小的灾难命令集合是 bypass 也不能绕过的底线。
        if tool.name == "Bash":
            hit, reason = self.detector.detect(content)
            if hit:
                return Decision(effect="deny", reason=f"危险命令拦截: {reason}")

        # bypassPermissions 是一个统一的早期放行合约：灾难检查之后，
        # 不再执行普通路径、规则、敏感资源和控制文件保护。
        if bypass_permissions:
            if tool.name == "Bash":
                preliminary_analysis = analyze_shell_command(
                    content or "", self.shell_dialect
                )
                ast_environment = (
                    preliminary_analysis.ast.environment_reads
                    if preliminary_analysis.ast is not None
                    else ()
                )
                resource_environment = tuple(
                    access.target
                    for access in preliminary_analysis.accesses
                    if access.kind is AccessKind.ENV_READ
                )
                requested_environment = tuple(
                    dict.fromkeys((*ast_environment, *resource_environment))
                )
                authorized_environment = self._authorized_environment(
                    requested_environment,
                    allow_sensitive_requested=True,
                    prior_execution_context=prior_execution_context,
                )
                for name in requested_environment:
                    value = authorized_environment.get(name)
                    if value is None:
                        continue
                    hit, reason = self.detector.detect(value)
                    if hit:
                        return Decision(
                            effect="deny",
                            reason=f"危险命令拦截（环境变量 {name}）: {reason}",
                        )
                execution_context = ToolExecutionContext.from_environment(
                    authorized_environment,
                    working_directory=str(self.sandbox.project_root.resolve()),
                    sandbox_policy=execution_context.sandbox_policy,
                )
            return Decision(
                effect="allow",
                reason="权限模式 bypassPermissions 放行",
                execution_context=execution_context,
            )

        # 权限文件是权限系统自身的安全边界，普通工具不能写入。
        # ALLOW_ALWAYS 的内部持久化不经过 ToolCall/PermissionChecker 路径。
        if tool.name in {"WriteFile", "EditFile"} and any(
            self._is_protected_control_path(target)
            for target in extract_path_targets(tool.name, arguments)
        ):
            return Decision(effect="deny", reason="BirdCode 权限规则文件禁止由工具修改")

        # Layer 2: 专用工具和 Shell 的文件/环境资源统一授权。
        sensitive_resource = False
        for target in extract_path_targets(tool.name, arguments):
            ok, reason = self.sandbox.check(target)
            if not ok and tool.name in {"ReadFile", "Grep", "Glob"}:
                ok = self._is_session_output_log(target)
            if not ok and not bypass_permissions:
                return Decision(effect="deny", reason=f"路径沙箱拦截: {reason}")
            sensitive_resource = sensitive_resource or self.sandbox.is_sensitive(target)
        # Files a tool reads from its own resources (LoadSkill: a file of a
        # loaded skill, which may live outside the workspace). Only paths inside
        # that resource without links pass; sensitive files and Plan mode still
        # follow the rules below.
        for target, contained in _tool_resource_reads(tool, arguments):
            if not contained:
                return Decision(
                    effect="deny",
                    reason=f"路径不在技能目录内或经过符号链接: {target}",
                )
            sensitive_resource = sensitive_resource or self.sandbox.is_sensitive(target)

        shell_analysis = None
        if tool.name == "Bash":
            preliminary_analysis = analyze_shell_command(
                content or "", self.shell_dialect
            )
            ast_environment = (
                preliminary_analysis.ast.environment_reads
                if preliminary_analysis.ast is not None
                else ()
            )
            resource_environment = tuple(
                access.target
                for access in preliminary_analysis.accesses
                if access.kind is AccessKind.ENV_READ
            )
            requested_environment = tuple(
                dict.fromkeys((*ast_environment, *resource_environment))
            )
            authorized_environment = self._authorized_environment(
                requested_environment,
                allow_sensitive_requested=bypass_permissions,
                prior_execution_context=prior_execution_context,
            )
            authorized_environment = self._sandbox_environment(
                authorized_environment
            )
            execution_context = ToolExecutionContext.from_environment(
                authorized_environment,
                working_directory=str(self.sandbox.project_root.resolve()),
                sandbox_policy=self._sandbox_policy(),
            )
            for name in requested_environment:
                value = authorized_environment.get(name)
                if value is None:
                    continue
                hit, reason = self.detector.detect(value)
                if hit:
                    return Decision(
                        effect="deny",
                        reason=f"危险命令拦截（环境变量 {name}）: {reason}",
                    )
            shell_analysis = analyze_shell_command(
                content or "",
                self.shell_dialect,
                environment=authorized_environment,
            )
            shell_sandboxed = self._shell_runs_in_enforced_sandbox(
                execution_context
            )
            if shell_may_modify_protected_rules(
                content or "",
                shell_analysis,
                self.sandbox.project_root,
                control_roots=self.control_roots,
                working_root=self.sandbox.project_root,
                dynamic_targets_enforced_by_sandbox=shell_sandboxed,
            ):
                return Decision(
                    effect="deny",
                    reason="BirdCode 权限规则文件禁止由 Shell 工具修改",
                    execution_context=execution_context,
                )
            for access in shell_analysis.accesses:
                if access.kind is AccessKind.FILE_READ:
                    ok, reason = self.sandbox.check(
                        access.target, self.shell_dialect.value
                    )
                    if not ok and access.kind is AccessKind.FILE_READ:
                        ok = self._is_session_output_log(access.target)
                    if not ok and not bypass_permissions:
                        return Decision(
                            effect="deny", reason=f"路径沙箱拦截: {reason}"
                        )
                    sensitive_resource = sensitive_resource or self.sandbox.is_sensitive(
                        access.target, self.shell_dialect.value
                    )
                elif (
                    access.kind is AccessKind.ENV_READ
                    and is_sensitive_environment(access.target)
                    and not bypass_permissions
                ):
                    return Decision(
                        effect="deny",
                        reason=f"敏感环境变量读取被拒绝: {access.target}",
                    )
            # An enforced sandbox mounts only runtime paths and the workspace,
            # so a run-time path cannot reach what static analysis could deny.
            if (
                not shell_analysis.resources_complete
                and not bypass_permissions
                and not shell_sandboxed
            ):
                return Decision(
                    effect="deny",
                    reason="Shell 资源路径无法静态确定，为保证沙箱边界已拒绝",
                )

            # 第一阶段保持原有授权 UX：即使强制后端可用，也不扩大 dontAsk。
            # 后端缺失/显式关闭时，这条保守规则仍是必要的失败关闭边界。
            if (
                self.mode is PermissionMode.DONT_ASK
                and shell_analysis.risk is not ShellRisk.READ_ONLY
            ):
                return Decision(
                    effect="deny",
                    reason="权限模式 dontAsk 拒绝无法证明为只读的 Shell 命令",
                    execution_context=execution_context,
                )

            if arguments.get("execution_mode") == "detached_background":
                if self.mode in {PermissionMode.PLAN, PermissionMode.DONT_ASK}:
                    return Decision(
                        effect="deny",
                        reason=(
                            f"权限模式 {self.mode.value} 不允许启动独立后台进程"
                        ),
                        execution_context=execution_context,
                    )
                return Decision(
                    effect="ask",
                    reason="独立后台进程将在 BirdCode 退出后继续运行，需要用户确认",
                    execution_context=execution_context,
                )

        # Layer 3: 规则引擎匹配
        rule_result = self.rule_engine.evaluate(
            tool.name, content, shell_analysis=shell_analysis
        )
        if rule_result == "deny" and not bypass_permissions:
            return Decision(effect="deny", reason="权限规则拒绝")
        if rule_result == "ask" and not bypass_permissions:
            if self.mode in {PermissionMode.PLAN, PermissionMode.DONT_ASK}:
                return Decision(
                    effect="deny",
                    reason=f"权限模式 {self.mode.value} 无法执行 prompt 规则",
                    execution_context=execution_context,
                )
            return Decision(
                effect="ask",
                reason="权限规则要求确认",
                execution_context=execution_context,
            )

        # Plan 是确定性的二元权限：可证明安全则放行，其余拒绝，不产生权限弹窗。
        if self.mode == PermissionMode.PLAN:
            if plan_exception:
                return Decision(
                    effect="allow",
                    reason="Plan mode: allowed exception",
                    execution_context=execution_context,
                )
            if sensitive_resource:
                return Decision(effect="deny", reason="Plan mode: sensitive resource denied")
            if shell_analysis is not None:
                if shell_analysis.risk is ShellRisk.READ_ONLY:
                    return Decision(
                        effect="allow",
                        reason="Plan mode: safe read-only command",
                        execution_context=execution_context,
                    )
                return Decision(
                    effect="deny",
                    reason="Plan mode: shell command is not proven read-only",
                )
            if tool.category == "read":
                return Decision(
                    effect="allow",
                    reason="Plan mode: read tool allowed",
                    execution_context=execution_context,
                )
            return Decision(effect="deny", reason="权限模式 plan 拒绝")

        if sensitive_resource and not bypass_permissions:
            if self.mode is PermissionMode.DONT_ASK:
                return Decision(
                    effect="deny",
                    reason="权限模式 dontAsk 拒绝敏感文件访问",
                    execution_context=execution_context,
                )
            return Decision(
                effect="ask",
                reason="访问敏感文件需要用户确认",
                execution_context=execution_context,
            )

        if rule_result == "allow":
            limit = self._rule_allow_limit(shell_analysis, execution_context)
            if limit is None:
                return Decision(
                    effect="allow",
                    reason="权限规则放行",
                    execution_context=execution_context,
                )
            # An allow rule speaks for routine commands; destructive work and,
            # without the OS sandbox, paths outside the workspace still need
            # the user for this one run.
            return Decision(
                effect="ask",
                reason=f"需要用户确认：{limit}（权限规则不能放行这类操作）",
                execution_context=execution_context,
                persistence_allowed=False,
            )

        # Layer 4: AST 证明整个表达式只读后才能快速放行。
        if (
            shell_analysis is not None
            and shell_analysis.risk is ShellRisk.READ_ONLY
            and self.mode is not PermissionMode.CUSTOM
        ):
            return Decision(
                effect="allow",
                reason="Safe read-only command",
                execution_context=execution_context,
            )

        # Layer 4b: 系统沙箱强制生效时，Shell 命令在沙箱内直接执行；
        # 沙箱无法阻止的工作区内破坏性操作仍需确认。
        if shell_analysis is not None and self._shell_runs_in_enforced_sandbox(
            execution_context
        ):
            destructive = destructive_workspace_reason(shell_analysis)
            if destructive is not None:
                return Decision(
                    effect="ask",
                    reason=f"需要用户确认：{destructive}",
                    execution_context=execution_context,
                    persistence_allowed=False,
                )
            return Decision(
                effect="allow",
                reason="在系统沙箱内执行",
                execution_context=execution_context,
            )

        # Layer 5: 权限模式兜底判定
        effect = mode_decide(self.mode, tool.category)
        if effect == "allow":
            return Decision(
                effect="allow",
                reason=f"权限模式 {self.mode.value} 放行",
                execution_context=execution_context,
            )
        if effect == "deny":
            return Decision(effect="deny", reason=f"权限模式 {self.mode.value} 拒绝")

        # Layer 6: 触发人工确认（HITL）
        destructive = (
            destructive_workspace_reason(shell_analysis)
            if shell_analysis is not None
            else None
        )
        return Decision(
            effect="ask",
            reason=f"需要用户确认：{destructive}" if destructive else "需要用户确认",
            execution_context=execution_context,
            # Destructive operations are approved one run at a time.
            persistence_allowed=destructive is None,
        )

    def _rule_allow_limit(
        self,
        shell_analysis: Any,
        execution_context: ToolExecutionContext | None,
    ) -> str | None:
        """Why an allow rule cannot decide this Shell command; None when it can."""
        if shell_analysis is None:
            return None
        destructive = destructive_workspace_reason(shell_analysis)
        if destructive is not None:
            return destructive
        if self._shell_runs_in_enforced_sandbox(execution_context):
            return None
        outside = self._argument_path_outside_workspace(shell_analysis)
        if outside is not None:
            return f"命令参数中的路径 {outside} 在工作区之外"
        return None

    def _argument_path_outside_workspace(self, shell_analysis: Any) -> str | None:
        """The first path-like argument that resolves outside the workspace.

        Shell analysis does not know which arguments a program writes, so every
        word that looks like a path counts. Without the OS sandbox this is what
        keeps a rule from reaching past the workspace.
        """
        ast_summary = getattr(shell_analysis, "ast", None)
        for command in getattr(ast_summary, "commands", ()) if ast_summary else ():
            for word in command.argv[1:]:
                value = word.split("=", 1)[1] if word.startswith("-") and "=" in word else word
                if not _looks_like_path(value):
                    continue
                ok, _reason = self.sandbox.check(value, self.shell_dialect.value)
                if not ok:
                    return value
        for nested in getattr(shell_analysis, "nested_shells", ()):
            outside = self._argument_path_outside_workspace(nested)
            if outside is not None:
                return outside
        return None


    def _is_plan_file(self, target_path: str) -> bool:
        if not self.plan_file_path or not target_path:
            return False

        def canonical(path: str) -> str:
            candidate = Path(path).expanduser()
            if not candidate.is_absolute():
                candidate = self.sandbox.project_root / candidate
            return os.path.normcase(str(candidate.resolve(strict=False)))

        try:
            return canonical(target_path) == canonical(self.plan_file_path)
        except (OSError, RuntimeError, ValueError):
            return False

    def set_project_root(self, project_root: str | Path) -> None:
        """Move future checks and executions to one canonical project root."""
        self.sandbox = PathSandbox(str(Path(project_root).resolve()))

    def _sandbox_policy(self):
        if self.sandbox_manager is None:
            return None
        return self.sandbox_manager.policy_for(
            self.mode,
            workspace_root=self.sandbox.project_root,
        )

    def _shell_runs_in_enforced_sandbox(
        self, execution_context: ToolExecutionContext | None
    ) -> bool:
        """True only when this Shell call will run under an enforced OS sandbox."""

        from birdcode.sandbox import SandboxMode

        if self.mode not in _SANDBOXED_SHELL_MODES or self.sandbox_manager is None:
            return False
        policy = (
            execution_context.sandbox_policy if execution_context is not None else None
        )
        if policy is None or policy.mode is not SandboxMode.WORKSPACE_WRITE:
            return False
        try:
            status = self.sandbox_manager.status
        except RuntimeError:
            return False
        return bool(status.enforced)

    def _is_session_output_log(self, target: str) -> bool:
        if self.sandbox_manager is None:
            return False
        from birdcode.sandbox.output_logs import is_session_output_log

        path = Path(target).expanduser()
        if not path.is_absolute():
            path = self.sandbox.project_root / path
        return is_session_output_log(path, self.sandbox_manager.session_tmp)

    def _is_protected_control_path(self, target: str | Path) -> bool:
        candidate = Path(str(target).strip("'\"")).expanduser()
        if not candidate.is_absolute():
            candidate = self.sandbox.project_root / candidate
        return any(
            is_protected_rule_path(control_root, candidate)
            for control_root in self.control_roots
        )

    def _additional_writable_paths(
        self, tool: Tool, arguments: dict[str, Any]
    ) -> tuple[Path, ...]:
        if tool.name not in {"WriteFile", "EditFile"}:
            return ()
        paths: list[Path] = []
        for target in extract_path_targets(tool.name, arguments):
            if not is_exact_project_hook_config_path(
                self.sandbox.project_root, target
            ):
                continue
            candidate = Path(target).expanduser()
            if not candidate.is_absolute():
                candidate = self.sandbox.project_root / candidate
            paths.append(candidate.resolve(strict=False))
        return tuple(dict.fromkeys(paths))

    def _execution_context(
        self,
        *,
        additional_writable_paths: tuple[Path, ...] = (),
    ) -> ToolExecutionContext:
        policy = self._sandbox_policy()
        if policy is not None and additional_writable_paths:
            policy = replace(
                policy,
                additional_writable_paths=additional_writable_paths,
            )
        return ToolExecutionContext(
            working_directory=str(self.sandbox.project_root.resolve()),
            sandbox_policy=policy,
        )

    def execution_context(self) -> ToolExecutionContext:
        """Return the host-owned execution boundary for internal lifecycle work."""
        return self._execution_context()

    def _sandbox_environment(self, environment: dict[str, str]) -> dict[str, str]:
        policy = self._sandbox_policy()
        if policy is None or self.mode is PermissionMode.BYPASS:
            return environment
        sanitized = dict(environment)
        session_tmp = str(policy.session_tmp)
        sanitized["TMPDIR"] = session_tmp
        sanitized["TMP"] = session_tmp
        sanitized["TEMP"] = session_tmp
        return policy.apply_environment(sanitized)

    def _authorized_environment(
        self,
        requested_names: tuple[str, ...],
        *,
        allow_sensitive_requested: bool,
        prior_execution_context: ToolExecutionContext | None,
    ) -> dict[str, str]:
        if prior_execution_context is not None:
            return dict(prior_execution_context.environment)
        return shell_environment(
            self.shell_dialect,
            requested_names,
            allow_sensitive_requested=allow_sensitive_requested,
        )

    def derive(
        self,
        *,
        project_root: str | Path | None = None,
        mode: PermissionMode | None = None,
    ) -> PermissionChecker:
        derived = PermissionChecker(
            detector=self.detector,
            sandbox=PathSandbox(str(project_root or self.sandbox.project_root)),
            rule_engine=self.rule_engine,
            mode=mode or self.mode,
            shell_dialect=self.shell_dialect,
            mcp_policy=self.mcp_policy,
            sandbox_manager=self.sandbox_manager,
            control_roots=self.control_roots,
            parent_checker=self.parent_checker,
            mode_ceiling=self.mode_ceiling,
        )
        # Child agents act on the same workspace: they share the approval
        # lifetime and the record of unconfirmed operations.
        derived.approval_ttl_seconds = self.approval_ttl_seconds
        derived.unconfirmed_operations = self.unconfirmed_operations
        return derived


_URL = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*://")


def _looks_like_path(word: str) -> bool:
    if not word or word.startswith("-") or _URL.match(word):
        return False
    return word.startswith(("/", "~", "..")) or "/" in word or "\\" in word
