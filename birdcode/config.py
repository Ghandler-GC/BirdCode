from __future__ import annotations

import os
import re
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING

import yaml

from birdcode.path_security import (
    absolute_path,
    ensure_no_link_components,
    secure_read_text,
)
from birdcode.permissions.mcp_policy import (
    MCPPolicyConfig,
    MCPServerPolicyConfig,
    MCPToolOverride,
)
from birdcode.project_trust import (
    ProjectTrustStore,
    UntrustedProjectError,
    project_requires_trust,
)
from birdcode.sandbox import SandboxConfig
from birdcode.shell_analysis import ShellDialect, default_shell_dialect

from .validator import (
    DEFAULT_CONTEXT_WINDOW,
    DEFAULT_STREAM_IDLE_TIMEOUT,
    ConfigError,
    lookup_model_context_window,
    validate_config_structure,
    validate_providers,
)

if TYPE_CHECKING:
    from birdcode.mcp.config_loader import MCPConfigLayer

_ENV_KEY_MAP = {
    "anthropic": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
    "openai-compat": "OPENAI_API_KEY",
}

_ENV_VAR_RE = re.compile(r"\$\{([^}]+)\}")

_MCP_CONNECTION_SOURCE_USER = "user"
_MCP_CONNECTION_SOURCE_PROJECT = "project"
_MCP_CONNECTION_SOURCE_PROJECT_LOCAL = "project_local"


@dataclass
class ProviderConfig:
    name: str
    protocol: str
    base_url: str
    model: str
    api_key: str = ""
    thinking: bool = False
    reasoning_effort: str = ""
    # 0 表示"未设置" — get_context_window() 通过四层 fallback 解析真实窗口大小。
    # 正数表示配置文件里显式指定的覆盖值。
    context_window: int = 0
    max_output_tokens: int = 0
    # 自动压缩触发比例；0.0 表示未设置，只用「窗口 − 预留」公式。
    auto_compact_ratio: float = 0.0
    # 流式响应两次收到数据之间最多等待的秒数；0 表示不限制。不是总时长：
    # 只要服务端持续发送数据，长回答和长时间思考都不会被中止。
    stream_idle_timeout: int = DEFAULT_STREAM_IDLE_TIMEOUT
    # 运行时 cache，存放从 provider 的 /v1/models 端点自动拉取的 context window
    # （get_context_window 的第 2 层）。通过 set_fetched_context_window() 写入一次；
    # 0 表示"尚无成功获取的值"。不会持久化。
    _fetched_context_window: int = field(default=0, repr=False)

    def resolve_api_key(self) -> str:
        if self.api_key:
            return self.api_key
        env_var = _ENV_KEY_MAP.get(self.protocol, "")
        return os.environ.get(env_var, "")

    def set_fetched_context_window(self, window: int) -> None:
        """记录从 provider 自动拉取到的 context window（第 2 层）。

        非整数或非正数会被忽略，成功值缓存在当前 provider，不持久化。
        """
        if type(window) is int and window > 0:
            self._fetched_context_window = window

    def get_context_window(self) -> int:
        """通过四层 fallback 解析模型的 context window，按优先级从高到低：

          1. 配置文件提供的 context_window（> 0）——显式覆盖，永远优先。
          2. 从 provider 的 /v1/models 端点自动拉取并通过 set_fetched_context_window
             缓存的值（三种协议均尝试查询；拉取失败或缺失时保持为 0 并跳过）。
          3. 内置的「模型名 -> window」映射表（按子串匹配）。
          4. 未知模型默认值（256K tokens，即 262144）。
        """
        if self.context_window > 0:
            return self.context_window
        if self._fetched_context_window > 0:
            return self._fetched_context_window
        window = lookup_model_context_window(self.model)
        if window > 0:
            return window
        return DEFAULT_CONTEXT_WINDOW

    def get_max_output_tokens(self) -> int:
        if self.max_output_tokens > 0:
            return self.max_output_tokens
        if self.thinking:
            return 64000
        return 8192


def resolve_env_vars(value: str) -> str:
    return _ENV_VAR_RE.sub(lambda m: os.environ.get(m.group(1), m.group(0)), value)


def build_child_env(declared_env: dict[str, str] | None) -> dict[str, str]:
    env: dict[str, str] = {}
    path = os.environ.get("PATH", "")
    if path:
        env["PATH"] = path
    for key, value in (declared_env or {}).items():
        env[key] = resolve_env_vars(value)
    return env


@dataclass
class MCPServerConfig:
    name: str
    command: str | None = None
    args: list[str] = field(default_factory=list)
    url: str | None = None
    headers: dict[str, str] = field(default_factory=dict)
    env: dict[str, str] = field(default_factory=dict)


    @property
    def is_stdio(self) -> bool:
        return self.command is not None


@dataclass(frozen=True)
class MCPServerPolicyPresence:
    trusted: bool = False
    policy: bool = False
    enabled_tools: bool = False
    disabled_tools: bool = False


@dataclass(frozen=True)
class MCPPolicyPresence:
    default_policy: bool = False
    servers: dict[str, MCPServerPolicyPresence] = field(default_factory=dict)


@dataclass
class WorktreeConfig:
    stale_cleanup_interval: int = 3600
    stale_cutoff_hours: int = 24


@dataclass
class SessionConfig:
    # None keeps sessions forever; only an explicit user setting deletes them.
    retention_days: int | None = None


@dataclass
class MemoryConfig:
    enabled: bool = True
    # A session that did not exit normally is mined once idle this long.
    idle_minutes: int = 60
    # Entries neither used nor re-confirmed on this many active days are
    # removed; None keeps them forever.
    max_unused_active_days: int | None = 30


@dataclass
class TraceConfig:
    # Off by default: a trace holds code and tool output.
    enabled: bool = False
    retention_days: int = 7


@dataclass(frozen=True)
class LoopGuardConfig:
    """Reminders when the agent keeps repeating itself within one request."""

    enabled: bool = True
    # Consecutive identical calls (same tool, arguments and result).
    repeat_thresholds: tuple[int, ...] = (3, 5, 8)
    # Consecutive identical failures of one tool with different arguments.
    failure_thresholds: tuple[int, ...] = (3, 5)
    # Repetitions of a 2- or 3-step cycle; 0 turns the check off.
    cycle_repeats: int = 3
    # Total tool calls in one request; 0 turns the reminder off.
    tool_call_warning: int = 50
    max_reminders: int = 3
    # Bookkeeping tools neither count nor break a run.
    exclude_tools: frozenset[str] = frozenset({"TodoWrite", "TaskList", "TaskGet"})
    # Once the reminders are used up, a further loop ends the request with a
    # tool-free wrap-up call instead of another reminder.
    stop_after_reminders: bool = False
    # Model calls after the last TodoWrite (and after the last such reminder)
    # before unfinished todo items are shown again; 0 turns it off.
    todo_reminder_interval: int = 10


@dataclass(frozen=True)
class BudgetConfig:
    """Per-request limits; None means no limit."""

    max_request_seconds: int | None = None
    # Cache reads count at a tenth; see ``loop_guard.weighted_tokens``.
    max_request_tokens: int | None = None


@dataclass(frozen=True)
class GoalConfig:
    max_rounds: int = 0
    token_budget: int = 0


@dataclass
class AppConfig:
    providers: list[ProviderConfig]
    permission_mode: str = "default"
    permission_mode_explicit: bool = field(default=False, repr=False)
    shell_dialect: ShellDialect = field(default_factory=default_shell_dialect)
    shell_dialect_explicit: bool = field(default=False, repr=False)
    sandbox: SandboxConfig = field(default_factory=SandboxConfig)
    sandbox_explicit: bool = field(default=False, repr=False)
    sandbox_fields_explicit: frozenset[str] = field(
        default_factory=frozenset, repr=False
    )
    mcp_servers: list[MCPServerConfig] = field(default_factory=list)
    mcp_policy: MCPPolicyConfig = field(default_factory=MCPPolicyConfig)
    mcp_policy_explicit: bool = field(default=False, repr=False)
    mcp_policy_presence: MCPPolicyPresence = field(
        default_factory=MCPPolicyPresence, repr=False
    )
    mcp_declared_servers: set[str] = field(default_factory=set, repr=False)
    # Track where each concrete connection came from.  A project layer may
    # replace its own shared connection from mcp.yaml in mcp.local.yaml, but
    # neither project layer may replace a user-owned connection.
    mcp_connection_sources: dict[str, str] = field(default_factory=dict, repr=False)
    enable_fork: bool = False
    enable_verification_agent: bool = False
    worktree: WorktreeConfig = field(default_factory=WorktreeConfig)
    worktree_fields_explicit: frozenset[str] = field(
        default_factory=frozenset, repr=False
    )
    session: SessionConfig = field(default_factory=SessionConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    trace: TraceConfig = field(default_factory=TraceConfig)
    loop_guard: LoopGuardConfig = field(default_factory=LoopGuardConfig)
    budget: BudgetConfig = field(default_factory=BudgetConfig)
    goal: GoalConfig = field(default_factory=GoalConfig)
    goal_fields_explicit: frozenset[str] = field(default_factory=frozenset, repr=False)
    budget_fields_explicit: frozenset[str] = field(
        default_factory=frozenset, repr=False
    )
    teammate_mode: str = ""
    enable_coordinator_mode: bool = False
    # Failed acceptance reviews before a team plan pauses for the user.
    team_max_review_failures: int = 3
    # Minutes without progress before the parent hears about a background
    # Agent (then after doubling intervals); 0 turns the notices off.
    subagent_stall_minutes: int = 15
    # Background Agents and teammates running at once; 0 means no limit.
    max_concurrent_agents: int = 4
    # off | annotate | require: whether a turn's evidence footer is shown and
    # whether an unverified change makes the model check it before ending.
    completion_check: str = "annotate"
    # Seconds an approval request stays valid; a later answer does not run it.
    approval_ttl_seconds: int = 1800
    approval_ttl_seconds_explicit: bool = field(default=False, repr=False)
    completion_check_explicit: bool = field(default=False, repr=False)
    team_max_review_failures_explicit: bool = field(default=False, repr=False)
    # Seconds -p keeps waiting for teammates; None waits while they have work.
    team_wait_timeout: int | None = None
    team_wait_timeout_explicit: bool = field(default=False, repr=False)
    provider_models: list[dict[str, str]] = field(default_factory=list, repr=False)
    # Model calls per request; None (the default) means no limit.
    max_iterations: int | None = None
    max_iterations_explicit: bool = field(default=False, repr=False)
    max_iterations_ceiling: int | None = field(default=None, repr=False)


def _load_user_providers(*, required: bool = True) -> list[ProviderConfig]:
    home = Path.home()
    path = home / ".birdcode" / "providers.yaml"
    try:
        raw = yaml.safe_load(secure_read_text(path, root=home))
    except FileNotFoundError as e:
        if not required:
            return []
        raise ConfigError(
            "No user provider file found; configure providers and API keys in "
            "~/.birdcode/providers.yaml (move 'providers' out of config.yaml)"
        ) from e
    except (OSError, UnicodeError) as e:
        raise ConfigError(f"Failed to read provider config {path}") from e
    except yaml.YAMLError as e:
        # Parser diagnostics can include source lines containing API keys.
        raise ConfigError(f"Invalid YAML in provider config {path}") from e
    if not isinstance(raw, dict) or set(raw) != {"providers"}:
        raise ConfigError("~/.birdcode/providers.yaml must contain only a 'providers' list")
    return [ProviderConfig(**provider) for provider in validate_providers(raw["providers"])]


def _load_single_file(
    path: Path,
    *,
    security_root: Path | None = None,
    project_layer: bool = False,
    mcp_connection_source: str = _MCP_CONNECTION_SOURCE_USER,
) -> AppConfig:
    try:
        root = security_root or path.parent
        raw = yaml.safe_load(secure_read_text(path, root=root))
    except (OSError, UnicodeError) as e:
        raise ConfigError(f"Failed to read config {path}: {e}") from e
    except yaml.YAMLError as e:
        raise ConfigError(f"Failed to parse config {path}: {e}") from e

    validated = validate_config_structure(raw, project_layer=project_layer)

    mcp_servers = [
        MCPServerConfig(
            name=s["name"],
            command=s["command"],
            args=s["args"],
            url=s["url"],
            headers=s["headers"],
            env=s["env"],
        )
        for s in validated["mcp_servers"]
    ]

    raw_mcp_policy = validated["mcp_policy"]
    mcp_policy = MCPPolicyConfig(
        default_policy=raw_mcp_policy["default_policy"],
        servers={
            server_name: MCPServerPolicyConfig(
                trusted=server["trusted"],
                policy=server["policy"],
                enabled_tools=(
                    tuple(server["enabled_tools"])
                    if server["enabled_tools"] is not None
                    else None
                ),
                disabled_tools=tuple(server["disabled_tools"]),
                tools={
                    tool_name: MCPToolOverride(approval)
                    for tool_name, approval in server["tools"].items()
                },
            )
            for server_name, server in raw_mcp_policy["servers"].items()
        },
    )
    mcp_policy_presence = MCPPolicyPresence(
        default_policy=raw_mcp_policy["default_policy_explicit"],
        servers={
            server_name: MCPServerPolicyPresence(
                trusted=server["trusted_explicit"],
                policy=server["policy_explicit"],
                enabled_tools=server["enabled_tools_explicit"],
                disabled_tools=server["disabled_tools_explicit"],
            )
            for server_name, server in raw_mcp_policy["servers"].items()
        },
    )

    wt = validated["worktree"]
    worktree_cfg = WorktreeConfig(
        stale_cleanup_interval=wt["stale_cleanup_interval"],
        stale_cutoff_hours=wt["stale_cutoff_hours"],
    )

    return AppConfig(
        providers=[],
        provider_models=validated["provider_models"],
        permission_mode=validated["permission_mode"],
        permission_mode_explicit=False,
        shell_dialect=ShellDialect(validated["shell_dialect"]),
        shell_dialect_explicit="shell_dialect" in raw,
        sandbox=SandboxConfig(**validated["sandbox"]),
        sandbox_explicit="sandbox" in raw,
        sandbox_fields_explicit=frozenset(
            raw["sandbox"] if isinstance(raw.get("sandbox"), dict) else ()
        ),
        mcp_servers=mcp_servers,
        mcp_policy=mcp_policy,
        mcp_policy_explicit=validated["mcp_policy_explicit"],
        mcp_policy_presence=mcp_policy_presence,
        mcp_declared_servers=set(validated["mcp_declared_servers"]),
        mcp_connection_sources={
            server.name: mcp_connection_source for server in mcp_servers
        },
        enable_fork=validated["enable_fork"],
        enable_verification_agent=validated["enable_verification_agent"],
        worktree=worktree_cfg,
        worktree_fields_explicit=frozenset(
            raw["worktree"] if isinstance(raw.get("worktree"), dict) else ()
        ),
        session=SessionConfig(**validated["session"]),
        memory=MemoryConfig(**validated["memory"]),
        trace=TraceConfig(**validated["trace"]),
        loop_guard=LoopGuardConfig(**validated["loop_guard"]),
        budget=BudgetConfig(**validated["budget"]),
        goal=GoalConfig(**validated["goal"]),
        goal_fields_explicit=frozenset(raw["goal"] if isinstance(raw.get("goal"), dict) else ()),
        budget_fields_explicit=frozenset(
            raw["budget"] if isinstance(raw.get("budget"), dict) else ()
        ),
        teammate_mode=validated["teammate_mode"],
        enable_coordinator_mode=validated["enable_coordinator_mode"],
        team_max_review_failures=validated["team_max_review_failures"],
        team_max_review_failures_explicit="team_max_review_failures" in raw,
        subagent_stall_minutes=validated["subagent_stall_minutes"],
        max_concurrent_agents=validated["max_concurrent_agents"],
        completion_check=validated["completion_check"],
        approval_ttl_seconds=validated["approval_ttl_seconds"],
        approval_ttl_seconds_explicit="approval_ttl_seconds" in raw,
        completion_check_explicit="completion_check" in raw,
        team_wait_timeout=validated["team_wait_timeout"],
        team_wait_timeout_explicit="team_wait_timeout" in raw,
        max_iterations=validated["max_iterations"],
        max_iterations_explicit="max_iterations" in raw,
        max_iterations_ceiling=(
            None if project_layer else validated["max_iterations"]
        ),
    )


def _apply_mcp_layer(
    config: AppConfig,
    layer: MCPConfigLayer,
    *,
    mcp_connection_source: str = _MCP_CONNECTION_SOURCE_USER,
) -> AppConfig:
    """Copy a validated standalone MCP layer into the runtime AppConfig."""
    raw_mcp_policy = layer.policy
    config.mcp_servers = [
        MCPServerConfig(
            name=server["name"],
            command=server["command"],
            args=server["args"],
            url=server["url"],
            headers=server["headers"],
            env=server["env"],
        )
        for server in layer.servers
    ]
    config.mcp_policy = MCPPolicyConfig(
        default_policy=raw_mcp_policy["default_policy"],
        servers={
            server_name: MCPServerPolicyConfig(
                trusted=server["trusted"],
                policy=server["policy"],
                enabled_tools=(
                    tuple(server["enabled_tools"])
                    if server["enabled_tools"] is not None
                    else None
                ),
                disabled_tools=tuple(server["disabled_tools"]),
                tools={
                    tool_name: MCPToolOverride(approval)
                    for tool_name, approval in server["tools"].items()
                },
            )
            for server_name, server in raw_mcp_policy["servers"].items()
        },
    )
    config.mcp_policy_presence = MCPPolicyPresence(
        default_policy=raw_mcp_policy["default_policy_explicit"],
        servers={
            server_name: MCPServerPolicyPresence(
                trusted=server["trusted_explicit"],
                policy=server["policy_explicit"],
                enabled_tools=server["enabled_tools_explicit"],
                disabled_tools=server["disabled_tools_explicit"],
            )
            for server_name, server in raw_mcp_policy["servers"].items()
        },
    )
    config.mcp_policy_explicit = layer.policy_explicit
    config.mcp_declared_servers = set(layer.declared_servers)
    config.mcp_connection_sources = {
        server["name"]: mcp_connection_source for server in layer.servers
    }
    return config


def _load_mcp_layer(
    path: Path, *, project_layer: bool, security_root: Path | None = None
) -> MCPConfigLayer:
    # Import lazily because birdcode.mcp.__init__ exposes MCPManager, which
    # imports this module's MCPServerConfig during package initialization.
    from birdcode.mcp.config_loader import load_mcp_config

    return load_mcp_config(
        path,
        project_layer=project_layer,
        security_root=security_root,
    )


def _safe_is_file(path: Path, *, root: Path) -> bool:
    try:
        ensure_no_link_components(path, root=root, allow_missing=False)
        return path.is_file()
    except OSError:
        return False


def apply_project_budget(config: AppConfig, fields: dict[str, int | None]) -> AppConfig:
    """``config`` with a project's budget applied; a project may only lower it."""

    current = config.budget
    updated: dict[str, int | None] = {}
    for name, value in fields.items():
        limit = getattr(current, name)
        if limit is not None and (value is None or value > limit):
            raise ConfigError(
                f"project configuration cannot raise budget.{name} above the user limit"
            )
        updated[name] = value
    return replace(config, budget=replace(current, **updated))


def _merge_config(base: AppConfig, override: AppConfig) -> AppConfig:
    if override.provider_models:
        providers_by_name = {provider.name: provider for provider in base.providers}
        for provider_model in override.provider_models:
            provider = providers_by_name.get(provider_model["name"])
            if provider is None:
                raise ConfigError(
                    "project provider_models references an unknown user provider"
                )
            provider.model = provider_model["model"]
    if override.shell_dialect_explicit:
        base.shell_dialect = override.shell_dialect
        base.shell_dialect_explicit = True
    if override.sandbox_explicit:
        fields = override.sandbox_fields_explicit
        if "enabled" in fields and base.sandbox.enabled and not override.sandbox.enabled:
            raise ConfigError("project configuration cannot disable the user sandbox")
        if "required" in fields and base.sandbox.required and not override.sandbox.required:
            raise ConfigError("project configuration cannot lower sandbox.required")
        if (
            "network_access" in fields
            and not base.sandbox.network_access
            and override.sandbox.network_access
        ):
            raise ConfigError("project configuration cannot enable sandbox.network_access")
        if (
            "weaker_nested_proc" in fields
            and not base.sandbox.weaker_nested_proc
            and override.sandbox.weaker_nested_proc
        ):
            raise ConfigError(
                "project configuration cannot enable sandbox.weaker_nested_proc"
            )
        base.sandbox = SandboxConfig(
            enabled=base.sandbox.enabled
            or (override.sandbox.enabled if "enabled" in fields else False),
            required=base.sandbox.required
            or (override.sandbox.required if "required" in fields else False),
            network_access=base.sandbox.network_access
            and (override.sandbox.network_access if "network_access" in fields else True),
            weaker_nested_proc=base.sandbox.weaker_nested_proc
            and (
                override.sandbox.weaker_nested_proc
                if "weaker_nested_proc" in fields
                else True
            ),
        )
        base.sandbox_explicit = True
        base.sandbox_fields_explicit = base.sandbox_fields_explicit | fields

    if override.goal_fields_explicit:
        updates = {}
        for name in override.goal_fields_explicit:
            old, new = getattr(base.goal, name), getattr(override.goal, name)
            if old and (new == 0 or new > old):
                raise ConfigError(f"project configuration cannot raise goal.{name} above the user limit")
            updates[name] = new
        base.goal = replace(base.goal, **updates)

    if override.budget_fields_explicit:
        base = apply_project_budget(
            base,
            {
                name: getattr(override.budget, name)
                for name in sorted(override.budget_fields_explicit)
            },
        )

    if override.max_iterations_explicit:
        # The user layer's value is the ceiling; None means the user set no limit.
        ceiling = base.max_iterations_ceiling
        if ceiling is not None and (
            override.max_iterations is None or override.max_iterations > ceiling
        ):
            raise ConfigError(
                "project configuration cannot raise max_iterations above the user limit"
            )
        base.max_iterations = override.max_iterations
        base.max_iterations_explicit = True
        base.max_iterations_ceiling = ceiling

    if override.worktree_fields_explicit:
        fields = override.worktree_fields_explicit
        base.worktree = WorktreeConfig(
            stale_cleanup_interval=(
                override.worktree.stale_cleanup_interval
                if "stale_cleanup_interval" in fields
                else base.worktree.stale_cleanup_interval
            ),
            stale_cutoff_hours=(
                override.worktree.stale_cutoff_hours
                if "stale_cutoff_hours" in fields
                else base.worktree.stale_cutoff_hours
            ),
        )
        base.worktree_fields_explicit |= fields

    if override.mcp_servers:
        by_name = {s.name: i for i, s in enumerate(base.mcp_servers)}
        for s in override.mcp_servers:
            override_source = override.mcp_connection_sources.get(
                s.name, _MCP_CONNECTION_SOURCE_PROJECT
            )
            if s.name in by_name:
                existing_source = base.mcp_connection_sources.get(
                    s.name, _MCP_CONNECTION_SOURCE_USER
                )
                if (
                    existing_source == _MCP_CONNECTION_SOURCE_PROJECT
                    and override_source == _MCP_CONNECTION_SOURCE_PROJECT_LOCAL
                ):
                    # Keep the original position for deterministic server
                    # ordering while replacing only the project connection.
                    base.mcp_servers[by_name[s.name]] = s
                    base.mcp_connection_sources[s.name] = override_source
                    continue
                if existing_source == _MCP_CONNECTION_SOURCE_USER:
                    raise ConfigError(
                        "project configuration cannot override a user MCP connection: "
                        f"{s.name}"
                    )
                raise ConfigError(
                    "project configuration cannot redefine an MCP connection: "
                    f"{s.name}"
                )
            else:
                base.mcp_servers.append(s)
                by_name[s.name] = len(base.mcp_servers) - 1
                base.mcp_connection_sources[s.name] = override_source

    if override.mcp_policy_explicit:
        merged_default = (
            override.mcp_policy.default_policy
            if override.mcp_policy_presence.default_policy
            else base.mcp_policy.default_policy
        )
        merged_servers = dict(base.mcp_policy.servers)
        merged_presence = dict(base.mcp_policy_presence.servers)
        for name, override_server in override.mcp_policy.servers.items():
            override_presence = override.mcp_policy_presence.servers.get(
                name,
                MCPServerPolicyPresence(
                    trusted=True,
                    policy=True,
                    enabled_tools=True,
                    disabled_tools=True,
                ),
            )
            base_server = merged_servers.get(name)
            if base_server is None:
                merged_servers[name] = MCPServerPolicyConfig(
                    trusted=override_server.trusted,
                    policy=(
                        override_server.policy
                        if override_presence.policy
                        else merged_default
                    ),
                    enabled_tools=override_server.enabled_tools,
                    disabled_tools=override_server.disabled_tools,
                    tools=dict(override_server.tools),
                )
                merged_presence[name] = override_presence
                continue

            base_presence = merged_presence.get(
                name,
                MCPServerPolicyPresence(
                    trusted=True,
                    policy=True,
                    enabled_tools=True,
                    disabled_tools=True,
                ),
            )
            merged_servers[name] = MCPServerPolicyConfig(
                trusted=(
                    override_server.trusted
                    if override_presence.trusted
                    else base_server.trusted
                ),
                policy=(
                    override_server.policy
                    if override_presence.policy
                    else base_server.policy
                ),
                enabled_tools=(
                    override_server.enabled_tools
                    if override_presence.enabled_tools
                    else base_server.enabled_tools
                ),
                disabled_tools=(
                    override_server.disabled_tools
                    if override_presence.disabled_tools
                    else base_server.disabled_tools
                ),
                tools={**base_server.tools, **override_server.tools},
            )
            merged_presence[name] = MCPServerPolicyPresence(
                trusted=base_presence.trusted or override_presence.trusted,
                policy=base_presence.policy or override_presence.policy,
                enabled_tools=(
                    base_presence.enabled_tools or override_presence.enabled_tools
                ),
                disabled_tools=(
                    base_presence.disabled_tools or override_presence.disabled_tools
                ),
            )

        for name, server in list(merged_servers.items()):
            presence = merged_presence.get(
                name,
                MCPServerPolicyPresence(
                    trusted=True,
                    policy=True,
                    enabled_tools=True,
                    disabled_tools=True,
                ),
            )
            if not presence.policy:
                merged_servers[name] = MCPServerPolicyConfig(
                    trusted=server.trusted,
                    policy=merged_default,
                    enabled_tools=server.enabled_tools,
                    disabled_tools=server.disabled_tools,
                    tools=server.tools,
                )

        base.mcp_policy = MCPPolicyConfig(
            default_policy=merged_default,
            servers=merged_servers,
        )
        base.mcp_policy_presence = MCPPolicyPresence(
            default_policy=(
                base.mcp_policy_presence.default_policy
                or override.mcp_policy_presence.default_policy
            ),
            servers=merged_presence,
        )
        base.mcp_policy_explicit = True
    base.mcp_declared_servers.update(override.mcp_declared_servers)

    if override.enable_fork:
        base.enable_fork = True
    if override.enable_verification_agent:
        base.enable_verification_agent = True
    if override.teammate_mode:
        base.teammate_mode = override.teammate_mode
    if override.enable_coordinator_mode:
        base.enable_coordinator_mode = True
    if override.approval_ttl_seconds_explicit:
        # A project may make approvals expire sooner, never later.
        base.approval_ttl_seconds = min(base.approval_ttl_seconds, override.approval_ttl_seconds)
        base.approval_ttl_seconds_explicit = True
    if override.completion_check_explicit:
        # A project may ask for stricter completion checks, never weaker ones.
        from birdcode.runtime.turn_evidence import COMPLETION_CHECK_MODES

        base.completion_check = max(
            base.completion_check, override.completion_check, key=COMPLETION_CHECK_MODES.index
        )
        base.completion_check_explicit = True
    if override.team_max_review_failures_explicit:
        # A project may stop its teams sooner, never let them retry longer.
        base.team_max_review_failures = min(
            base.team_max_review_failures, override.team_max_review_failures
        )
        base.team_max_review_failures_explicit = True
    if override.team_wait_timeout_explicit and override.team_wait_timeout is not None:
        # Like the failure limit: a project may only make the wait shorter.
        base.team_wait_timeout = (
            override.team_wait_timeout
            if base.team_wait_timeout is None
            else min(base.team_wait_timeout, override.team_wait_timeout)
        )
        base.team_wait_timeout_explicit = True
    return base


def _validate_final_mcp_config(config: AppConfig) -> AppConfig:
    connected = {server.name for server in config.mcp_servers}
    missing = sorted(config.mcp_declared_servers - connected)
    if missing:
        raise ConfigError(
            f"MCP server '{missing[0]}' has no connection after config merging; "
            "configure either 'command' or 'url'"
        )
    return config


def load_config(
    path: Path | None = None,
    *,
    project_root: Path | None = None,
    local_project_root: Path | None = None,
    trust_store: ProjectTrustStore | None = None,
    require_providers: bool = True,
) -> AppConfig:
    """``require_providers=False`` accepts a missing providers.yaml (commands
    that never call a model, such as ``birdcode tool``)."""
    if path is not None:
        path = absolute_path(path)
        security_root = path.parent
        if not _safe_is_file(path, root=security_root):
            raise ConfigError(f"Config file not found: {path}")
        sibling_mcp = None
        if path.name == "config.yaml":
            sibling_mcp = path.with_name("mcp.yaml")
        elif path.name == "config.local.yaml":
            sibling_mcp = path.with_name("mcp.local.yaml")
        has_standalone_mcp = sibling_mcp is not None and _safe_is_file(
            sibling_mcp, root=security_root
        )
        config = _load_single_file(
            path,
            security_root=security_root,
            mcp_connection_source=_MCP_CONNECTION_SOURCE_USER,
        )
        if has_standalone_mcp:
            assert sibling_mcp is not None
            config = _apply_mcp_layer(
                config,
                _load_mcp_layer(
                    sibling_mcp,
                    project_layer=False,
                    security_root=security_root,
                ),
                mcp_connection_source=_MCP_CONNECTION_SOURCE_USER,
            )
        config.providers = _load_user_providers(required=require_providers)
        return _validate_final_mcp_config(config)

    cwd = (project_root or Path.cwd()).expanduser().resolve()
    local_root = (local_project_root or cwd).expanduser().resolve()
    home = Path.home()
    user_config = home / ".birdcode" / "config.yaml"
    project_configs = [
        (cwd / ".birdcode" / "config.yaml", cwd / ".birdcode" / "mcp.yaml"),
        (
            local_root / ".birdcode" / "config.local.yaml",
            local_root / ".birdcode" / "mcp.local.yaml",
        ),
    ]
    # When launched from home, the shared project layer is the user layer.
    # It must not be loaded twice or validated with project restrictions.
    project_configs = [
        (config_path, mcp_path)
        for config_path, mcp_path in project_configs
        if config_path != user_config
    ]
    existing_project_configs = [
        path
        for path, _ in project_configs
        if _safe_is_file(
            path,
            root=local_root if path.name == "config.local.yaml" else cwd,
        )
    ]
    requires_project_trust = project_requires_trust(cwd) or (
        local_root != cwd and project_requires_trust(local_root)
    )
    active_trust_store = trust_store or ProjectTrustStore()
    if requires_project_trust and not active_trust_store.is_trusted(local_root):
        names = ", ".join(str(p) for p in existing_project_configs) or str(cwd)
        raise UntrustedProjectError(
            f"Project configuration is not trusted: {names}. "
            "Review it and run birdcode --trust-project explicitly."
        )

    candidates = [
        (
            user_config,
            home / ".birdcode" / "mcp.yaml",
            False,
            _MCP_CONNECTION_SOURCE_USER,
        ),
        *[
            (
                config_path,
                mcp_path,
                True,
                (
                    _MCP_CONNECTION_SOURCE_PROJECT_LOCAL
                    if config_path.name == "config.local.yaml"
                    else _MCP_CONNECTION_SOURCE_PROJECT
                ),
            )
            for config_path, mcp_path in project_configs
        ],
    ]

    merged: AppConfig | None = None
    for config_path, mcp_path, project_layer, mcp_connection_source in candidates:
        security_root = (
            home
            if not project_layer
            else (local_root if config_path.name == "config.local.yaml" else cwd)
        )
        has_config = _safe_is_file(config_path, root=security_root)
        has_standalone_mcp = _safe_is_file(mcp_path, root=security_root)
        if project_layer and not has_config and not has_standalone_mcp:
            continue

        layer = (
            _load_single_file(
                config_path,
                security_root=security_root,
                project_layer=project_layer,
                mcp_connection_source=mcp_connection_source,
            )
            if has_config
            else AppConfig(providers=[])
        )
        if has_standalone_mcp:
            layer = _apply_mcp_layer(
                layer,
                _load_mcp_layer(
                    mcp_path,
                    project_layer=project_layer,
                    security_root=security_root,
                ),
                mcp_connection_source=mcp_connection_source,
            )
        if merged is None:
            merged = layer
            merged.providers = _load_user_providers(required=require_providers)
            merged.max_iterations_ceiling = merged.max_iterations
        else:
            merged = _merge_config(merged, layer)

    if requires_project_trust and not active_trust_store.is_trusted(local_root):
        raise UntrustedProjectError(
            "Project configuration changed while it was being loaded; trust was revoked."
        )

    assert merged is not None  # The user layer is always initialized.
    return _validate_final_mcp_config(merged)
