"""BirdCode 的配置校验逻辑。"""

from __future__ import annotations

import os

VALID_PROTOCOLS = {"anthropic", "openai", "openai-compat"}

VALID_PERMISSION_MODES = {
    "default",
    "acceptEdits",
    "plan",
    "bypassPermissions",
    "custom",
    "dontAsk",
}

VALID_TEAMMATE_MODES = {"", "in-process", "tmux"}

DEFAULT_CONTEXT_WINDOW = 256 * 1024

# 流式响应默认最多静默 10 分钟；0 表示不限制。
DEFAULT_STREAM_IDLE_TIMEOUT = 600

# provider 的 auto_compact_ratio 合法区间（占 context window 的比例）。
MIN_AUTO_COMPACT_RATIO = 0.3
MAX_AUTO_COMPACT_RATIO = 0.95

# 内置的"模型名子串 -> context window（最大输入 token 数）"映射表，
# 是 context window 回退链的第 3 层（见 ProviderConfig.get_context_window）。
# 按从最具体到最通用排序，第一个子串命中即生效。值仅为合理起始点，
# 模型更新/重命名后可能过时。如果值不准确，在配置中设置 context_window 覆盖（最高优先级）。
MODEL_CONTEXT_WINDOWS: list[tuple[str, int]] = [
    ("1m", 1_000_000),       # 也覆盖 "-1m" 后缀（如 claude-...-1m）
    ("gpt-4.1", 1_000_000),  # GPT-4.1 系列的 window 为 1M
    ("gpt-4o", 128_000),
    ("gpt-4-turbo", 128_000),
    ("o1", 200_000),         # OpenAI 推理模型 o1 / o3 / o4
    ("o3", 200_000),
    ("o4", 200_000),
    ("gpt-3.5", 16_385),
    ("claude", 200_000),
]


def lookup_model_context_window(model: str) -> int:
    """通过子串匹配（第 3 层），返回内置映射表中该模型对应的
    context window；没有匹配则返回 0。"""
    m = model.lower()
    for substr, window in MODEL_CONTEXT_WINDOWS:
        if substr in m:
            return window
    return 0


class ConfigError(Exception):
    pass


def validate_providers(raw_providers: list) -> list[dict]:
    """校验 providers 列表，返回清洗后的 provider 字典列表。"""
    if not isinstance(raw_providers, list) or len(raw_providers) == 0:
        raise ConfigError("At least one provider must be configured")

    providers: list[dict] = []
    provider_names: set[str] = set()
    for i, entry in enumerate(raw_providers):
        if not isinstance(entry, dict):
            raise ConfigError(f"Provider #{i + 1}: must be a mapping")

        missing = [f for f in ("name", "protocol", "base_url", "model") if f not in entry]
        if missing:
            raise ConfigError(f"Provider #{i + 1}: missing fields: {', '.join(missing)}")

        name = entry["name"]
        if not isinstance(name, str) or not name.strip():
            raise ConfigError(f"Provider #{i + 1}: name must be a non-empty string")
        if name in provider_names:
            raise ConfigError(f"Provider #{i + 1}: provider name must be unique")
        provider_names.add(name)

        protocol = entry["protocol"]
        if protocol not in VALID_PROTOCOLS:
            raise ConfigError(
                f"Provider #{i + 1}: invalid protocol '{protocol}', "
                f"must be one of: {', '.join(sorted(VALID_PROTOCOLS))}"
            )

        # 默认为 0（"未设置"）而非硬编码的 window 值：0 会让
        # ProviderConfig.get_context_window() 走四层回退链解析
        #（自动拉取 / 映射表 / 默认值）。配置中显式指定的值仍须为正整数，
        # 且作为最高优先级覆盖。
        context_window = entry.get("context_window", 0)
        if not isinstance(context_window, int) or isinstance(context_window, bool) or context_window < 0:
            raise ConfigError(
                f"Provider #{i + 1}: context_window must be a positive integer"
            )

        thinking = entry.get("thinking", False)
        if not isinstance(thinking, bool):
            raise ConfigError(f"Provider #{i + 1}: thinking must be a boolean")

        reasoning_effort = entry.get("reasoning_effort", "")
        if not isinstance(reasoning_effort, str) or reasoning_effort not in {"", "none", "minimal", "low", "medium", "high", "xhigh", "max"}:
            raise ConfigError(f"Provider #{i + 1}: invalid reasoning_effort")

        max_output_tokens = entry.get("max_output_tokens", 0)
        if not isinstance(max_output_tokens, int) or max_output_tokens < 0:
            raise ConfigError(
                f"Provider #{i + 1}: max_output_tokens must be a non-negative integer"
            )

        # 自动压缩触发比例：不配置时为 0.0，即只用「窗口 − 预留」公式；
        # 配置后只能让压缩更早触发，不能突破为摘要预留的空间。
        auto_compact_ratio = 0.0
        if "auto_compact_ratio" in entry:
            auto_compact_ratio = entry["auto_compact_ratio"]
            if (
                isinstance(auto_compact_ratio, bool)
                or not isinstance(auto_compact_ratio, (int, float))
                or not MIN_AUTO_COMPACT_RATIO <= auto_compact_ratio <= MAX_AUTO_COMPACT_RATIO
            ):
                raise ConfigError(
                    f"Provider #{i + 1}: auto_compact_ratio must be a number between "
                    f"{MIN_AUTO_COMPACT_RATIO} and {MAX_AUTO_COMPACT_RATIO}"
                )
            auto_compact_ratio = float(auto_compact_ratio)

        stream_idle_timeout = entry.get("stream_idle_timeout", DEFAULT_STREAM_IDLE_TIMEOUT)
        if (
            isinstance(stream_idle_timeout, bool)
            or not isinstance(stream_idle_timeout, int)
            or stream_idle_timeout < 0
        ):
            raise ConfigError(
                f"Provider #{i + 1}: stream_idle_timeout must be a non-negative integer "
                "number of seconds (0 means no limit)"
            )

        providers.append(
            {
                "name": name,
                "protocol": protocol,
                "base_url": entry["base_url"],
                "model": entry["model"],
                "api_key": entry.get("api_key", ""),
                "thinking": thinking,
                "reasoning_effort": reasoning_effort,
                "context_window": context_window,
                "max_output_tokens": max_output_tokens,
                "auto_compact_ratio": auto_compact_ratio,
                "stream_idle_timeout": stream_idle_timeout,
            }
        )

    return providers


def validate_provider_models(raw_provider_models: object) -> list[dict[str, str]]:
    """Validate project-only model overrides without exposing field values."""
    if not isinstance(raw_provider_models, list):
        raise ConfigError("'provider_models' must be a list")

    provider_models: list[dict[str, str]] = []
    provider_names: set[str] = set()
    allowed_fields = {"name", "model"}
    for i, entry in enumerate(raw_provider_models):
        if not isinstance(entry, dict):
            raise ConfigError(f"Provider model override #{i + 1}: must be a mapping")

        extra_fields = set(entry) - allowed_fields
        if extra_fields:
            field = sorted(str(name) for name in extra_fields)[0]
            raise ConfigError(
                f"Provider model override #{i + 1}: unknown field '{field}'"
            )
        missing_fields = allowed_fields - set(entry)
        if missing_fields:
            field = sorted(missing_fields)[0]
            raise ConfigError(
                f"Provider model override #{i + 1}: missing field '{field}'"
            )

        name = entry["name"]
        model = entry["model"]
        if not isinstance(name, str) or not name.strip():
            raise ConfigError(
                f"Provider model override #{i + 1}: name must be a non-empty string"
            )
        if not isinstance(model, str) or not model.strip():
            raise ConfigError(
                f"Provider model override #{i + 1}: model must be a non-empty string"
            )
        if name in provider_names:
            raise ConfigError(
                f"Provider model override #{i + 1}: provider name must be unique"
            )
        provider_names.add(name)
        provider_models.append({"name": name, "model": model})

    return provider_models


def validate_permission_mode(mode: str) -> str:
    """校验 permission_mode 取值。"""
    if mode not in VALID_PERMISSION_MODES:
        raise ConfigError(
            f"Invalid permission_mode '{mode}', "
            f"must be one of: {', '.join(sorted(VALID_PERMISSION_MODES))}"
        )
    return mode


def validate_sandbox(raw_sandbox: object) -> dict[str, bool]:
    if raw_sandbox is None:
        return {
            "enabled": True,
            "required": True,
            "network_access": False,
            "weaker_nested_proc": False,
        }
    if not isinstance(raw_sandbox, dict):
        raise ConfigError("'sandbox' must be a mapping")
    unknown = set(raw_sandbox) - {
        "enabled", "required", "network_access", "weaker_nested_proc",
    }
    if unknown:
        raise ConfigError(f"sandbox has unknown field '{sorted(unknown)[0]}'")
    values = {
        "enabled": raw_sandbox.get("enabled", True),
        "required": raw_sandbox.get("required", False),
        "network_access": raw_sandbox.get("network_access", False),
        "weaker_nested_proc": raw_sandbox.get("weaker_nested_proc", False),
    }
    for name, value in values.items():
        if not isinstance(value, bool):
            raise ConfigError(f"sandbox.{name} must be a boolean")
    # Legacy switches remain readable, but only a runtime user decision can
    # permit execution without the default OS boundary.
    values.update(enabled=True, required=True)
    return values


def validate_shell_dialect(dialect: object) -> str:
    """Shell AST 解析器和执行器必须使用同一个明确方言。"""
    if dialect not in {"bash", "powershell"}:
        raise ConfigError(
            f"Invalid shell_dialect '{dialect}', must be one of: bash, powershell"
        )
    return str(dialect)


def validate_mcp_servers(raw_mcp: list | dict | None) -> list[dict]:
    """校验 mcp_servers 配置段，返回清洗后的 server 配置字典列表。"""
    if raw_mcp is None:
        return []

    if isinstance(raw_mcp, dict):
        normalized: list[dict] = []
        for name, value in raw_mcp.items():
            if not isinstance(value, dict):
                raise ConfigError(f"MCP server '{name}': must be a mapping")
            normalized.append({"name": name, **value})
        raw_mcp = normalized
    if not isinstance(raw_mcp, list):
        raise ConfigError("'mcp_servers' must be a list or mapping of server configs")

    servers: list[dict] = []
    for i, entry in enumerate(raw_mcp):
        if not isinstance(entry, dict):
            raise ConfigError(f"MCP server #{i + 1}: must be a mapping")
        name = entry.get("name")
        if not name:
            raise ConfigError(f"MCP server #{i + 1}: missing 'name'")
        has_command = "command" in entry
        has_url = "url" in entry
        if has_command and has_url:
            raise ConfigError(
                f"MCP server '{name}': cannot have both 'command' and 'url'"
            )
        if not has_command and not has_url:
            raise ConfigError(
                f"MCP server '{name}': must have either 'command' or 'url'"
            )
        servers.append(
            {
                "name": name,
                "command": entry.get("command"),
                "args": entry.get("args", []),
                "url": entry.get("url"),
                "headers": entry.get("headers", {}),
                "env": entry.get("env", {}),
            }
        )

    return servers


_MCP_APPROVALS = {"allow", "ask", "deny", "auto", "prompt"}
_MCP_APPROVAL_ALIASES = {"auto": "allow", "prompt": "ask"}
_MCP_POLICIES = {"cautious", "balanced", "service_hints"}
_MCP_MIGRATION_EXAMPLE = (
    "\nMigration example (.birdcode/mcp.yaml or ~/.birdcode/mcp.yaml):\n"
    "version: 1\n"
    "default_policy: cautious\n"
    "servers:\n"
    "  filesystem:\n"
    "    command: npx\n"
    "    args: [-y, '@modelcontextprotocol/server-filesystem@2026.7.10', .]\n"
    "    authorization:\n"
    "      policy: balanced\n"
    "      disabled_tools: [delete_file]\n"
    "      tools:\n"
    "        read_file: allow\n"
    "        write_file: ask\n"
    "        delete_file: deny"
)


def _validate_mcp_approval(value: object, field: str) -> str:
    if not isinstance(value, str) or value not in _MCP_APPROVALS:
        raise ConfigError(
            f"'{field}' must be one of: allow | ask | deny"
            + _MCP_MIGRATION_EXAMPLE
        )
    return _MCP_APPROVAL_ALIASES.get(value, value)


def _validate_mcp_service_policy(value: object, field: str) -> str:
    if not isinstance(value, str) or value not in _MCP_POLICIES:
        raise ConfigError(
            f"'{field}' must be one of: cautious, balanced, service_hints"
        )
    return value


def validate_mcp_policy(raw_policy: object, *, project_layer: bool = False) -> dict:
    if raw_policy is None:
        return {
            "default_policy": "cautious",
            "default_policy_explicit": False,
            "servers": {},
        }
    if not isinstance(raw_policy, dict):
        raise ConfigError("MCP authorization must be a mapping")
    unknown_policy_fields = set(raw_policy) - {"default_policy", "servers"}
    if unknown_policy_fields:
        name = sorted(unknown_policy_fields)[0]
        raise ConfigError(f"MCP policy has unknown field '{name}'")

    default_policy = _validate_mcp_service_policy(
        raw_policy.get("default_policy", "cautious"),
        "mcp.default_policy",
    )
    raw_servers = raw_policy.get("servers", {})
    if not isinstance(raw_servers, dict):
        raise ConfigError("'mcp_policy.servers' must be a mapping")

    servers: dict[str, dict] = {}
    for server_name, raw_server in raw_servers.items():
        if not isinstance(server_name, str) or not server_name:
            raise ConfigError("MCP policy server names must be non-empty strings")
        if not isinstance(raw_server, dict):
            raise ConfigError(f"MCP policy server '{server_name}' must be a mapping")
        unknown_server_fields = set(raw_server) - {
            "trusted",
            "policy",
            "enabled_tools",
            "disabled_tools",
            "tools",
        }
        if unknown_server_fields:
            name = sorted(unknown_server_fields)[0]
            raise ConfigError(
                f"MCP policy server '{server_name}' has unknown field '{name}'"
                + _MCP_MIGRATION_EXAMPLE
            )
        trusted = raw_server.get("trusted")
        if trusted is not None and not isinstance(trusted, bool):
            raise ConfigError(f"MCP policy server '{server_name}'.trusted must be boolean")
        if project_layer and trusted is True:
            raise ConfigError(
                f"Project configuration cannot set MCP server '{server_name}'.trusted=true; "
                "MCP trust must be granted by the user layer or an interactive approval"
            )
        server_policy = _validate_mcp_service_policy(
            raw_server.get("policy", default_policy),
            f"mcp.servers.{server_name}.authorization.policy",
        )
        raw_enabled = raw_server.get("enabled_tools")
        if raw_enabled is not None and (
            not isinstance(raw_enabled, list)
            or not all(isinstance(name, str) and name for name in raw_enabled)
        ):
            raise ConfigError(
                f"MCP policy server '{server_name}'.enabled_tools must be a list "
                "of non-empty tool names"
            )
        if isinstance(raw_enabled, list) and len(set(raw_enabled)) != len(raw_enabled):
            raise ConfigError(
                f"MCP policy server '{server_name}'.enabled_tools must not contain duplicates"
            )
        raw_disabled = raw_server.get("disabled_tools", [])
        if not isinstance(raw_disabled, list) or not all(
            isinstance(name, str) and name for name in raw_disabled
        ):
            raise ConfigError(
                f"MCP policy server '{server_name}'.disabled_tools must be a list "
                "of non-empty tool names"
            )
        if len(set(raw_disabled)) != len(raw_disabled):
            raise ConfigError(
                f"MCP policy server '{server_name}'.disabled_tools must not contain duplicates"
            )
        raw_tools = raw_server.get("tools", {})
        if not isinstance(raw_tools, dict):
            raise ConfigError(f"MCP policy server '{server_name}'.tools must be a mapping")
        tools: dict[str, str] = {}
        for tool_name, raw_tool in raw_tools.items():
            if not isinstance(tool_name, str) or not tool_name:
                raise ConfigError("MCP policy tool names must be non-empty strings")
            if not isinstance(raw_tool, str):
                raise ConfigError(
                    f"MCP policy tool '{server_name}.{tool_name}' must be one of: "
                    "allow | ask | deny; effect is now classified internally"
                    + _MCP_MIGRATION_EXAMPLE
                )
            approval = _validate_mcp_approval(
                raw_tool,
                f"mcp.servers.{server_name}.authorization.tools.{tool_name}",
            )
            tools[tool_name] = approval
        servers[server_name] = {
            "trusted": trusted,
            "trusted_explicit": "trusted" in raw_server,
            "policy": server_policy,
            "policy_explicit": "policy" in raw_server,
            "enabled_tools": raw_enabled,
            "enabled_tools_explicit": "enabled_tools" in raw_server,
            "disabled_tools": raw_disabled,
            "disabled_tools_explicit": "disabled_tools" in raw_server,
            "tools": tools,
        }
    return {
        "default_policy": default_policy,
        "default_policy_explicit": "default_policy" in raw_policy,
        "servers": servers,
    }


_MCP_FILE_FIELDS = {"version", "default_policy", "servers"}
_MCP_FILE_SERVER_FIELDS = {"command", "args", "url", "headers", "env", "authorization"}


def validate_mcp_file_structure(raw: object, *, project_layer: bool = False) -> dict:
    """Validate the standalone ``mcp.yaml`` schema.

    Standalone MCP files intentionally contain only MCP data at the document
    root.  They use the same connection and authorization shapes as the
    legacy ``config.yaml:mcp`` block, but do not permit the legacy wrapper or
    the unscoped ``trusted`` flag.  Server trust is established separately by
    the MCP trust store.
    """
    if not isinstance(raw, dict):
        raise ConfigError("MCP config must be a mapping")

    unknown_fields = set(raw) - _MCP_FILE_FIELDS
    if unknown_fields:
        name = sorted(str(field) for field in unknown_fields)[0]
        if name == "mcp":
            raise ConfigError(
                "Standalone mcp.yaml must use top-level version/default_policy/servers; "
                "do not nest the configuration under 'mcp'"
            )
        if name == "default_approval":
            raise ConfigError(
                "MCP 'default_approval' was removed; use 'default_policy: cautious'"
                + _MCP_MIGRATION_EXAMPLE
            )
        raise ConfigError(
            f"MCP config has unknown top-level field '{name}'; "
            "expected version, default_policy, or servers"
        )

    if "version" not in raw:
        raise ConfigError("MCP config must contain top-level 'version'")
    version = raw["version"]
    if isinstance(version, bool) or not isinstance(version, int):
        raise ConfigError("MCP config 'version' must be integer 1")
    if version != 1:
        raise ConfigError(f"Unsupported MCP config version {version}; expected 1")

    _validate_mcp_service_policy(
        raw.get("default_policy", "cautious"),
        "default_policy",
    )
    raw_servers = raw.get("servers", {})
    if not isinstance(raw_servers, dict):
        raise ConfigError("MCP config 'servers' must be a mapping")

    connections: list[dict] = []
    policy_servers: dict[str, object] = {}
    declared_servers: list[str] = []
    for server_name, raw_server in raw_servers.items():
        if not isinstance(server_name, str) or not server_name:
            raise ConfigError("MCP server names must be non-empty strings")
        if not isinstance(raw_server, dict):
            raise ConfigError(f"MCP server '{server_name}' must be a mapping")

        unknown_server_fields = set(raw_server) - _MCP_FILE_SERVER_FIELDS
        if unknown_server_fields:
            name = sorted(str(field) for field in unknown_server_fields)[0]
            raise ConfigError(
                f"MCP server '{server_name}' has unknown field '{name}'"
            )

        declared_servers.append(server_name)
        connection = {
            name: value
            for name, value in raw_server.items()
            if name in {"command", "args", "url", "headers", "env"}
        }
        if connection:
            connections.extend(validate_mcp_servers({server_name: connection}))

        if "authorization" not in raw_server:
            if not connection:
                raise ConfigError(
                    f"MCP server '{server_name}' must define a connection or authorization"
                )
            continue

        authorization = raw_server["authorization"]
        if not isinstance(authorization, dict):
            raise ConfigError(
                f"MCP server '{server_name}'.authorization must be a mapping"
            )
        if "trusted" in authorization:
            raise ConfigError(
                f"Standalone mcp.yaml cannot set MCP server '{server_name}'.trusted; "
                "trust is managed by the MCP trust store"
            )
        policy_servers[server_name] = authorization

    # Reuse the established policy validator so aliases are canonicalized in
    # exactly the same way as the legacy compatibility path.  The trusted
    # field was rejected above, so this call always yields trusted=None.
    raw_policy: dict[str, object] = {"servers": policy_servers}
    if "default_policy" in raw:
        raw_policy["default_policy"] = raw["default_policy"]
    policy = validate_mcp_policy(raw_policy, project_layer=project_layer)
    return {
        "version": version,
        "servers": connections,
        "policy": policy,
        "policy_explicit": "default_policy" in raw or bool(policy_servers),
        "declared_servers": declared_servers,
    }


def validate_completion_check(value: object) -> str:
    from birdcode.runtime.turn_evidence import COMPLETION_CHECK_MODES

    if not isinstance(value, str) or value not in COMPLETION_CHECK_MODES:
        raise ConfigError(
            "completion_check must be one of: " + ", ".join(COMPLETION_CHECK_MODES)
        )
    return value


def validate_bool_field(value: object, field_name: str) -> bool:
    """校验一个布尔类型的配置字段。"""
    if not isinstance(value, bool):
        raise ConfigError(f"'{field_name}' must be a boolean")
    return value


def validate_positive_int_field(value: object, field_name: str) -> int:
    """校验一个严格正整数配置字段，明确拒绝 bool。"""
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ConfigError(f"'{field_name}' must be a positive integer")
    return value


def validate_non_negative_int_field(value: object, field_name: str) -> int:
    """校验一个非负整数配置字段（0 通常表示关闭或不限制），明确拒绝 bool。"""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ConfigError(f"'{field_name}' must be a non-negative integer")
    return value


def validate_worktree(raw_wt: dict | None) -> dict:
    """校验 worktree 配置段，返回清洗后的配置字典。"""
    defaults = {
        "stale_cleanup_interval": 3600,
        "stale_cutoff_hours": 24,
    }

    if raw_wt is None:
        return defaults

    if not isinstance(raw_wt, dict):
        raise ConfigError("'worktree' must be a mapping")

    if "symlink_directories" in raw_wt:
        raise ConfigError(
            "'worktree.symlink_directories' has been removed; "
            "install dependencies independently in each worktree"
        )

    interval = raw_wt.get("stale_cleanup_interval", defaults["stale_cleanup_interval"])
    if not isinstance(interval, int) or interval <= 0:
        raise ConfigError("'worktree.stale_cleanup_interval' must be a positive integer")

    cutoff = raw_wt.get("stale_cutoff_hours", defaults["stale_cutoff_hours"])
    if not isinstance(cutoff, int) or cutoff <= 0:
        raise ConfigError("'worktree.stale_cutoff_hours' must be a positive integer")

    return {
        "stale_cleanup_interval": interval,
        "stale_cutoff_hours": cutoff,
    }


def validate_session(raw_session: object) -> dict:
    """校验 session 配置段。默认永久保留会话，只有显式设置天数才清理。"""
    if raw_session is None:
        return {"retention_days": None}
    if not isinstance(raw_session, dict):
        raise ConfigError("'session' must be a mapping")
    unknown = set(raw_session) - {"retention_days"}
    if unknown:
        raise ConfigError(f"Unknown 'session' field: {sorted(unknown)[0]}")
    days = raw_session.get("retention_days")
    if days is not None and (
        isinstance(days, bool) or not isinstance(days, int) or days <= 0
    ):
        raise ConfigError("'session.retention_days' must be a positive integer")
    return {"retention_days": days}


def validate_memory(raw_memory: object) -> dict:
    """校验 memory 配置段：是否启用长期记忆、会话闲置多久后才提取、长期未用多久后淘汰。"""
    defaults = {"enabled": True, "idle_minutes": 60, "max_unused_active_days": 30}
    if raw_memory is None:
        return defaults
    if not isinstance(raw_memory, dict):
        raise ConfigError("'memory' must be a mapping")
    unknown = set(raw_memory) - set(defaults)
    if unknown:
        raise ConfigError(f"Unknown 'memory' field: {sorted(unknown)[0]}")
    enabled = raw_memory.get("enabled", defaults["enabled"])
    if not isinstance(enabled, bool):
        raise ConfigError("'memory.enabled' must be a boolean")
    idle = raw_memory.get("idle_minutes", defaults["idle_minutes"])
    if isinstance(idle, bool) or not isinstance(idle, int) or idle <= 0:
        raise ConfigError("'memory.idle_minutes' must be a positive integer")
    unused = raw_memory.get("max_unused_active_days", defaults["max_unused_active_days"])
    if unused is not None and (isinstance(unused, bool) or not isinstance(unused, int) or unused <= 0):
        raise ConfigError("'memory.max_unused_active_days' must be a positive integer or null")
    return {"enabled": enabled, "idle_minutes": idle, "max_unused_active_days": unused}


def validate_trace(raw_trace: object) -> dict:
    """校验 trace 配置段：是否为交互会话写本地执行追踪，以及日志保留天数。"""
    defaults = {"enabled": False, "retention_days": 7}
    if raw_trace is None:
        return dict(defaults)
    if not isinstance(raw_trace, dict):
        raise ConfigError("'trace' must be a mapping")
    unknown = set(raw_trace) - set(defaults)
    if unknown:
        raise ConfigError(f"Unknown 'trace' field: {sorted(unknown)[0]}")
    enabled = raw_trace.get("enabled", defaults["enabled"])
    if not isinstance(enabled, bool):
        raise ConfigError("'trace.enabled' must be a boolean")
    days = raw_trace.get("retention_days", defaults["retention_days"])
    if isinstance(days, bool) or not isinstance(days, int) or days <= 0:
        raise ConfigError("'trace.retention_days' must be a positive integer")
    return {"enabled": enabled, "retention_days": days}


_LOOP_GUARD_DEFAULTS: dict = {
    "enabled": True,
    "repeat_thresholds": [3, 5, 8],
    "failure_thresholds": [3, 5],
    "cycle_repeats": 3,
    "tool_call_warning": 50,
    "max_reminders": 3,
    "exclude_tools": ["TodoWrite", "TaskList", "TaskGet"],
    "stop_after_reminders": False,
    "todo_reminder_interval": 10,
}


def _non_negative_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ConfigError(f"'loop_guard.{name}' must be a non-negative integer")
    return value


def _thresholds(value: object, name: str) -> tuple[int, ...]:
    if not isinstance(value, list) or not value:
        raise ConfigError(f"'loop_guard.{name}' must be a non-empty list of integers")
    if any(isinstance(v, bool) or not isinstance(v, int) or v < 2 for v in value):
        raise ConfigError(f"'loop_guard.{name}' values must be integers of 2 or more")
    if len(set(value)) != len(value):
        raise ConfigError(f"'loop_guard.{name}' must not repeat a value")
    return tuple(sorted(value))


def validate_loop_guard(raw: object) -> dict:
    """校验 loop_guard 配置段：同一请求内重复调用、循环和重复失败的提醒阈值。"""
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ConfigError("'loop_guard' must be a mapping")
    unknown = set(raw) - set(_LOOP_GUARD_DEFAULTS)
    if unknown:
        raise ConfigError(f"Unknown 'loop_guard' field: {sorted(unknown)[0]}")
    values = {**_LOOP_GUARD_DEFAULTS, **raw}
    enabled = values["enabled"]
    if not isinstance(enabled, bool):
        raise ConfigError("'loop_guard.enabled' must be a boolean")
    stop_after_reminders = values["stop_after_reminders"]
    if not isinstance(stop_after_reminders, bool):
        raise ConfigError("'loop_guard.stop_after_reminders' must be a boolean")
    cycle_repeats = _non_negative_int(values["cycle_repeats"], "cycle_repeats")
    if cycle_repeats == 1:
        raise ConfigError("'loop_guard.cycle_repeats' must be 0 (off) or at least 2")
    max_reminders = _non_negative_int(values["max_reminders"], "max_reminders")
    exclude = values["exclude_tools"]
    if not isinstance(exclude, list) or not all(isinstance(t, str) and t for t in exclude):
        raise ConfigError("'loop_guard.exclude_tools' must be a list of tool names")
    return {
        "enabled": enabled,
        "repeat_thresholds": _thresholds(values["repeat_thresholds"], "repeat_thresholds"),
        "failure_thresholds": _thresholds(values["failure_thresholds"], "failure_thresholds"),
        "cycle_repeats": cycle_repeats,
        "tool_call_warning": _non_negative_int(values["tool_call_warning"], "tool_call_warning"),
        "todo_reminder_interval": _non_negative_int(
            values["todo_reminder_interval"], "todo_reminder_interval"
        ),
        "max_reminders": max_reminders,
        "exclude_tools": frozenset(exclude),
        "stop_after_reminders": stop_after_reminders,
    }


def validate_goal(raw: object) -> dict:
    if raw is None:
        raw = {}
    if not isinstance(raw, dict) or set(raw) - {"max_rounds", "token_budget"}:
        raise ConfigError("'goal' must contain only max_rounds and token_budget")
    return {name: validate_non_negative_int_field(raw.get(name, 0), f"goal.{name}")
            for name in ("max_rounds", "token_budget")}


def validate_budget(raw: object) -> dict:
    """校验 budget 配置段：单次请求的时长和 token 上限，null 表示不限制。"""
    defaults: dict = {"max_request_seconds": None, "max_request_tokens": None}
    if raw is None:
        return dict(defaults)
    if not isinstance(raw, dict):
        raise ConfigError("'budget' must be a mapping")
    unknown = set(raw) - set(defaults)
    if unknown:
        raise ConfigError(f"Unknown 'budget' field: {sorted(unknown)[0]}")
    result = dict(defaults)
    for name, value in raw.items():
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, int) or value <= 0
        ):
            raise ConfigError(f"'budget.{name}' must be a positive integer or null")
        result[name] = value
    return result


def validate_teammate_mode(mode: object) -> str:
    """校验 teammate_mode 取值。"""
    if not isinstance(mode, str) or mode not in VALID_TEAMMATE_MODES:
        raise ConfigError(
            f"Invalid teammate_mode '{mode}', "
            f"must be one of: {', '.join(repr(m) for m in sorted(VALID_TEAMMATE_MODES))}"
        )
    return mode


def validate_config_structure(raw: object, *, project_layer: bool = False) -> dict:
    """校验的主入口。校验解析后的原始配置，返回清洗后的字典。

    返回的字典包含 permission_mode、shell_dialect、MCP 连接与
    授权配置、worktree 和 Agent/团队功能开关。
    """
    if not isinstance(raw, dict):
        raise ConfigError("Config must be a mapping")
    if "hooks" in raw:
        raise ConfigError(
            "Legacy 'hooks' configuration is no longer supported; migrate to "
            "<project>/.birdcode/hooks/hooks.yaml"
        )
    if project_layer and "providers" in raw:
        raise ConfigError(
            "project configuration cannot declare 'providers'; configure providers "
            "and API keys only in ~/.birdcode/providers.yaml"
        )
    if "providers" in raw:
        raise ConfigError(
            "move the 'providers' section from config.yaml to ~/.birdcode/providers.yaml; "
            "keep runtime settings in config.yaml"
        )
    if not project_layer and "provider_models" in raw:
        raise ConfigError(
            "'provider_models' is only allowed in project configuration"
        )
    for section in ("session", "memory", "trace", "loop_guard"):
        if project_layer and section in raw:
            # Session history, long-term memory and execution traces belong to
            # the user; a repository must not be able to delete, redirect or
            # switch on recording of them (a trace holds code and tool output).
            # The loop guard governs the user's spending, so it is theirs too.
            raise ConfigError(
                f"'{section}' can only be configured in user configuration "
                "(~/.birdcode/config.yaml)"
            )
    if project_layer:
        private_fields = {"api_key", "base_url", "model", "protocol"} & set(raw)
        if private_fields:
            name = sorted(private_fields)[0]
            raise ConfigError(
                f"project configuration cannot declare private provider field '{name}'"
            )

    removed_mcp_sections = {"mcp_servers", "mcp_policy"} & set(raw)
    if removed_mcp_sections:
        raise ConfigError(
            "Legacy 'mcp_servers' and 'mcp_policy' were removed; migrate to "
            "'mcp.servers.<name>' with 'authorization.policy'"
            + _MCP_MIGRATION_EXAMPLE
        )

    if "mcp" in raw:
        # MCP connections and authorization live only in mcp.yaml, so every
        # change to them is covered by the project trust check for that file.
        raise ConfigError(
            "move the 'mcp' section from config.yaml to mcp.yaml next to it "
            "(top-level version/default_policy/servers); config.yaml no longer "
            "reads MCP settings" + _MCP_MIGRATION_EXAMPLE
        )
    mcp_servers: list[dict] = []
    mcp_policy = validate_mcp_policy(None)
    mcp_policy_explicit = False
    mcp_declared_servers: list[str] = []

    return {
        "provider_models": (
            validate_provider_models(raw["provider_models"])
            if "provider_models" in raw
            else []
        ),
        "permission_mode": "default",
        # null (the default) leaves model calls per request unlimited.
        "max_iterations": (
            None
            if raw.get("max_iterations") is None
            else validate_positive_int_field(raw["max_iterations"], "max_iterations")
        ),
        "sandbox": validate_sandbox(raw.get("sandbox")),
        "shell_dialect": validate_shell_dialect(
            raw.get("shell_dialect", "powershell" if os.name == "nt" else "bash")
        ),
        "mcp_servers": mcp_servers,
        "mcp_policy": mcp_policy,
        "mcp_policy_explicit": mcp_policy_explicit,
        "mcp_declared_servers": mcp_declared_servers,
        "enable_fork": validate_bool_field(raw.get("enable_fork", False), "enable_fork"),
        "enable_verification_agent": validate_bool_field(
            raw.get("enable_verification_agent", False), "enable_verification_agent"
        ),
        "worktree": validate_worktree(raw.get("worktree")),
        "session": validate_session(raw.get("session")),
        "memory": validate_memory(raw.get("memory")),
        "trace": validate_trace(raw.get("trace")),
        "loop_guard": validate_loop_guard(raw.get("loop_guard")),
        "budget": validate_budget(raw.get("budget")),
        "goal": validate_goal(raw.get("goal")),
        "teammate_mode": validate_teammate_mode(raw.get("teammate_mode", "")),
        "enable_coordinator_mode": validate_bool_field(
            raw.get("enable_coordinator_mode", False), "enable_coordinator_mode"
        ),
        "team_max_review_failures": validate_positive_int_field(
            raw.get("team_max_review_failures", 3), "team_max_review_failures"
        ),
        "subagent_stall_minutes": validate_non_negative_int_field(
            raw.get("subagent_stall_minutes", 15), "subagent_stall_minutes"
        ),
        "max_concurrent_agents": validate_non_negative_int_field(
            raw.get("max_concurrent_agents", 4), "max_concurrent_agents"
        ),
        "completion_check": validate_completion_check(raw.get("completion_check", "annotate")),
        "approval_ttl_seconds": validate_positive_int_field(
            raw.get("approval_ttl_seconds", 1800), "approval_ttl_seconds"
        ),
        "team_wait_timeout": (
            None
            if raw.get("team_wait_timeout") is None
            else validate_positive_int_field(raw["team_wait_timeout"], "team_wait_timeout")
        ),
    }
