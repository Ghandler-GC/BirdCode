from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from mcp import types as mcp_types

from birdcode.config import ConfigError, MCPServerConfig, ProjectTrustStore, load_config
from birdcode.mcp.manager import MCPManager
from birdcode.mcp.tool_wrapper import MCPToolWrapper
from birdcode.permissions.mcp_policy import (
    MCPAuditedServerProfile,
    MCPAuditedTool,
    MCPPolicyConfig,
    MCPRuleStore,
    MCPServerPolicyConfig,
    MCPToolAssessment,
    MCPToolHints,
    MCPToolIdentity,
    MCPToolOverride,
    MCPToolPolicy,
    MCPToolProfileRegistry,
    describe_mcp_permission,
    mcp_server_fingerprint,
    mcp_tool_definition_fingerprint,
    redact_mcp_arguments,
)
from birdcode.permissions.modes import PermissionMode
from birdcode.tools import ToolRegistry


def _identity(definition: str = "sha256:definition") -> MCPToolIdentity:
    return MCPToolIdentity(
        server="filesystem",
        tool="read_file",
        server_fingerprint="sha256:server",
        tool_definition_fingerprint=definition,
    )


def _assessment(
    effect: str = "unknown", source: str = "unknown", matched: bool = False
) -> MCPToolAssessment:
    return MCPToolAssessment(effect=effect, source=source, matched=matched)


def _policy(
    *,
    policy: str = "cautious",
    override: str | None = None,
    store: MCPRuleStore | None = None,
    enabled_tools: tuple[str, ...] | None = None,
    disabled_tools: tuple[str, ...] = (),
) -> MCPToolPolicy:
    tools = {} if override is None else {"read_file": MCPToolOverride(override)}
    return MCPToolPolicy(
        MCPPolicyConfig(
            default_policy="cautious",
            servers={
                "filesystem": MCPServerPolicyConfig(
                    trusted=True,
                    policy=policy,
                    enabled_tools=enabled_tools,
                    disabled_tools=disabled_tools,
                    tools=tools,
                )
            },
        ),
        rule_store=store,
    )


def test_load_config_parses_service_level_authorization(
    tmp_path: Path, *, split_config
) -> None:
    config_file = tmp_path / "config.yaml"
    split_config(
        config_file,
        "providers:\n"
        "  - name: test\n"
        "    protocol: openai\n"
        "    base_url: http://localhost\n"
        "    model: test\n"
        "mcp:\n"
        "  default_policy: cautious\n"
        "  servers:\n"
        "    filesystem:\n"
        "      command: npx\n"
        "      args: ['-y', '@modelcontextprotocol/server-filesystem@2026.7.10', '.']\n"
        "      authorization:\n"
        "        policy: balanced\n"
        "        enabled_tools: [read_file, list_directory, write_file]\n"
        "        disabled_tools: [delete_file]\n"
        "        tools:\n"
        "          read_file: allow\n"
        "          write_file: ask\n"
        "          delete_file: deny\n",
        encoding="utf-8",
    )

    config = load_config(config_file)

    server = config.mcp_policy.servers["filesystem"]
    assert config.mcp_policy.default_policy == "cautious"
    assert server.policy == "balanced"
    assert server.enabled_tools == ("read_file", "list_directory", "write_file")
    assert server.disabled_tools == ("delete_file",)
    assert server.tools["read_file"] == MCPToolOverride("allow")
    assert server.tools["write_file"] == MCPToolOverride("ask")
    assert server.tools["delete_file"] == MCPToolOverride("deny")


def test_load_config_canonicalizes_legacy_mcp_approval_names(
    tmp_path: Path, *, split_config
) -> None:
    config_file = tmp_path / "config.yaml"
    split_config(
        config_file,
        "providers:\n"
        "  - name: test\n"
        "    protocol: openai\n"
        "    base_url: http://localhost\n"
        "    model: test\n"
        "mcp:\n"
        "  servers:\n"
        "    filesystem:\n"
        "      command: filesystem-mcp\n"
        "      authorization:\n"
        "        tools:\n"
        "          read_file: auto\n"
        "          write_file: prompt\n",
        encoding="utf-8",
    )

    config = load_config(config_file)

    tools = config.mcp_policy.servers["filesystem"].tools
    assert tools["read_file"] == MCPToolOverride("allow")
    assert tools["write_file"] == MCPToolOverride("ask")


def test_load_config_defaults_to_dynamic_mcp_tool_discovery(
    tmp_path: Path, *, split_config
) -> None:
    config_file = tmp_path / "config.yaml"
    split_config(
        config_file,
        "providers:\n"
        "  - name: test\n"
        "    protocol: openai\n"
        "    base_url: http://localhost\n"
        "    model: test\n"
        "mcp:\n"
        "  servers:\n"
        "    filesystem:\n"
        "      command: filesystem-mcp\n"
        "      authorization:\n"
        "        policy: cautious\n",
        encoding="utf-8",
    )

    config = load_config(config_file)

    server = config.mcp_policy.servers["filesystem"]
    assert server.enabled_tools is None
    assert server.disabled_tools == ()


@pytest.mark.parametrize(
    ("legacy", "message"),
    [
        ("mcp_servers:\n  filesystem:\n    command: x\n", "removed"),
        ("mcp_policy:\n  default_approval: prompt\n", "removed"),
        ("mcp:\n  default_approval: prompt\n", "default_policy"),
        (
            "mcp:\n  servers:\n    filesystem:\n      command: x\n"
            "      authorization:\n        default_approval: prompt\n",
            "policy",
        ),
        (
            "mcp:\n  servers:\n    filesystem:\n      command: x\n"
            "      authorization:\n        tools:\n          read_file:\n"
            "            effect: read\n            approval: auto\n",
            "auto | prompt | deny",
        ),
        (
            "mcp:\n  servers:\n    filesystem:\n      command: x\n"
            "      authorization:\n        tools:\n          read_file: writes\n",
            "auto | prompt | deny",
        ),
    ],
)
def test_removed_mcp_authorization_formats_fail_with_migration_help(
    tmp_path: Path, legacy: str, message: str, *, split_config
) -> None:
    config_file = tmp_path / "config.yaml"
    split_config(
        config_file,
        "providers:\n"
        "  - name: test\n"
        "    protocol: openai\n"
        "    base_url: http://localhost\n"
        "    model: test\n" + legacy,
        encoding="utf-8",
    )

    with pytest.raises(ConfigError, match=message) as exc_info:
        load_config(config_file)

    assert "authorization:\n" in str(exc_info.value)


def test_layered_config_replaces_enabled_tools_and_merges_tool_overrides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, split_config
) -> None:
    home = tmp_path / "home"
    project = tmp_path / "project"
    user_config = home / ".birdcode" / "config.yaml"
    project_config = project / ".birdcode" / "config.yaml"
    user_config.parent.mkdir(parents=True)
    project_config.parent.mkdir(parents=True)
    base = (
        "providers:\n  - name: test\n    protocol: openai\n"
        "    base_url: http://localhost\n    model: test\n"
    )
    split_config(
        user_config,
        base + "mcp:\n  servers:\n    filesystem:\n      command: filesystem-mcp\n"
        "      authorization:\n        policy: balanced\n"
        "        enabled_tools: [read_file, write_file]\n"
        "        disabled_tools: [delete_file, move_file]\n"
        "        tools:\n          read_file: auto\n          write_file: prompt\n",
        encoding="utf-8",
    )
    project_config.with_name("mcp.yaml").write_text(
        "version: 1\nservers:\n  filesystem:\n    authorization:\n"
        "      enabled_tools: [read_file]\n"
        "      disabled_tools: [move_file]\n"
        "      tools:\n        write_file: deny\n",
        encoding="utf-8",
    )
    monkeypatch.setattr("birdcode.config.Path.home", lambda: home)
    trust_store = ProjectTrustStore(tmp_path / "trusted-projects.json")
    trust_store.trust(project)

    config = load_config(project_root=project, trust_store=trust_store)

    server = config.mcp_policy.servers["filesystem"]
    assert server.enabled_tools == ("read_file",)
    assert server.disabled_tools == ("move_file",)
    assert server.policy == "balanced"
    assert server.tools == {
        "read_file": MCPToolOverride("allow"),
        "write_file": MCPToolOverride("deny"),
    }


@pytest.mark.parametrize(
    "disabled_tools",
    ["read_file", ["read_file", "read_file"], ["", "write_file"]],
)
def test_disabled_tools_rejects_invalid_or_duplicate_names(
    tmp_path: Path, disabled_tools: object, *, split_config
) -> None:
    config_file = tmp_path / "config.yaml"
    split_config(
        config_file,
        "providers:\n"
        "  - name: test\n"
        "    protocol: openai\n"
        "    base_url: http://localhost\n"
        "    model: test\n"
        "mcp:\n"
        "  servers:\n"
        "    filesystem:\n"
        "      command: filesystem-mcp\n"
        "      authorization:\n"
        f"        disabled_tools: {disabled_tools!r}\n",
        encoding="utf-8",
    )

    with pytest.raises(ConfigError, match="disabled_tools"):
        load_config(config_file)


@pytest.mark.parametrize("mode", list(PermissionMode))
def test_tool_deny_is_a_hard_boundary(mode: PermissionMode) -> None:
    decision = _policy(override="deny").evaluate(
        _identity(), MCPToolHints(), _assessment(), mode
    )
    assert decision.effect == "deny"


@pytest.mark.parametrize("mode", list(PermissionMode))
def test_disabled_tool_is_a_hard_boundary_even_when_enabled(
    mode: PermissionMode,
) -> None:
    policy = _policy(
        enabled_tools=("read_file",),
        disabled_tools=("read_file",),
    )

    decision = policy.evaluate(
        _identity(), MCPToolHints(), _assessment(), mode
    )

    assert decision.effect == "deny"
    assert "disabled" in decision.reason


def test_cautious_does_not_auto_allow_locally_audited_read() -> None:
    decision = _policy(policy="cautious").evaluate(
        _identity(),
        MCPToolHints(),
        _assessment("read", "local_profile", True),
        PermissionMode.DEFAULT,
    )
    assert decision.effect == "ask"


def test_balanced_auto_allows_locally_audited_read() -> None:
    decision = _policy(policy="balanced").evaluate(
        _identity(),
        MCPToolHints(),
        _assessment("read", "local_profile", True),
        PermissionMode.DEFAULT,
    )
    assert decision.effect == "allow"
    assert decision.assessment_source == "local_profile"


def test_only_service_hints_policy_accepts_read_only_hint() -> None:
    balanced = _policy(policy="balanced").evaluate(
        _identity(),
        MCPToolHints(read_only=True),
        _assessment(),
        PermissionMode.DEFAULT,
    )
    service_hints = _policy(policy="service_hints").evaluate(
        _identity(), MCPToolHints(read_only=True), _assessment(), PermissionMode.DEFAULT
    )
    assert balanced.effect == "ask"
    assert service_hints.effect == "allow"
    assert service_hints.assessment_source == "service_hint"


@pytest.mark.parametrize(
    ("override", "assessment", "hints"),
    [
        ("allow", _assessment(), MCPToolHints()),
        (None, _assessment(), MCPToolHints(read_only=True)),
        (None, _assessment("write", "local_profile", True), MCPToolHints()),
    ],
)
def test_plan_only_allows_locally_audited_read(
    override: str | None, assessment: MCPToolAssessment, hints: MCPToolHints
) -> None:
    decision = _policy(policy="service_hints", override=override).evaluate(
        _identity(), hints, assessment, PermissionMode.PLAN
    )
    assert decision.effect == "deny"


def test_explicit_ask_wins_over_persisted_allow(tmp_path: Path) -> None:
    store = MCPRuleStore(tmp_path / "rules.yaml")
    policy = _policy(override="ask", store=store)
    assert policy.allow_always(_identity()) is True

    decision = policy.evaluate(
        _identity(), MCPToolHints(), _assessment(), PermissionMode.DEFAULT
    )

    assert decision.effect == "ask"
    assert decision.persistence_allowed is False


def test_persistent_allow_is_invalidated_by_tool_definition_change(
    tmp_path: Path,
) -> None:
    store = MCPRuleStore(tmp_path / "rules.yaml")
    policy = _policy(store=store)
    assert policy.allow_always(_identity("sha256:v1")) is True

    allowed = policy.evaluate(
        _identity("sha256:v1"), MCPToolHints(), _assessment(), PermissionMode.DONT_ASK
    )
    changed = policy.evaluate(
        _identity("sha256:v2"), MCPToolHints(), _assessment(), PermissionMode.DONT_ASK
    )

    assert allowed.effect == "allow"
    assert changed.effect == "deny"
    raw = (tmp_path / "rules.yaml").read_text(encoding="utf-8")
    assert "sha256:v1" in raw
    assert "arguments" not in raw


def test_legacy_rule_store_entries_are_not_loaded(tmp_path: Path) -> None:
    path = tmp_path / "rules.yaml"
    path.write_text(
        "version: 1\nrules:\n  - server: filesystem\n    tool: read_file\n"
        "    server_fingerprint: sha256:server\n    decision: allow\n",
        encoding="utf-8",
    )

    assert MCPRuleStore(path).load_allowed() == set()


def test_server_fingerprint_binds_environment_and_headers() -> None:
    base = MCPServerConfig(
        name="service",
        command="server",
        args=["--stdio"],
        env={"MODE": "safe"},
    )
    changed_env = MCPServerConfig(
        name="service",
        command="server",
        args=["--stdio"],
        env={"MODE": "write"},
    )
    http_a = MCPServerConfig(
        name="remote", url="https://example.com/mcp", headers={"X-Tenant": "a"}
    )
    http_b = MCPServerConfig(
        name="remote", url="https://example.com/mcp", headers={"X-Tenant": "b"}
    )

    assert mcp_server_fingerprint(base) != mcp_server_fingerprint(changed_env)
    assert mcp_server_fingerprint(http_a) != mcp_server_fingerprint(http_b)


def test_tool_definition_fingerprint_is_canonical_and_sensitive_to_contract() -> None:
    first = mcp_types.Tool(
        name="read_file",
        description="Read a file",
        inputSchema={"type": "object", "properties": {"path": {"type": "string"}}},
        annotations=mcp_types.ToolAnnotations(readOnlyHint=True),
    )
    reordered = mcp_types.Tool(
        name="read_file",
        description="Read a file",
        inputSchema={"properties": {"path": {"type": "string"}}, "type": "object"},
        annotations=mcp_types.ToolAnnotations(readOnlyHint=True),
    )
    changed = mcp_types.Tool(
        name="read_file",
        description="Read a file",
        inputSchema={"type": "object", "properties": {"path": {"type": "string"}}},
        annotations=mcp_types.ToolAnnotations(readOnlyHint=False),
    )

    assert mcp_tool_definition_fingerprint(first) == mcp_tool_definition_fingerprint(reordered)
    assert mcp_tool_definition_fingerprint(first) != mcp_tool_definition_fingerprint(changed)


def test_profile_requires_pinned_package_and_exact_tool_contract() -> None:
    registry = MCPToolProfileRegistry(
        profiles=(
            MCPAuditedServerProfile(
                name="filesystem-2026.7.10",
                command="npx",
                package="@modelcontextprotocol/server-filesystem@2026.7.10",
                tools={
                    "read_file": MCPAuditedTool(
                        effect="read",
                        definition_fingerprint="sha256:audited",
                    )
                },
            ),
        )
    )
    pinned = MCPServerConfig(
        name="filesystem",
        command="npx",
        args=["-y", "@modelcontextprotocol/server-filesystem@2026.7.10", "."],
    )
    unpinned = MCPServerConfig(
        name="filesystem",
        command="npx",
        args=["-y", "@modelcontextprotocol/server-filesystem", "."],
    )

    matched = registry.assess(pinned, _identity("sha256:audited"))
    drifted = registry.assess(pinned, _identity("sha256:changed"))
    unknown = registry.assess(unpinned, _identity("sha256:audited"))

    assert matched == _assessment("read", "local_profile", True)
    assert drifted.source == "local_profile"
    assert drifted.matched is False
    assert drifted.effect == "unknown"
    assert unknown.source == "unknown"


def test_builtin_filesystem_profile_matches_only_audited_release() -> None:
    config = MCPServerConfig(
        name="filesystem",
        command="npx",
        args=["-y", "@modelcontextprotocol/server-filesystem@2026.7.10", "."],
    )
    identity = MCPToolIdentity(
        server="filesystem",
        tool="read_file",
        server_fingerprint=mcp_server_fingerprint(config),
        tool_definition_fingerprint=(
            "sha256:2837701b6da8a6366f51c59d685f8e03"
            "f4e84e9462fbe19db1d41ae7065df51f"
        ),
    )

    assert MCPToolProfileRegistry().assess(config, identity) == _assessment(
        "read", "local_profile", True
    )


@pytest.mark.asyncio
async def test_enabled_tools_are_filtered_before_registry_registration() -> None:
    config = MCPServerConfig(name="filesystem", command="filesystem-mcp")
    policy = MCPToolPolicy(
        MCPPolicyConfig(
            servers={
                "filesystem": MCPServerPolicyConfig(
                    trusted=True,
                    enabled_tools=("read_file", "delete_file"),
                    disabled_tools=("delete_file",),
                )
            }
        )
    )
    client = MagicMock()
    client.connect = AsyncMock()
    client.list_tools = AsyncMock(
        return_value=[
            mcp_types.Tool(name="read_file", inputSchema={"type": "object"}),
            mcp_types.Tool(name="delete_file", inputSchema={"type": "object"}),
            mcp_types.Tool(name="unknown_file", inputSchema={"type": "object"}),
        ]
    )
    manager = MCPManager(policy)
    manager.load_configs([config])
    registry = ToolRegistry()

    with patch.object(manager, "_new_client", return_value=client):
        errors = await manager.register_all_tools(registry)

    assert errors == []
    assert registry.get("mcp__filesystem__read_file") is not None
    assert registry.get("mcp__filesystem__delete_file") is None
    assert manager.server_status("filesystem").discovered_tools == 3
    assert manager.server_status("filesystem").registered_tools == 1
    assert manager.server_status("filesystem").filtered_tools == 2
    assert manager.server_status("filesystem").sandbox == "missing (stdio unavailable)"


@pytest.mark.asyncio
async def test_disabled_tools_can_filter_without_an_enabled_allowlist() -> None:
    config = MCPServerConfig(name="filesystem", command="filesystem-mcp")
    policy = MCPToolPolicy(
        MCPPolicyConfig(
            servers={
                "filesystem": MCPServerPolicyConfig(
                    trusted=True,
                    disabled_tools=("delete_file",),
                )
            }
        )
    )
    client = MagicMock()
    client.connect = AsyncMock()
    client.list_tools = AsyncMock(
        return_value=[
            mcp_types.Tool(name="read_file", inputSchema={"type": "object"}),
            mcp_types.Tool(name="delete_file", inputSchema={"type": "object"}),
            mcp_types.Tool(name="new_tool", inputSchema={"type": "object"}),
        ]
    )
    manager = MCPManager(policy)
    manager.load_configs([config])
    registry = ToolRegistry()

    with patch.object(manager, "_new_client", return_value=client):
        errors = await manager.register_all_tools(registry)

    assert errors == []
    assert registry.get("mcp__filesystem__read_file") is not None
    assert registry.get("mcp__filesystem__new_tool") is not None
    assert registry.get("mcp__filesystem__delete_file") is None
    assert manager.server_status("filesystem").registered_tools == 2
    assert manager.server_status("filesystem").filtered_tools == 1


@pytest.mark.asyncio
async def test_omitted_tool_filters_register_all_discovered_tools() -> None:
    config = MCPServerConfig(name="filesystem", command="filesystem-mcp")
    policy = MCPToolPolicy(
        MCPPolicyConfig(
            servers={
                "filesystem": MCPServerPolicyConfig(trusted=True),
            }
        )
    )
    client = MagicMock()
    client.connect = AsyncMock()
    client.list_tools = AsyncMock(
        return_value=[
            mcp_types.Tool(name="read_file", inputSchema={"type": "object"}),
            mcp_types.Tool(name="new_tool", inputSchema={"type": "object"}),
        ]
    )
    manager = MCPManager(policy)
    manager.load_configs([config])
    registry = ToolRegistry()

    with patch.object(manager, "_new_client", return_value=client):
        errors = await manager.register_all_tools(registry)

    assert errors == []
    assert registry.get("mcp__filesystem__read_file") is not None
    assert registry.get("mcp__filesystem__new_tool") is not None
    assert manager.server_status("filesystem").discovered_tools == 2
    assert manager.server_status("filesystem").registered_tools == 2
    assert manager.server_status("filesystem").filtered_tools == 0


@pytest.mark.asyncio
async def test_empty_enabled_tools_registers_nothing() -> None:
    config = MCPServerConfig(name="filesystem", command="filesystem-mcp")
    policy = MCPToolPolicy(
        MCPPolicyConfig(
            servers={
                "filesystem": MCPServerPolicyConfig(
                    trusted=True,
                    enabled_tools=(),
                )
            }
        )
    )
    client = MagicMock()
    client.connect = AsyncMock()
    client.list_tools = AsyncMock(
        return_value=[
            mcp_types.Tool(name="read_file", inputSchema={"type": "object"})
        ]
    )
    manager = MCPManager(policy)
    manager.load_configs([config])
    registry = ToolRegistry()

    with patch.object(manager, "_new_client", return_value=client):
        errors = await manager.register_all_tools(registry)

    assert errors == []
    assert registry.get("mcp__filesystem__read_file") is None
    assert manager.server_status("filesystem").registered_tools == 0
    assert manager.server_status("filesystem").filtered_tools == 1


def test_wrapper_binds_definition_fingerprint_and_assessment() -> None:
    tool = mcp_types.Tool(
        name="read_file",
        inputSchema={"type": "object", "properties": {}},
    )
    assessment = _assessment("read", "local_profile", True)

    wrapper = MCPToolWrapper(
        "filesystem",
        tool,
        MagicMock(),
        server_fingerprint="sha256:server",
        assessment=assessment,
    )

    assert wrapper.mcp_identity.tool_definition_fingerprint
    assert wrapper.mcp_assessment == assessment


def test_mcp_permission_description_redacts_sensitive_arguments() -> None:
    arguments = {
        "path": "/workspace/readme.md",
        "api_key": "secret-value",
        "nested": {"Authorization": "Bearer hidden", "query": "safe"},
    }

    redacted = redact_mcp_arguments(arguments)
    description = describe_mcp_permission(
        _identity(),
        "balanced",
        _assessment("read", "local_profile", True),
        MCPToolHints(read_only=True, destructive=False),
        arguments,
    )

    assert redacted["api_key"] == "[REDACTED]"
    assert redacted["nested"]["Authorization"] == "[REDACTED]"
    assert "secret-value" not in description
    assert "Bearer hidden" not in description
    assert "Policy: balanced" in description
    assert "Local assessment: read (local_profile, matched)" in description
    assert "Service annotations: readOnly=True, destructive=False" in description


@pytest.mark.asyncio
async def test_explicit_prompt_cannot_be_persisted_by_forged_response(
    tmp_path: Path,
) -> None:
    from runtime_support import ScriptedClient
    from birdcode.conversation import ConversationManager
    from birdcode.permissions import (
        DangerousCommandDetector,
        PathSandbox,
        PermissionChecker,
        RuleEngine,
    )
    from birdcode.runtime.events import PermissionRequest, PermissionResponse
    from birdcode.tools.base import StreamEnd, TextDelta, ToolCallComplete
    from runtime_support import Agent

    class FakeLLMClient(ScriptedClient):
        def __init__(self) -> None:
            self.calls = 0

        async def stream(self, conversation, system="", tools=None):
            self.calls += 1
            if self.calls == 1:
                yield ToolCallComplete("m1", "mcp__filesystem__write_file", {})
            else:
                yield TextDelta("done")
            yield StreamEnd("end_turn", input_tokens=1, output_tokens=1)

    mcp_client = MagicMock()
    mcp_client.is_alive = True
    mcp_client.call_tool = AsyncMock(
        return_value=mcp_types.CallToolResult(
            content=[mcp_types.TextContent(type="text", text="ok")]
        )
    )
    wrapper = MCPToolWrapper(
        "filesystem",
        mcp_types.Tool(name="write_file", inputSchema={"type": "object"}),
        mcp_client,
        server_fingerprint="sha256:server",
    )
    registry = ToolRegistry()
    registry.register(wrapper)
    store_path = tmp_path / "mcp-rules.yaml"
    policy = MCPToolPolicy(
        MCPPolicyConfig(
            servers={
                "filesystem": MCPServerPolicyConfig(
                    trusted=True,
                    tools={"write_file": MCPToolOverride("ask")},
                )
            }
        ),
        rule_store=MCPRuleStore(store_path),
    )
    checker = PermissionChecker(
        detector=DangerousCommandDetector(),
        sandbox=PathSandbox(str(tmp_path)),
        rule_engine=RuleEngine(),
        mcp_policy=policy,
    )
    agent = Agent(
        FakeLLMClient(),
        registry,
        "anthropic",
        work_dir=str(tmp_path),
        permission_checker=checker,
    )
    conversation = ConversationManager()
    conversation.add_user_message("write")

    async for event in agent.run(conversation):
        if isinstance(event, PermissionRequest):
            assert event.allow_always is False
            agent.submit_interrupt_response(
                event.request_id, PermissionResponse.ALLOW_ALWAYS
            )

    assert not store_path.exists()
