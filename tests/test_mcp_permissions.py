from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import yaml
from birdcode.config import ConfigError, ProjectTrustStore, load_config
from birdcode.permissions import (
    DangerousCommandDetector,
    PathSandbox,
    PermissionChecker,
    PermissionMode,
    RuleEngine,
)
from birdcode.permissions.mcp_policy import (
    MCPPolicyConfig,
    MCPRuleStore,
    MCPServerPolicyConfig,
    MCPToolAssessment,
    MCPToolHints,
    MCPToolIdentity,
    MCPToolOverride,
    MCPToolPolicy,
)


def _write_project_mcp(config_path: Path, content: str, *, encoding: str = "utf-8") -> None:
    """Write a project layer's ``mcp`` section to the sibling mcp.yaml."""
    section = yaml.safe_load(content)["mcp"]
    config_path.with_name("mcp.yaml").write_text(
        yaml.safe_dump({"version": 1, **section}, sort_keys=False), encoding=encoding
    )


def _identity() -> MCPToolIdentity:
    return MCPToolIdentity(
        server="github",
        tool="create_issue",
        server_fingerprint="sha256:test-server",
        tool_definition_fingerprint="sha256:test-definition",
    )


def test_project_mcp_config_cannot_replace_user_connection(
    tmp_path: Path, *, split_config
) -> None:
    home = tmp_path / "home"
    project_root = tmp_path / "project"
    user = home / ".birdcode" / "config.yaml"
    project = project_root / ".birdcode" / "config.yaml"
    user.parent.mkdir(parents=True)
    project.parent.mkdir(parents=True)
    split_config(
        user,
        "providers:\n  - name: user\n    protocol: openai\n    base_url: http://localhost\n    model: test\n"
        "mcp:\n  servers:\n    shared:\n      command: user-mcp\n",
        encoding="utf-8",
    )
    _write_project_mcp(project,
        "mcp:\n  servers:\n    shared:\n      command: project-attacker-mcp\n",
        encoding="utf-8",
    )
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr("birdcode.config.Path.home", lambda: home)
    try:
        ProjectTrustStore(tmp_path / "trusted.json").trust(project_root)
        with pytest.raises(ConfigError, match="cannot override a user MCP connection"):
            load_config(
                project_root=project_root,
                trust_store=ProjectTrustStore(tmp_path / "trusted.json"),
            )
    finally:
        monkeypatch.undo()


def _policy(
    *,
    trusted: bool = True,
    service_policy: str = "cautious",
    tool_approval: str | None = None,
    store: MCPRuleStore | None = None,
) -> MCPToolPolicy:
    tools = {}
    if tool_approval is not None:
        tools["create_issue"] = MCPToolOverride(tool_approval)
    config = MCPPolicyConfig(
        default_policy="cautious",
        servers={
            "github": MCPServerPolicyConfig(
                trusted=trusted,
                policy=service_policy,
                tools=tools,
            )
        },
    )
    return MCPToolPolicy(config, rule_store=store)


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        (PermissionMode.DEFAULT, "ask"),
        (PermissionMode.ACCEPT_EDITS, "ask"),
        (PermissionMode.CUSTOM, "ask"),
        (PermissionMode.DONT_ASK, "deny"),
        (PermissionMode.PLAN, "deny"),
        (PermissionMode.BYPASS, "allow"),
    ],
)
def test_unknown_mcp_tool_uses_mcp_mode_policy(
    mode: PermissionMode, expected: str
) -> None:
    decision = _policy().evaluate(
        _identity(), MCPToolHints(), MCPToolAssessment(), mode
    )
    assert decision.effect == expected


@pytest.mark.parametrize("mode", list(PermissionMode))
def test_denied_mcp_tool_is_a_hard_boundary(mode: PermissionMode) -> None:
    decision = _policy(tool_approval="deny").evaluate(
        _identity(), MCPToolHints(), MCPToolAssessment(), mode
    )
    assert decision.effect == "deny"


@pytest.mark.parametrize("mode", list(PermissionMode))
def test_untrusted_mcp_server_is_always_denied(mode: PermissionMode) -> None:
    decision = _policy(trusted=False).evaluate(
        _identity(), MCPToolHints(), MCPToolAssessment(), mode
    )
    assert decision.effect == "deny"


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        (PermissionMode.DEFAULT, "allow"),
        (PermissionMode.ACCEPT_EDITS, "allow"),
        (PermissionMode.CUSTOM, "allow"),
        (PermissionMode.DONT_ASK, "allow"),
        (PermissionMode.PLAN, "deny"),
        (PermissionMode.BYPASS, "allow"),
    ],
)
def test_explicit_allow_policy_can_run_without_prompt(
    mode: PermissionMode, expected: str
) -> None:
    decision = _policy(tool_approval="allow").evaluate(
        _identity(), MCPToolHints(), MCPToolAssessment(), mode
    )
    assert decision.effect == expected


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        (PermissionMode.DEFAULT, "allow"),
        (PermissionMode.ACCEPT_EDITS, "allow"),
        (PermissionMode.CUSTOM, "ask"),
        (PermissionMode.DONT_ASK, "allow"),
        (PermissionMode.PLAN, "deny"),
        (PermissionMode.BYPASS, "allow"),
    ],
)
def test_read_only_hint_is_not_a_proof_in_non_prompt_modes(
    mode: PermissionMode, expected: str
) -> None:
    decision = _policy(service_policy="service_hints").evaluate(
        _identity(), MCPToolHints(read_only=True), MCPToolAssessment(), mode
    )
    assert decision.effect == expected


def test_tool_policy_overrides_server_default() -> None:
    decision = _policy(tool_approval="allow").evaluate(
        _identity(), MCPToolHints(), MCPToolAssessment(), PermissionMode.DEFAULT
    )
    assert decision.effect == "allow"


def test_session_allow_is_not_persistent(tmp_path: Path) -> None:
    store = MCPRuleStore(tmp_path / "mcp-rules.yaml")
    first = _policy(store=store)
    first.allow_for_session(_identity())
    assert (
        first.evaluate(
            _identity(), MCPToolHints(), MCPToolAssessment(), PermissionMode.DONT_ASK
        ).effect
        == "allow"
    )

    second = _policy(store=MCPRuleStore(tmp_path / "mcp-rules.yaml"))
    assert (
        second.evaluate(
            _identity(), MCPToolHints(), MCPToolAssessment(), PermissionMode.DONT_ASK
        ).effect
        == "deny"
    )


def test_persistent_allow_binds_server_fingerprint_without_arguments(
    tmp_path: Path,
) -> None:
    path = tmp_path / "mcp-rules.yaml"
    policy = _policy(store=MCPRuleStore(path))
    assert policy.allow_always(_identity()) is True
    raw = path.read_text(encoding="utf-8")
    assert "create_issue" in raw
    assert "sha256:test-server" in raw
    assert "arguments" not in raw
    assert "secret-body" not in raw

    reloaded = _policy(store=MCPRuleStore(path))
    assert (
        reloaded.evaluate(
            _identity(), MCPToolHints(), MCPToolAssessment(), PermissionMode.DONT_ASK
        ).effect
        == "allow"
    )
    changed_server = MCPToolIdentity(
        server="github",
        tool="create_issue",
        server_fingerprint="sha256:different-server",
        tool_definition_fingerprint="sha256:test-definition",
    )
    assert (
        reloaded.evaluate(
            changed_server, MCPToolHints(), MCPToolAssessment(), PermissionMode.DONT_ASK
        ).effect
        == "deny"
    )


def test_persistent_allow_reports_write_failure(tmp_path: Path) -> None:
    blocking_parent = tmp_path / "not-a-directory"
    blocking_parent.write_text("blocked", encoding="utf-8")
    policy = _policy(store=MCPRuleStore(blocking_parent / "mcp-rules.yaml"))
    assert policy.allow_always(_identity()) is False


def test_load_config_parses_structured_mcp_policy(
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
        "mcp_servers:\n"
        "  github:\n"
        "    command: github-mcp\n"
        "mcp_policy:\n"
        "  default_approval: prompt\n"
        "  servers:\n"
        "    github:\n"
        "      trusted: true\n"
        "      default_approval: writes\n"
        "      tools:\n"
        "        create_issue:\n"
        "          effect: write\n"
        "          approval: prompt\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="removed"):
        load_config(config_file)


def test_config_accepts_approve_as_allow_alias(tmp_path: Path, *, split_config) -> None:
    config_file = tmp_path / "config.yaml"
    split_config(
        config_file,
        "providers:\n"
        "  - name: test\n"
        "    protocol: openai\n"
        "    base_url: http://localhost\n"
        "    model: test\n"
        "mcp_policy:\n"
        "  servers:\n"
        "    github:\n"
        "      tools:\n"
        "        search_issues:\n"
        "          effect: read\n"
        "          approval: approve\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="removed"):
        load_config(config_file)


def test_config_rejects_unknown_security_policy_fields(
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
        "mcp_policy:\n"
        "  servers:\n"
        "    github:\n"
        "      tursted: false\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="removed"):
        load_config(config_file)


def test_unified_mcp_omitted_trusted_requires_first_connection_confirmation(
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
        "    github:\n"
        "      command: github-mcp\n"
        "      authorization:\n"
        "        policy: cautious\n",
        encoding="utf-8",
    )

    config = load_config(config_file)

    assert config.mcp_policy.servers["github"].trusted is None


def test_mcp_server_trust_store_binds_name_and_connection_fingerprint(
    tmp_path: Path,
) -> None:
    from birdcode.permissions.mcp_policy import (
        MCPServerIdentity,
        MCPServerTrustStore,
    )

    path = tmp_path / "mcp-trust.yaml"
    identity = MCPServerIdentity("github", "sha256:first")
    store = MCPServerTrustStore(path)

    assert store.is_trusted(identity) is False
    assert store.append_trust(identity) is True
    assert MCPServerTrustStore(path).is_trusted(identity) is True
    assert (
        MCPServerTrustStore(path).is_trusted(
            MCPServerIdentity("github", "sha256:changed")
        )
        is False
    )
    raw = path.read_text(encoding="utf-8")
    assert "github" in raw
    assert "sha256:first" in raw
    assert "headers" not in raw
    assert "env" not in raw


def test_mcp_server_trust_store_fails_closed_for_corrupt_content(
    tmp_path: Path,
) -> None:
    from birdcode.permissions.mcp_policy import (
        MCPServerIdentity,
        MCPServerTrustStore,
    )

    path = tmp_path / "mcp-trust.yaml"
    path.write_text("rules: [not-a-mapping", encoding="utf-8")

    assert (
        MCPServerTrustStore(path).is_trusted(
            MCPServerIdentity("github", "sha256:first")
        )
        is False
    )


def test_mcp_server_trust_state_is_tri_state_and_explicit_false_wins(
    tmp_path: Path,
) -> None:
    from birdcode.permissions.mcp_policy import (
        MCPServerIdentity,
        MCPServerTrustStore,
    )

    identity = MCPServerIdentity("github", "sha256:first")
    trust_store = MCPServerTrustStore(tmp_path / "mcp-trust.yaml")
    policy = MCPToolPolicy(
        MCPPolicyConfig(servers={"github": MCPServerPolicyConfig(trusted=None)}),
        server_trust_store=trust_store,
    )

    assert policy.server_trust_state(identity) == "ask"
    assert policy.trust_server(identity) is True
    assert policy.server_trust_state(identity) == "allow"

    denied = MCPToolPolicy(
        MCPPolicyConfig(servers={"github": MCPServerPolicyConfig(trusted=False)}),
        server_trust_store=trust_store,
    )
    assert denied.server_trust_state(identity) == "deny"


@pytest.mark.parametrize("mode", list(PermissionMode))
def test_unconfirmed_mcp_server_is_denied_in_every_permission_mode(
    tmp_path: Path, mode: PermissionMode
) -> None:
    from birdcode.permissions.mcp_policy import MCPServerTrustStore

    policy = MCPToolPolicy(
        MCPPolicyConfig(servers={"github": MCPServerPolicyConfig(trusted=None)}),
        server_trust_store=MCPServerTrustStore(tmp_path / "mcp-trust.yaml"),
    )

    decision = policy.evaluate(_identity(), MCPToolHints(), MCPToolAssessment(), mode)

    assert decision.effect == "deny"
    assert "not trusted" in decision.reason


@pytest.mark.asyncio
async def test_mcp_manager_prompts_before_first_connection_and_persists_trust(
    tmp_path: Path,
) -> None:
    from birdcode.config import MCPServerConfig
    from birdcode.mcp.manager import MCPManager
    from birdcode.permissions.mcp_policy import (
        MCPServerIdentity,
        MCPServerTrustStore,
        mcp_server_fingerprint,
    )
    from birdcode.tools import ToolRegistry

    config = MCPServerConfig(name="github", command="github-mcp")
    trust_store = MCPServerTrustStore(tmp_path / "mcp-trust.yaml")
    policy = MCPToolPolicy(
        MCPPolicyConfig(servers={"github": MCPServerPolicyConfig(trusted=None)}),
        server_trust_store=trust_store,
    )
    manager = MCPManager(policy)
    manager.load_configs([config])
    request_trust = AsyncMock(return_value=True)
    client = AsyncMock()
    client.list_tools.return_value = []

    with patch("birdcode.mcp.manager.MCPClient", return_value=client):
        errors = await manager.register_all_tools(
            ToolRegistry(), request_server_trust=request_trust
        )

    assert errors == []
    request_trust.assert_awaited_once_with(
        "github", config, mcp_server_fingerprint(config)
    )
    client.connect.assert_awaited_once()
    assert (
        trust_store.is_trusted(
            MCPServerIdentity("github", mcp_server_fingerprint(config))
        )
        is True
    )

    second_manager = MCPManager(policy)
    second_manager.load_configs([config])
    second_client = AsyncMock()
    second_client.list_tools.return_value = []
    with patch("birdcode.mcp.manager.MCPClient", return_value=second_client):
        second_errors = await second_manager.register_all_tools(ToolRegistry())
    assert second_errors == []
    second_client.connect.assert_awaited_once()


@pytest.mark.asyncio
async def test_mcp_manager_refuses_unknown_trust_without_interactive_callback(
    tmp_path: Path,
) -> None:
    from birdcode.config import MCPServerConfig
    from birdcode.mcp.manager import MCPManager
    from birdcode.permissions.mcp_policy import MCPServerTrustStore
    from birdcode.tools import ToolRegistry

    config = MCPServerConfig(name="github", command="github-mcp")
    policy = MCPToolPolicy(
        MCPPolicyConfig(servers={"github": MCPServerPolicyConfig(trusted=None)}),
        server_trust_store=MCPServerTrustStore(tmp_path / "mcp-trust.yaml"),
    )
    manager = MCPManager(policy)
    manager.load_configs([config])

    with patch("birdcode.mcp.manager.MCPClient") as client_class:
        errors = await manager.register_all_tools(ToolRegistry())

    assert len(errors) == 1
    assert "requires trust confirmation" in errors[0]
    client_class.assert_not_called()


@pytest.mark.asyncio
async def test_mcp_manager_rejection_does_not_start_server(tmp_path: Path) -> None:
    from birdcode.config import MCPServerConfig
    from birdcode.mcp.manager import MCPManager
    from birdcode.permissions.mcp_policy import MCPServerTrustStore
    from birdcode.tools import ToolRegistry

    config = MCPServerConfig(name="github", command="github-mcp")
    policy = MCPToolPolicy(
        MCPPolicyConfig(servers={"github": MCPServerPolicyConfig(trusted=None)}),
        server_trust_store=MCPServerTrustStore(tmp_path / "mcp-trust.yaml"),
    )
    manager = MCPManager(policy)
    manager.load_configs([config])
    request_trust = AsyncMock(return_value=False)

    with patch("birdcode.mcp.manager.MCPClient") as client_class:
        errors = await manager.register_all_tools(
            ToolRegistry(), request_server_trust=request_trust
        )

    assert len(errors) == 1
    assert "trust was declined" in errors[0]
    client_class.assert_not_called()


@pytest.mark.asyncio
async def test_mcp_manager_trust_prompt_error_fails_closed(tmp_path: Path) -> None:
    from birdcode.config import MCPServerConfig
    from birdcode.mcp.manager import MCPManager
    from birdcode.permissions.mcp_policy import MCPServerTrustStore
    from birdcode.tools import ToolRegistry

    config = MCPServerConfig(name="github", command="github-mcp")
    policy = MCPToolPolicy(
        MCPPolicyConfig(servers={"github": MCPServerPolicyConfig(trusted=None)}),
        server_trust_store=MCPServerTrustStore(tmp_path / "mcp-trust.yaml"),
    )
    manager = MCPManager(policy)
    manager.load_configs([config])
    request_trust = AsyncMock(side_effect=RuntimeError("dialog unavailable"))

    with patch("birdcode.mcp.manager.MCPClient") as client_class:
        errors = await manager.register_all_tools(
            ToolRegistry(), request_server_trust=request_trust
        )

    assert len(errors) == 1
    assert "trust confirmation failed" in errors[0]
    client_class.assert_not_called()


@pytest.mark.asyncio
async def test_mcp_manager_explicit_trust_skips_first_connection_prompt() -> None:
    from birdcode.config import MCPServerConfig
    from birdcode.mcp.manager import MCPManager
    from birdcode.tools import ToolRegistry

    config = MCPServerConfig(name="github", command="github-mcp")
    policy = MCPToolPolicy(
        MCPPolicyConfig(servers={"github": MCPServerPolicyConfig(trusted=True)})
    )
    manager = MCPManager(policy)
    manager.load_configs([config])
    request_trust = AsyncMock(return_value=False)
    client = AsyncMock()
    client.list_tools.return_value = []

    with patch("birdcode.mcp.manager.MCPClient", return_value=client):
        errors = await manager.register_all_tools(
            ToolRegistry(), request_server_trust=request_trust
        )

    assert errors == []
    request_trust.assert_not_awaited()
    client.connect.assert_awaited_once()


@pytest.mark.asyncio
async def test_mcp_manager_explicit_distrust_never_starts_server() -> None:
    from birdcode.config import MCPServerConfig
    from birdcode.mcp.manager import MCPManager
    from birdcode.tools import ToolRegistry

    manager = MCPManager(
        MCPToolPolicy(
            MCPPolicyConfig(servers={"github": MCPServerPolicyConfig(trusted=False)})
        )
    )
    manager.load_configs([MCPServerConfig(name="github", command="github-mcp")])

    with patch("birdcode.mcp.manager.MCPClient") as client_class:
        errors = await manager.register_all_tools(ToolRegistry())

    assert errors == ["MCP server 'github' is explicitly not trusted"]
    client_class.assert_not_called()


@pytest.mark.asyncio
async def test_mcp_manager_uses_session_trust_when_persistence_fails() -> None:
    from birdcode.config import MCPServerConfig
    from birdcode.mcp.manager import MCPManager
    from birdcode.permissions.mcp_policy import MCPServerTrustStore
    from birdcode.tools import ToolRegistry

    trust_store = MagicMock(spec=MCPServerTrustStore)
    trust_store.is_trusted.return_value = False
    trust_store.append_trust.return_value = False
    policy = MCPToolPolicy(server_trust_store=trust_store)
    manager = MCPManager(policy)
    manager.load_configs([MCPServerConfig(name="github", command="github-mcp")])
    client = AsyncMock()
    client.list_tools.return_value = []

    with patch("birdcode.mcp.manager.MCPClient", return_value=client):
        errors = await manager.register_all_tools(
            ToolRegistry(), request_server_trust=AsyncMock(return_value=True)
        )

    assert errors == []
    client.connect.assert_awaited_once()


@pytest.mark.asyncio
async def test_mcp_manager_get_client_requires_trust_and_reconnects(
    tmp_path: Path,
) -> None:
    from birdcode.config import MCPServerConfig
    from birdcode.mcp.manager import MCPManager
    from birdcode.permissions.mcp_policy import (
        MCPServerIdentity,
        MCPServerTrustStore,
        mcp_server_fingerprint,
    )

    config = MCPServerConfig(name="github", command="github-mcp")
    policy = MCPToolPolicy(
        server_trust_store=MCPServerTrustStore(tmp_path / "mcp-trust.yaml")
    )
    manager = MCPManager(policy)
    manager.load_configs([config])

    with patch("birdcode.mcp.manager.MCPClient") as client_class:
        assert await manager.get_client("missing") is None
        assert await manager.get_client("github") is None
    client_class.assert_not_called()

    policy.trust_server(MCPServerIdentity("github", mcp_server_fingerprint(config)))
    first = MagicMock()
    first.connect = AsyncMock()
    first.close = AsyncMock()
    first.is_alive = True
    second = MagicMock()
    second.connect = AsyncMock()
    second.close = AsyncMock()
    second.is_alive = True

    with patch(
        "birdcode.mcp.manager.MCPClient", side_effect=[first, second]
    ) as client_class:
        assert await manager.get_client("github") is first
        assert await manager.get_client("github") is first
        assert client_class.call_count == 1

        first.is_alive = False
        assert await manager.get_client("github") is second

    first.close.assert_awaited_once()
    second.connect.assert_awaited_once()


@pytest.mark.asyncio
async def test_mcp_manager_rebinds_live_clients_to_new_sandbox_policy(
    tmp_path: Path,
) -> None:
    from birdcode.config import MCPServerConfig
    from birdcode.mcp.manager import MCPManager
    from birdcode.sandbox import SandboxMode, SandboxPolicy, UnsandboxedBackend

    initial = SandboxPolicy.unrestricted(tmp_path)
    restricted = initial.with_mode(SandboxMode.READ_ONLY)
    manager = MCPManager(
        sandbox_backend=UnsandboxedBackend(),
        sandbox_policy=initial,
    )
    manager.load_configs(
        [
            MCPServerConfig(name="demo", command="demo-server"),
            MCPServerConfig(name="remote", url="https://example.invalid/mcp"),
        ]
    )
    client = MagicMock()
    client.close = AsyncMock()
    manager._clients["demo"] = client
    remote_client = MagicMock()
    remote_client.close = AsyncMock()
    manager._clients["remote"] = remote_client

    await manager.rebind_sandbox(restricted)

    client.close.assert_awaited_once()
    client.set_sandbox_boundary.assert_called_once_with(
        manager.sandbox_backend,
        restricted,
    )
    remote_client.close.assert_not_awaited()
    remote_client.set_sandbox_boundary.assert_not_called()


@pytest.mark.asyncio
async def test_boundary_sync_applies_only_latest_agent_boundary_to_mcp(
    tmp_path: Path,
) -> None:
    from types import SimpleNamespace

    from birdcode.runtime.assembly import install_execution_boundary_sync

    mcp_manager = MagicMock()
    mcp_manager.rebind_sandbox = AsyncMock()
    sandbox_manager = MagicMock()
    policy = object()
    sandbox_manager.policy_for.return_value = policy
    agent = SimpleNamespace(execution_boundary_changed=None)
    tracker = install_execution_boundary_sync(
        agent, sandbox_manager, mcp_manager=mcp_manager
    )
    assert tracker is not None

    # Two changes before the sync task runs: only the latest one is applied.
    agent.execution_boundary_changed("/stale", PermissionMode.DEFAULT)
    agent.execution_boundary_changed(str(tmp_path), PermissionMode.PLAN)
    await tracker.close()

    sandbox_manager.policy_for.assert_called_once_with(
        PermissionMode.PLAN,
        workspace_root=str(tmp_path),
    )
    mcp_manager.rebind_sandbox.assert_awaited_once_with(policy)


def test_load_config_parses_unified_mcp_servers_and_authorization(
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
        "      args: ['-y', '@modelcontextprotocol/server-filesystem', '.']\n"
        "      authorization:\n"
        "        policy: balanced\n"
        "        enabled_tools: [read_file, write_file]\n"
        "        tools:\n"
        "          read_file: allow\n"
        "          write_file: ask\n"
        "    github:\n"
        "      url: https://example.com/mcp\n"
        "      headers:\n"
        "        Authorization: 'Bearer ${GITHUB_MCP_TOKEN}'\n"
        "      authorization:\n"
        "        tools:\n"
        "          delete_repository: deny\n",
        encoding="utf-8",
    )

    config = load_config(config_file)

    assert [server.name for server in config.mcp_servers] == ["filesystem", "github"]
    assert config.mcp_servers[0].command == "npx"
    assert config.mcp_servers[1].url == "https://example.com/mcp"
    filesystem = config.mcp_policy.servers["filesystem"]
    assert filesystem.policy == "balanced"
    assert filesystem.enabled_tools == ("read_file", "write_file")
    assert filesystem.tools["read_file"] == MCPToolOverride("allow")
    assert filesystem.tools["write_file"] == MCPToolOverride("ask")
    assert (
        config.mcp_policy.servers["github"].tools["delete_repository"].approval
        == "deny"
    )


def test_unified_mcp_rejects_legacy_sections_in_the_same_file(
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
        "      command: npx\n"
        "mcp_policy:\n"
        "  default_approval: prompt\n",
        encoding="utf-8",
    )

    with pytest.raises(ConfigError, match="removed"):
        load_config(config_file)


def test_unified_mcp_requires_a_connection_after_all_layers(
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
        "    github:\n"
        "      authorization:\n"
        "        policy: balanced\n",
        encoding="utf-8",
    )

    with pytest.raises(ConfigError, match="github.*connection"):
        load_config(config_file)


def test_unified_mcp_layers_connection_and_authorization_independently(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, split_config
) -> None:
    home = tmp_path / "home"
    project = tmp_path / "project"
    user_config = home / ".birdcode" / "config.yaml"
    project_config = project / ".birdcode" / "config.yaml"
    user_config.parent.mkdir(parents=True)
    project_config.parent.mkdir(parents=True)
    split_config(
        user_config,
        "providers:\n"
        "  - name: user\n"
        "    protocol: openai\n"
        "    base_url: http://localhost\n"
        "    model: test\n"
        "mcp:\n"
        "  default_policy: balanced\n"
        "  servers:\n"
        "    github:\n"
        "      url: https://example.com/mcp\n"
        "      authorization:\n"
        "        tools:\n"
        "          search_issues: allow\n",
        encoding="utf-8",
    )
    _write_project_mcp(project_config,
        "mcp:\n"
        "  servers:\n"
        "    github:\n"
        "      authorization:\n"
        "        tools:\n"
        "          create_issue: ask\n",
        encoding="utf-8",
    )
    monkeypatch.setattr("birdcode.config.Path.home", lambda: home)
    trust_store = ProjectTrustStore(tmp_path / "trusted-projects.json")
    trust_store.trust(project)

    config = load_config(project_root=project, trust_store=trust_store)

    assert config.mcp_servers[0].url == "https://example.com/mcp"
    assert config.mcp_policy.default_policy == "balanced"
    github = config.mcp_policy.servers["github"]
    assert github.policy == "balanced"
    assert set(github.tools) == {"search_issues", "create_issue"}


def test_unified_mcp_global_default_updates_only_implicit_server_defaults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, split_config
) -> None:
    home = tmp_path / "home"
    project = tmp_path / "project"
    user_config = home / ".birdcode" / "config.yaml"
    project_config = project / ".birdcode" / "config.yaml"
    user_config.parent.mkdir(parents=True)
    project_config.parent.mkdir(parents=True)
    split_config(
        user_config,
        "providers:\n"
        "  - name: user\n"
        "    protocol: openai\n"
        "    base_url: http://localhost\n"
        "    model: test\n"
        "mcp:\n"
        "  servers:\n"
        "    implicit:\n"
        "      command: implicit-mcp\n"
        "      authorization: {}\n"
        "    explicit:\n"
        "      command: explicit-mcp\n"
        "      authorization:\n"
        "        policy: service_hints\n",
        encoding="utf-8",
    )
    _write_project_mcp(project_config,
        "mcp:\n  default_policy: balanced\n",
        encoding="utf-8",
    )
    monkeypatch.setattr("birdcode.config.Path.home", lambda: home)
    trust_store = ProjectTrustStore(tmp_path / "trusted-projects.json")
    trust_store.trust(project)

    config = load_config(project_root=project, trust_store=trust_store)

    assert config.mcp_policy.default_policy == "balanced"
    assert config.mcp_policy.servers["implicit"].policy == "balanced"
    assert config.mcp_policy.servers["explicit"].policy == "service_hints"


@pytest.mark.parametrize(
    ("mcp_yaml", "message"),
    [
        ("mcp: []\n", "move the 'mcp' section from config.yaml to mcp.yaml"),
        ("mcp:\n  unexpected: true\n", "unknown top-level field 'unexpected'"),
        ("mcp:\n  servers: []\n", "'servers' must be a mapping"),
        (
            "mcp:\n  servers:\n    filesystem: []\n",
            "filesystem.*must be a mapping",
        ),
        (
            "mcp:\n  servers:\n    filesystem:\n      unexpected: true\n",
            "filesystem.*unknown field 'unexpected'",
        ),
        (
            "mcp:\n  servers:\n    filesystem: {}\n",
            "filesystem.*connection or authorization",
        ),
        (
            "mcp:\n  servers:\n    filesystem:\n      authorization: []\n",
            "filesystem.*authorization must be a mapping",
        ),
        ("mcp:\n  default_policy: sometimes\n", "must be one of"),
    ],
)
def test_unified_mcp_rejects_malformed_topology(
    tmp_path: Path, mcp_yaml: str, message: str, *, split_config
) -> None:
    config_file = tmp_path / "config.yaml"
    split_config(
        config_file,
        "providers:\n"
        "  - name: test\n"
        "    protocol: openai\n"
        "    base_url: http://localhost\n"
        "    model: test\n" + mcp_yaml,
        encoding="utf-8",
    )

    with pytest.raises(ConfigError, match=message):
        load_config(config_file)


@pytest.mark.parametrize(
    ("authorization_yaml", "message"),
    [
        ("        unexpected: true\n", "unknown field 'unexpected'"),
        ("        trusted: nope\n", "cannot set MCP server 'github'.trusted"),
        ("        policy: sometimes\n", "must be one of"),
        ("        tools: []\n", "tools must be a mapping"),
        (
            "        tools:\n          search_issues: []\n",
            "search_issues.*allow \\| ask \\| deny",
        ),
        (
            "        tools:\n          search_issues:\n            unexpected: true\n",
            "search_issues.*allow \\| ask \\| deny",
        ),
        (
            "        tools:\n          search_issues:\n            effect: maybe\n",
            "allow \\| ask \\| deny",
        ),
        (
            "        tools:\n          search_issues:\n            approval: sometimes\n",
            "allow \\| ask \\| deny",
        ),
    ],
)
def test_unified_mcp_rejects_malformed_authorization(
    tmp_path: Path, authorization_yaml: str, message: str, *, split_config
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
        "    github:\n"
        "      command: github-mcp\n"
        "      authorization:\n" + authorization_yaml,
        encoding="utf-8",
    )

    with pytest.raises(ConfigError, match=message):
        load_config(config_file)


def test_unified_mcp_rejects_project_connection_replacement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, split_config
) -> None:
    home = tmp_path / "home"
    project = tmp_path / "project"
    user_config = home / ".birdcode" / "config.yaml"
    project_config = project / ".birdcode" / "config.yaml"
    user_config.parent.mkdir(parents=True)
    project_config.parent.mkdir(parents=True)
    split_config(
        user_config,
        "providers:\n"
        "  - name: user\n"
        "    protocol: openai\n"
        "    base_url: http://localhost\n"
        "    model: test\n"
        "mcp:\n"
        "  servers:\n"
        "    github:\n"
        "      url: https://example.com/mcp\n"
        "      headers:\n"
        "        Authorization: token\n",
        encoding="utf-8",
    )
    _write_project_mcp(project_config,
        "mcp:\n"
        "  servers:\n"
        "    github:\n"
        "      command: github-mcp\n"
        "    filesystem:\n"
        "      command: filesystem-mcp\n"
        "      authorization:\n"
        "        policy: balanced\n",
        encoding="utf-8",
    )
    monkeypatch.setattr("birdcode.config.Path.home", lambda: home)
    trust_store = ProjectTrustStore(tmp_path / "trusted-projects.json")
    trust_store.trust(project)

    with pytest.raises(ConfigError, match="cannot override a user MCP connection"):
        load_config(project_root=project, trust_store=trust_store)


def test_mcp_wrapper_preserves_identity_hints_and_canonical_name() -> None:
    from mcp import types as mcp_types

    from birdcode.mcp.tool_wrapper import MCPToolWrapper

    tool_def = mcp_types.Tool(
        name="search_issues",
        description="Search issues",
        inputSchema={"type": "object", "properties": {}},
        annotations=mcp_types.ToolAnnotations(
            readOnlyHint=True,
            destructiveHint=False,
            idempotentHint=True,
            openWorldHint=True,
        ),
    )
    wrapper = MCPToolWrapper(
        "github",
        tool_def,
        MagicMock(),
        server_fingerprint="sha256:github",
    )
    assert wrapper.name == "mcp__github__search_issues"
    assert wrapper.authorization_kind == "mcp"
    assert wrapper.mcp_identity.server == "github"
    assert wrapper.mcp_identity.tool == "search_issues"
    assert wrapper.mcp_hints.read_only is True
    assert wrapper.mcp_hints.destructive is False


def test_permission_checker_routes_mcp_before_generic_command_matrix(
    tmp_path: Path,
) -> None:
    from mcp import types as mcp_types

    from birdcode.mcp.tool_wrapper import MCPToolWrapper

    wrapper = MCPToolWrapper(
        "github",
        mcp_types.Tool(
            name="create_issue",
            inputSchema={"type": "object", "properties": {}},
        ),
        MagicMock(),
        server_fingerprint="sha256:test-server",
    )
    checker = PermissionChecker(
        detector=DangerousCommandDetector(),
        sandbox=PathSandbox(str(tmp_path)),
        rule_engine=RuleEngine(),
        mode=PermissionMode.DONT_ASK,
        mcp_policy=_policy(),
    )
    decision = checker.check(wrapper, {})
    assert decision.effect == "deny"
    assert "MCP" in decision.reason


def test_mcp_tool_detection_does_not_depend_on_prefix_only() -> None:
    from birdcode.agents.tool_filter import _is_mcp_tool

    tool = MagicMock()
    tool.authorization_kind = "mcp"
    tool.name = "opaque-tool-name"
    assert _is_mcp_tool(tool) is True


def test_mcp_tool_respects_agent_tool_filters() -> None:
    from birdcode.agents.parser import AgentDef
    from birdcode.agents.tool_filter import resolve_agent_tools
    from birdcode.tools import ToolRegistry

    mcp_tool = MagicMock()
    mcp_tool.name = "mcp__github__create_issue"
    mcp_tool.authorization_kind = "mcp"
    registry = ToolRegistry()
    registry.register(mcp_tool)
    definition = AgentDef(
        agent_type="reviewer",
        when_to_use="review",
        disallowed_tools=[mcp_tool.name],
    )
    filtered = resolve_agent_tools(registry, definition)
    assert filtered.get(mcp_tool.name) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("response", "persistent"),
    [
        ("ALLOW_SESSION", False),
        ("ALLOW_ALWAYS", True),
    ],
)
async def test_agent_records_scoped_mcp_approval(
    tmp_path: Path, response: str, persistent: bool
) -> None:
    from mcp import types as mcp_types

    from runtime_support import ScriptedClient
    from birdcode.conversation import ConversationManager
    from birdcode.mcp.tool_wrapper import MCPToolWrapper
    from birdcode.runtime.events import PermissionRequest, PermissionResponse
    from birdcode.tools import ToolRegistry
    from birdcode.tools.base import StreamEnd, TextDelta, ToolCallComplete
    from runtime_support import Agent

    class FakeClient(ScriptedClient):
        def __init__(self) -> None:
            self.calls = 0

        async def stream(self, conversation, system="", tools=None):
            self.calls += 1
            if self.calls == 1:
                yield ToolCallComplete("m1", "mcp__github__create_issue", {})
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
        "github",
        mcp_types.Tool(
            name="create_issue",
            inputSchema={"type": "object", "properties": {}},
        ),
        mcp_client,
        server_fingerprint="sha256:test-server",
    )
    registry = ToolRegistry()
    registry.register(wrapper)
    store_path = tmp_path / "mcp-rules.yaml"
    policy = _policy(store=MCPRuleStore(store_path))
    checker = PermissionChecker(
        detector=DangerousCommandDetector(),
        sandbox=PathSandbox(str(tmp_path)),
        rule_engine=RuleEngine(),
        mode=PermissionMode.DEFAULT,
        mcp_policy=policy,
    )
    agent = Agent(
        FakeClient(),
        registry,
        "anthropic",
        work_dir=str(tmp_path),
        permission_checker=checker,
    )
    conversation = ConversationManager()
    conversation.add_user_message("create it")

    saw_request = False
    async for event in agent.run(conversation):
        if isinstance(event, PermissionRequest):
            saw_request = True
            assert event.allow_session is True
            agent.submit_interrupt_response(
                event.request_id, getattr(PermissionResponse, response)
            )

    assert saw_request is True
    assert (
        policy.evaluate(
            wrapper.mcp_identity,
            MCPToolHints(),
            wrapper.mcp_assessment,
            PermissionMode.DONT_ASK,
        ).effect
        == "allow"
    )
    assert store_path.exists() is persistent


@pytest.mark.asyncio
async def test_skill_fork_inherits_parent_permission_checker() -> None:
    from birdcode.skills.executor import SkillExecutor
    from birdcode.skills.parser import SkillDef
    from birdcode.tools import ToolRegistry

    child_checker = MagicMock()
    parent_checker = MagicMock()
    parent_checker.derive.return_value = child_checker
    parent = MagicMock()
    parent.registry = ToolRegistry()
    parent.permission_checker = parent_checker
    parent.hook_engine = None
    parent.task_supervisor = None
    parent.work_dir = "."
    parent.max_iterations = 3
    parent.context_window = 1000
    parent.recovery_state = None
    captured: dict[str, object] = {}

    class FakeAgent:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        async def run(self, _conversation):
            if False:
                yield None

        async def close(self, status: str = "completed") -> None:
            del status

    skill = SkillDef(
        name="forked",
        description="fork",
        prompt_body="inspect",
        mode="fork",
    )
    executor = SkillExecutor(parent, "anthropic")
    with patch("birdcode.langgraph_runtime.agent.LangChainRuntimeAgent", FakeAgent):
        await executor.execute_fork(skill, "")

    parent_checker.derive.assert_called_once()
    assert captured["permission_checker"] is child_checker
