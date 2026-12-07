from __future__ import annotations

import multiprocessing
import os
import time
from pathlib import Path

import pytest
import yaml

from birdcode.permissions.mcp_policy import (
    MCPPolicyConfig,
    MCPRuleStore,
    MCPServerIdentity,
    MCPServerTrustStore,
    MCPToolIdentity,
    MCPToolPolicy,
    MCPStateStore,
)


def _server(server: str = "github", fingerprint: str = "sha256:server") -> MCPServerIdentity:
    return MCPServerIdentity(server, fingerprint)


def _tool(
    server: str = "github",
    tool: str = "create_issue",
    server_fingerprint: str = "sha256:server",
    definition: str = "sha256:definition",
) -> MCPToolIdentity:
    return MCPToolIdentity(server, tool, server_fingerprint, definition)


def test_state_store_defaults_to_user_mcp_state_path(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr("birdcode.permissions.mcp_policy.Path.home", lambda: tmp_path)

    assert MCPStateStore().path == tmp_path / ".birdcode" / "mcp-state.yaml"


def test_state_store_merges_legacy_trust_and_rules_on_first_append(
    tmp_path: Path,
) -> None:
    state_path = tmp_path / "mcp-state.yaml"
    trust_path = tmp_path / "mcp-trust.yaml"
    rules_path = tmp_path / "mcp-rules.yaml"
    trusted = _server()
    legacy_trusted = _server("git", "sha256:git")
    allowed = _tool()
    legacy_allowed = _tool(tool="search_issues", definition="sha256:search")
    trust_path.write_text(
        yaml.safe_dump(
            {
                "version": 1,
                "servers": [
                    {
                        "server": trusted.server,
                        "server_fingerprint": trusted.server_fingerprint,
                        "decision": "trust",
                    },
                    {
                        "server": legacy_trusted.server,
                        "server_fingerprint": legacy_trusted.server_fingerprint,
                        "decision": "trust",
                    },
                    {"server": "invalid"},
                ],
            }
        ),
        encoding="utf-8",
    )
    rules_path.write_text(
        yaml.safe_dump(
            {
                "version": 2,
                "rules": [
                    {
                        "server": allowed.server,
                        "tool": allowed.tool,
                        "server_fingerprint": allowed.server_fingerprint,
                        "tool_definition_fingerprint": allowed.tool_definition_fingerprint,
                        "decision": "allow",
                    },
                    {
                        "server": legacy_allowed.server,
                        "tool": legacy_allowed.tool,
                        "server_fingerprint": legacy_allowed.server_fingerprint,
                        "tool_definition_fingerprint": legacy_allowed.tool_definition_fingerprint,
                        "decision": "allow",
                    },
                    {"server": "invalid", "decision": "allow"},
                ],
            }
        ),
        encoding="utf-8",
    )

    store = MCPStateStore(state_path, trust_path=trust_path, rules_path=rules_path)

    assert store.append_trust(trusted) is True
    assert store.is_trusted(trusted) is True
    assert store.is_trusted(legacy_trusted) is True
    assert allowed in store.load_allowed()
    assert legacy_allowed in store.load_allowed()
    assert not trust_path.read_text(encoding="utf-8") == ""
    assert not rules_path.read_text(encoding="utf-8") == ""

    raw = yaml.safe_load(state_path.read_text(encoding="utf-8"))
    assert raw["version"] == 1
    assert len(raw["trusted_servers"]) == 2
    assert len(raw["allowed_tools"]) == 2
    assert "env" not in state_path.read_text(encoding="utf-8")
    assert "headers" not in state_path.read_text(encoding="utf-8")
    assert "arguments" not in state_path.read_text(encoding="utf-8")


def test_state_store_deduplicates_and_ignores_legacy_after_state_exists(
    tmp_path: Path,
) -> None:
    state_path = tmp_path / "mcp-state.yaml"
    trust_path = tmp_path / "mcp-trust.yaml"
    rules_path = tmp_path / "mcp-rules.yaml"
    identity = _server()
    tool = _tool()
    store = MCPStateStore(state_path, trust_path=trust_path, rules_path=rules_path)

    assert store.append_trust(identity) is True
    assert store.append_trust(identity) is True
    assert store.append_allow(tool) is True
    assert store.append_allow(tool) is True

    trust_path.write_text(
        yaml.safe_dump(
            {
                "version": 1,
                "servers": [
                    {
                        "server": "legacy-only",
                        "server_fingerprint": "sha256:legacy",
                        "decision": "trust",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    rules_path.write_text(
        yaml.safe_dump(
            {
                "version": 2,
                "rules": [
                    {
                        "server": "legacy-only",
                        "tool": "legacy",
                        "server_fingerprint": "sha256:legacy",
                        "tool_definition_fingerprint": "sha256:legacy",
                        "decision": "allow",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    assert store.load_trusted() == {identity}
    assert store.load_allowed() == {tool}
    raw = yaml.safe_load(state_path.read_text(encoding="utf-8"))
    assert len(raw["trusted_servers"]) == 1
    assert len(raw["allowed_tools"]) == 1


def test_corrupt_state_fails_closed_without_falling_back_to_legacy(
    tmp_path: Path,
) -> None:
    state_path = tmp_path / "mcp-state.yaml"
    trust_path = tmp_path / "mcp-trust.yaml"
    rules_path = tmp_path / "mcp-rules.yaml"
    trusted = _server()
    allowed = _tool()
    state_path.write_text("version: [broken\n", encoding="utf-8")
    trust_path.write_text(
        yaml.safe_dump(
            {
                "version": 1,
                "servers": [
                    {
                        "server": trusted.server,
                        "server_fingerprint": trusted.server_fingerprint,
                        "decision": "trust",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    rules_path.write_text(
        yaml.safe_dump(
            {
                "version": 2,
                "rules": [
                    {
                        "server": allowed.server,
                        "tool": allowed.tool,
                        "server_fingerprint": allowed.server_fingerprint,
                        "tool_definition_fingerprint": allowed.tool_definition_fingerprint,
                        "decision": "allow",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    store = MCPStateStore(state_path, trust_path=trust_path, rules_path=rules_path)

    assert store.load_trusted() == set()
    assert store.load_allowed() == set()
    assert store.append_trust(trusted) is False
    assert store.append_allow(allowed) is False
    assert state_path.read_text(encoding="utf-8") == "version: [broken\n"


def test_state_entries_require_exact_decisions(tmp_path: Path) -> None:
    state_path = tmp_path / "mcp-state.yaml"
    state_path.write_text(
        yaml.safe_dump(
            {
                "version": 1,
                "trusted_servers": [
                    {
                        "server": "github",
                        "server_fingerprint": "sha256:server",
                    }
                ],
                "allowed_tools": [],
            }
        ),
        encoding="utf-8",
    )
    store = MCPStateStore(state_path)

    assert store.load_trusted() == set()
    assert store.append_trust(_server()) is False

    state_path.write_text(
        yaml.safe_dump(
            {
                "version": 1,
                "trusted_servers": [],
                "allowed_tools": [
                    {
                        "server": "github",
                        "tool": "create_issue",
                        "server_fingerprint": "sha256:server",
                        "tool_definition_fingerprint": "sha256:definition",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    assert store.load_allowed() == set()
    assert store.append_allow(_tool()) is False


@pytest.mark.parametrize(
    "raw",
    [
        {
            "version": True,
            "trusted_servers": [],
            "allowed_tools": [],
        },
        {
            "version": 1,
            "trusted_servers": [],
            "allowed_tools": [],
            "unexpected": True,
        },
        {
            "version": 1,
            "trusted_servers": [
                {
                    "server": "github",
                    "server_fingerprint": "sha256:server",
                    "decision": "trust",
                    "unexpected": True,
                }
            ],
            "allowed_tools": [],
        },
        {
            "version": 1,
            "trusted_servers": [],
            "allowed_tools": [
                {
                    "server": "github",
                    "tool": "create_issue",
                    "server_fingerprint": "sha256:server",
                    "tool_definition_fingerprint": "sha256:definition",
                    "decision": "allow",
                    "unexpected": True,
                }
            ],
        },
    ],
)
def test_state_store_rejects_non_schema_fields_and_boolean_version(
    tmp_path: Path, raw: dict
) -> None:
    state_path = tmp_path / "mcp-state.yaml"
    state_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    store = MCPStateStore(state_path)

    assert store.load_trusted() == set()
    assert store.load_allowed() == set()
    assert store.append_trust(_server()) is False


def _concurrent_state_append_worker(
    state_path: str,
    index: int,
    active: multiprocessing.sharedctypes.Synchronized,
    maximum: multiprocessing.sharedctypes.Synchronized,
) -> None:
    original_write = MCPStateStore._write_state

    def delayed_write(self, trusted, allowed):
        with active.get_lock():
            active.value += 1
            maximum.value = max(maximum.value, active.value)
        try:
            time.sleep(0.05)
            return original_write(self, trusted, allowed)
        finally:
            with active.get_lock():
                active.value -= 1

    # The test uses fork below, so this process-local patch deliberately
    # observes whether the store serializes its read-modify-write section.
    MCPStateStore._write_state = delayed_write
    store = MCPStateStore(state_path)
    assert store.append_trust(_server(f"server-{index}", f"sha256:{index}"))


def test_state_store_serializes_cross_process_read_modify_write(
    tmp_path: Path,
) -> None:
    if "fork" not in multiprocessing.get_all_start_methods():
        pytest.skip("cross-process lock test requires POSIX fork")

    context = multiprocessing.get_context("fork")
    active = context.Value("i", 0)
    maximum = context.Value("i", 0)
    state_path = str(tmp_path / "mcp-state.yaml")
    processes = [
        context.Process(
            target=_concurrent_state_append_worker,
            args=(state_path, index, active, maximum),
        )
        for index in range(8)
    ]
    for process in processes:
        process.start()
    for process in processes:
        process.join(10)
        assert process.exitcode == 0

    assert maximum.value == 1
    assert len(MCPStateStore(state_path).load_trusted()) == len(processes)


def test_state_store_writes_atomically_with_private_posix_mode(tmp_path: Path) -> None:
    state_path = tmp_path / "mcp-state.yaml"
    store = MCPStateStore(state_path)

    assert store.append_trust(_server()) is True

    assert state_path.exists()
    assert not list(tmp_path.glob("mcp-state-*.tmp"))
    if os.name != "nt":
        assert state_path.stat().st_mode & 0o777 == 0o600


def test_mcp_tool_policy_uses_unified_store_by_default(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr("birdcode.permissions.mcp_policy.Path.home", lambda: tmp_path)

    policy = MCPToolPolicy(MCPPolicyConfig())

    assert isinstance(policy.state_store, MCPStateStore)
    assert policy.rule_store is policy.state_store
    assert policy.server_trust_store is policy.state_store


def test_legacy_store_constructor_arguments_remain_supported(tmp_path: Path) -> None:
    trust_store = MCPServerTrustStore(tmp_path / "mcp-trust.yaml")
    rule_store = MCPRuleStore(tmp_path / "mcp-rules.yaml")

    policy = MCPToolPolicy(
        MCPPolicyConfig(),
        rule_store=rule_store,
        server_trust_store=trust_store,
    )

    assert policy.rule_store is rule_store
    assert policy.server_trust_store is trust_store
