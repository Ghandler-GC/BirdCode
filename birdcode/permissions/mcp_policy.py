"""Independent authorization policy for external MCP tool calls."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, TypeGuard

import yaml

from birdcode.locking import SidecarLock
from birdcode.path_security import (
    absolute_path,
    secure_atomic_write_text,
    secure_read_text,
)
from birdcode.permissions.modes import DecisionEffect, PermissionMode


def _valid_text(value: Any) -> TypeGuard[str]:
    return isinstance(value, str) and bool(value)

# MCP approval values use the same public vocabulary as ordinary tools.
# ``auto`` and ``prompt`` remain accepted as legacy aliases at the model
# boundary so existing in-memory callers and older config files continue to
# work while all new configuration is canonicalized to allow/ask/deny.
MCPApproval = Literal["allow", "ask", "deny"]
_MCP_APPROVAL_ALIASES = {"auto": "allow", "prompt": "ask"}
MCPServicePolicy = Literal["cautious", "balanced", "service_hints"]
MCPEffect = Literal["read", "write", "destructive", "unknown"]
MCPAssessmentSource = Literal["local_profile", "service_hint", "unknown"]
MCPServerTrustState = Literal["allow", "deny", "ask"]

@dataclass(frozen=True)
class MCPServerIdentity:
    server: str
    server_fingerprint: str


@dataclass(frozen=True)
class MCPToolIdentity:
    server: str
    tool: str
    server_fingerprint: str
    tool_definition_fingerprint: str


@dataclass(frozen=True)
class MCPToolHints:
    read_only: bool | None = None
    destructive: bool | None = None
    idempotent: bool | None = None
    open_world: bool | None = None


@dataclass(frozen=True)
class MCPToolOverride:
    approval: MCPApproval

    def __post_init__(self) -> None:
        canonical = _MCP_APPROVAL_ALIASES.get(self.approval, self.approval)
        if canonical not in {"allow", "ask", "deny"}:
            raise ValueError("MCP tool approval must be allow, ask, or deny")
        object.__setattr__(self, "approval", canonical)


@dataclass(frozen=True)
class MCPToolAssessment:
    effect: MCPEffect = "unknown"
    source: MCPAssessmentSource = "unknown"
    matched: bool = False


@dataclass(frozen=True)
class MCPAuditedTool:
    effect: MCPEffect
    definition_fingerprint: str


@dataclass(frozen=True)
class MCPAuditedServerProfile:
    name: str
    command: str
    package: str
    tools: dict[str, MCPAuditedTool] = field(default_factory=dict)


@dataclass(frozen=True)
class MCPServerPolicyConfig:
    # None means no explicit config decision: require first-connection confirmation.
    trusted: bool | None = None
    policy: MCPServicePolicy = "cautious"
    enabled_tools: tuple[str, ...] | None = None
    disabled_tools: tuple[str, ...] = ()
    tools: dict[str, MCPToolOverride] = field(default_factory=dict)


@dataclass(frozen=True)
class MCPPolicyConfig:
    default_policy: MCPServicePolicy = "cautious"
    servers: dict[str, MCPServerPolicyConfig] = field(default_factory=dict)


@dataclass(frozen=True)
class MCPPolicyDecision:
    effect: DecisionEffect
    reason: str
    persistence_allowed: bool = False
    assessment_source: MCPAssessmentSource = "unknown"


def canonical_mcp_tool_name(server: str, tool: str) -> str:
    """UI/registry name only; authorization always uses MCPToolIdentity."""
    return f"mcp__{server}__{tool}"


def mcp_server_fingerprint(config: Any) -> str:
    """Bind persisted approval to a connection target without storing secrets."""
    if getattr(config, "command", None):
        command = str(config.command)
        resolved = shutil.which(command) or command
        identity = {
            "transport": "stdio",
            "command": os.path.normcase(str(Path(resolved).expanduser().resolve(strict=False))),
            "args": list(getattr(config, "args", ()) or ()),
            "env": dict(getattr(config, "env", {}) or {}),
        }
    else:
        identity = {
            "transport": "http",
            "url": str(getattr(config, "url", "") or ""),
            "headers": dict(getattr(config, "headers", {}) or {}),
        }
    encoded = json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return "sha256:" + hashlib.sha256(encoded).hexdigest()


def _compat_field(value: Any, snake_name: str, camel_name: str, default: Any = None) -> Any:
    return getattr(value, snake_name, getattr(value, camel_name, default))


def _canonical_value(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(key): _canonical_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_canonical_value(item) for item in value]
    if hasattr(value, "model_dump"):
        return _canonical_value(value.model_dump(mode="json", by_alias=True, exclude_none=False))
    return str(value)


def mcp_tool_definition_fingerprint(tool_def: Any) -> str:
    """Hash the full MCP contract so approvals expire when a tool drifts."""
    identity = {
        "name": str(getattr(tool_def, "name", "")),
        "description": str(getattr(tool_def, "description", "") or ""),
        "input_schema": _canonical_value(
            _compat_field(tool_def, "input_schema", "inputSchema", {})
        ),
        "output_schema": _canonical_value(
            _compat_field(tool_def, "output_schema", "outputSchema")
        ),
        "annotations": _canonical_value(getattr(tool_def, "annotations", None)),
    }
    encoded = json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return "sha256:" + hashlib.sha256(encoded).hexdigest()


_SENSITIVE_ARGUMENT_KEY = re.compile(
    r"(?:authorization|api[_-]?key|token|password|passwd|secret|cookie|credential)",
    re.IGNORECASE,
)


def redact_mcp_arguments(value: Any, *, _depth: int = 0) -> Any:
    """Return a bounded, display-safe copy of MCP arguments."""
    if _depth >= 6:
        return "[TRUNCATED]"
    if isinstance(value, dict):
        redacted: dict[str, Any] = {}
        for key, item in list(value.items())[:50]:
            name = str(key)
            redacted[name] = (
                "[REDACTED]"
                if _SENSITIVE_ARGUMENT_KEY.search(name)
                else redact_mcp_arguments(item, _depth=_depth + 1)
            )
        return redacted
    if isinstance(value, (list, tuple)):
        return [redact_mcp_arguments(item, _depth=_depth + 1) for item in value[:50]]
    if isinstance(value, str):
        return value if len(value) <= 240 else value[:237] + "..."
    if value is None or isinstance(value, (int, float, bool)):
        return value
    return str(value)[:240]


def describe_mcp_permission(
    identity: MCPToolIdentity,
    policy: MCPServicePolicy,
    assessment: MCPToolAssessment,
    hints: MCPToolHints,
    arguments: dict[str, Any],
) -> str:
    match_state = "matched" if assessment.matched else "not matched"
    annotations = (
        f"readOnly={hints.read_only}, destructive={hints.destructive}, "
        f"idempotent={hints.idempotent}, openWorld={hints.open_world}"
    )
    safe_arguments = json.dumps(
        redact_mcp_arguments(arguments),
        ensure_ascii=False,
        sort_keys=True,
    )
    return "\n".join(
        (
            f"Server: {identity.server}",
            f"Tool: {identity.tool}",
            f"Policy: {policy}",
            f"Local assessment: {assessment.effect} ({assessment.source}, {match_state})",
            f"Service annotations: {annotations}",
            f"Definition: {identity.tool_definition_fingerprint[:19]}",
            f"Arguments: {safe_arguments}",
        )
    )


BUILTIN_MCP_PROFILES = (
    MCPAuditedServerProfile(
        name="filesystem-2026.7.10",
        command="npx",
        package="@modelcontextprotocol/server-filesystem@2026.7.10",
        tools={
            "read_file": MCPAuditedTool(
                "read", "sha256:2837701b6da8a6366f51c59d685f8e03f4e84e9462fbe19db1d41ae7065df51f"
            ),
            "read_text_file": MCPAuditedTool(
                "read", "sha256:561a090534e935660e1ed6f8aff423e44edb7945960839106c38a6974ea28885"
            ),
            "read_media_file": MCPAuditedTool(
                "read", "sha256:8255f7b691703e3cc74e4bfe5ef88536d258a2fd41ca66000da4623c9e9428e9"
            ),
            "read_multiple_files": MCPAuditedTool(
                "read", "sha256:a9288655465f9cade39d118be8077a24fa748e52f3c7c5ad1630e74844183c96"
            ),
            "list_directory": MCPAuditedTool(
                "read", "sha256:1682112ad81153f554e904f01fa0aa9e0c0306db82475d94e2ff4fdec10ebdf4"
            ),
            "list_directory_with_sizes": MCPAuditedTool(
                "read", "sha256:f3e1a9d4e54da31a9f9eee42b724b4afbae50034868864e2da42baa74e7f84f9"
            ),
            "directory_tree": MCPAuditedTool(
                "read", "sha256:c9208f38ce5ece12db2b212f70237f2456825bb86cc667f320eba9db9af02a95"
            ),
            "search_files": MCPAuditedTool(
                "read", "sha256:ae6fe5ffea9ed33299909b57f239c639f0f3569c66cca558ae5ea473124882fd"
            ),
            "get_file_info": MCPAuditedTool(
                "read", "sha256:84d74d76d6fa4bf15e77f1154eb2cd79e2c42c13e769d00c2a5b2aceef693133"
            ),
            "list_allowed_directories": MCPAuditedTool(
                "read", "sha256:417ecf62f26161e50b7c27690e1c90d56cd1d12340813a96005439a1d7616fc8"
            ),
        },
    ),
)


class MCPToolProfileRegistry:
    """Locally audited, version-pinned MCP tool classifications."""

    def __init__(
        self, profiles: tuple[MCPAuditedServerProfile, ...] | None = None
    ) -> None:
        self.profiles = BUILTIN_MCP_PROFILES if profiles is None else profiles

    @staticmethod
    def _command_name(command: str | None) -> str:
        name = Path(command or "").name.lower()
        for suffix in (".exe", ".cmd", ".bat"):
            if name.endswith(suffix):
                name = name[: -len(suffix)]
        return name

    def assess(self, config: Any, identity: MCPToolIdentity) -> MCPToolAssessment:
        command = self._command_name(getattr(config, "command", None))
        args = tuple(str(arg) for arg in (getattr(config, "args", ()) or ()))
        for profile in self.profiles:
            if command != self._command_name(profile.command) or profile.package not in args:
                continue
            tool = profile.tools.get(identity.tool)
            if tool is None:
                return MCPToolAssessment(source="local_profile", matched=False)
            if tool.definition_fingerprint != identity.tool_definition_fingerprint:
                return MCPToolAssessment(source="local_profile", matched=False)
            return MCPToolAssessment(
                effect=tool.effect,
                source="local_profile",
                matched=True,
            )
        return MCPToolAssessment()


class MCPServerTrustStore:
    """User-owned first-connection trust bound to the MCP connection target."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = absolute_path(path or (Path.home() / ".birdcode" / "mcp-trust.yaml"))
        self._root = absolute_path(Path.home() if path is None else self.path.parent)

    def load_trusted(self) -> set[MCPServerIdentity]:
        try:
            raw = yaml.safe_load(secure_read_text(self.path, root=self._root))
        except (OSError, UnicodeError, yaml.YAMLError):
            return set()
        entries = raw.get("servers", []) if isinstance(raw, dict) else []
        trusted: set[MCPServerIdentity] = set()
        if not isinstance(entries, list):
            return trusted
        for entry in entries:
            if not isinstance(entry, dict) or entry.get("decision") != "trust":
                continue
            server = entry.get("server")
            fingerprint = entry.get("server_fingerprint")
            if _valid_text(server) and _valid_text(fingerprint):
                trusted.add(MCPServerIdentity(server, fingerprint))
        return trusted

    def is_trusted(self, identity: MCPServerIdentity) -> bool:
        return identity in self.load_trusted()

    def append_trust(self, identity: MCPServerIdentity) -> bool:
        trusted = self.load_trusted()
        if identity in trusted:
            return True
        trusted.add(identity)
        entries = [
            {
                "server": item.server,
                "server_fingerprint": item.server_fingerprint,
                "decision": "trust",
            }
            for item in sorted(
                trusted,
                key=lambda item: (item.server, item.server_fingerprint),
            )
        ]
        payload = yaml.safe_dump(
            {"version": 1, "servers": entries},
            allow_unicode=True,
            sort_keys=False,
        )
        try:
            secure_atomic_write_text(self.path, payload, root=self._root)
        except OSError:
            return False
        return True


class MCPRuleStore:
    """User-owned persistent MCP approvals; arguments and credentials are never stored."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = absolute_path(path or (Path.home() / ".birdcode" / "mcp-rules.yaml"))
        self._root = absolute_path(Path.home() if path is None else self.path.parent)

    def load_allowed(self) -> set[MCPToolIdentity]:
        try:
            raw = yaml.safe_load(secure_read_text(self.path, root=self._root))
        except (OSError, UnicodeError, yaml.YAMLError):
            return set()
        if not isinstance(raw, dict) or raw.get("version") != 2:
            return set()
        entries = raw.get("rules", [])
        allowed: set[MCPToolIdentity] = set()
        if not isinstance(entries, list):
            return allowed
        for entry in entries:
            if not isinstance(entry, dict) or entry.get("decision") != "allow":
                continue
            server = entry.get("server")
            tool = entry.get("tool")
            fingerprint = entry.get("server_fingerprint")
            definition = entry.get("tool_definition_fingerprint")
            if (
                _valid_text(server)
                and _valid_text(tool)
                and _valid_text(fingerprint)
                and _valid_text(definition)
            ):
                allowed.add(MCPToolIdentity(server, tool, fingerprint, definition))
        return allowed

    def append_allow(self, identity: MCPToolIdentity) -> bool:
        allowed = self.load_allowed()
        if identity in allowed:
            return True
        allowed.add(identity)
        entries = [
            {
                "server": item.server,
                "tool": item.tool,
                "server_fingerprint": item.server_fingerprint,
                "tool_definition_fingerprint": item.tool_definition_fingerprint,
                "decision": "allow",
            }
            for item in sorted(
                allowed,
                key=lambda item: (
                    item.server,
                    item.tool,
                    item.server_fingerprint,
                    item.tool_definition_fingerprint,
                ),
            )
        ]
        payload = yaml.safe_dump(
            {"version": 2, "rules": entries},
            allow_unicode=True,
            sort_keys=False,
        )
        try:
            secure_atomic_write_text(self.path, payload, root=self._root)
        except OSError:
            return False
        return True


class MCPStateStore:
    """Unified, user-owned MCP trust and persistent approval state.

    The state file is intentionally separate from MCP connection configuration.
    It contains only server/tool identities and their fingerprints; connection
    arguments, environment variables, headers, and call arguments never enter
    this store.

    Existing installations are read from the two legacy stores only until the
    first successful write creates ``mcp-state.yaml``.  Once that file exists,
    it is the sole source of persisted state, including when it is malformed:
    malformed state fails closed rather than falling back to stale files.
    """

    _VERSION = 1
    _STATE_FIELDS = frozenset({"version", "trusted_servers", "allowed_tools"})
    _TRUSTED_ENTRY_FIELDS = frozenset(
        {"server", "server_fingerprint", "decision"}
    )
    _ALLOWED_ENTRY_FIELDS = frozenset(
        {
            "server",
            "tool",
            "server_fingerprint",
            "tool_definition_fingerprint",
            "decision",
        }
    )

    def __init__(
        self,
        path: str | Path | None = None,
        *,
        trust_path: str | Path | None = None,
        rules_path: str | Path | None = None,
        legacy_trust_path: str | Path | None = None,
        legacy_rules_path: str | Path | None = None,
    ) -> None:
        if trust_path is not None and legacy_trust_path is not None:
            raise TypeError("trust_path and legacy_trust_path are aliases")
        if rules_path is not None and legacy_rules_path is not None:
            raise TypeError("rules_path and legacy_rules_path are aliases")
        self.path = absolute_path(path or (Path.home() / ".birdcode" / "mcp-state.yaml"))
        self._root = absolute_path(Path.home() if path is None else self.path.parent)
        self.legacy_trust_path = Path(
            legacy_trust_path
            or trust_path
            or (Path.home() / ".birdcode" / "mcp-trust.yaml")
        )
        self.legacy_rules_path = Path(
            legacy_rules_path
            or rules_path
            or (Path.home() / ".birdcode" / "mcp-rules.yaml")
        )

    @staticmethod
    def _valid_text(value: Any) -> TypeGuard[str]:
        return _valid_text(value)

    @classmethod
    def _parse_trusted_servers(
        cls, entries: Any
    ) -> set[MCPServerIdentity] | None:
        if not isinstance(entries, list):
            return None
        trusted: set[MCPServerIdentity] = set()
        for entry in entries:
            if not isinstance(entry, dict):
                return None
            if set(entry) != cls._TRUSTED_ENTRY_FIELDS:
                return None
            server = entry.get("server")
            fingerprint = entry.get("server_fingerprint")
            decision = entry.get("decision")
            if not cls._valid_text(server) or not cls._valid_text(fingerprint):
                return None
            if decision != "trust":
                return None
            trusted.add(MCPServerIdentity(server, fingerprint))
        return trusted

    @classmethod
    def _parse_allowed_tools(cls, entries: Any) -> set[MCPToolIdentity] | None:
        if not isinstance(entries, list):
            return None
        allowed: set[MCPToolIdentity] = set()
        for entry in entries:
            if not isinstance(entry, dict):
                return None
            if set(entry) != cls._ALLOWED_ENTRY_FIELDS:
                return None
            server = entry.get("server")
            tool = entry.get("tool")
            fingerprint = entry.get("server_fingerprint")
            definition = entry.get("tool_definition_fingerprint")
            decision = entry.get("decision")
            if not (
                cls._valid_text(server)
                and cls._valid_text(tool)
                and cls._valid_text(fingerprint)
                and cls._valid_text(definition)
            ):
                return None
            if decision != "allow":
                return None
            allowed.add(MCPToolIdentity(server, tool, fingerprint, definition))
        return allowed

    def _read_state(
        self,
    ) -> tuple[bool, bool, set[MCPServerIdentity], set[MCPToolIdentity]]:
        """Return ``(exists, valid, trusted, allowed)`` for the new file."""
        # lexists treats a broken symlink or a directory at the state path as
        # present.  Both must fail closed instead of enabling legacy fallback.
        if not os.path.lexists(self.path):
            return False, True, set(), set()
        try:
            raw = yaml.safe_load(secure_read_text(self.path, root=self._root))
        except (OSError, UnicodeError, yaml.YAMLError):
            return True, False, set(), set()
        if not isinstance(raw, dict):
            return True, False, set(), set()
        if set(raw) != self._STATE_FIELDS:
            return True, False, set(), set()
        version = raw.get("version")
        if isinstance(version, bool) or not isinstance(version, int):
            return True, False, set(), set()
        if version != self._VERSION:
            return True, False, set(), set()
        trusted = self._parse_trusted_servers(raw.get("trusted_servers"))
        allowed = self._parse_allowed_tools(raw.get("allowed_tools"))
        if trusted is None or allowed is None:
            return True, False, set(), set()
        return True, True, trusted, allowed

    def _load_legacy_trusted(self) -> set[MCPServerIdentity]:
        return MCPServerTrustStore(self.legacy_trust_path).load_trusted()

    def _load_legacy_allowed(self) -> set[MCPToolIdentity]:
        return MCPRuleStore(self.legacy_rules_path).load_allowed()

    def _snapshot(
        self,
    ) -> tuple[bool, bool, set[MCPServerIdentity], set[MCPToolIdentity]]:
        exists, valid, trusted, allowed = self._read_state()
        if exists:
            return exists, valid, trusted, allowed
        return (
            False,
            True,
            self._load_legacy_trusted(),
            self._load_legacy_allowed(),
        )

    @staticmethod
    def _trusted_entries(
        trusted: set[MCPServerIdentity],
    ) -> list[dict[str, str]]:
        return [
            {
                "server": item.server,
                "server_fingerprint": item.server_fingerprint,
                "decision": "trust",
            }
            for item in sorted(
                trusted,
                key=lambda item: (item.server, item.server_fingerprint),
            )
        ]

    @staticmethod
    def _allowed_entries(
        allowed: set[MCPToolIdentity],
    ) -> list[dict[str, str]]:
        return [
            {
                "server": item.server,
                "tool": item.tool,
                "server_fingerprint": item.server_fingerprint,
                "tool_definition_fingerprint": item.tool_definition_fingerprint,
                "decision": "allow",
            }
            for item in sorted(
                allowed,
                key=lambda item: (
                    item.server,
                    item.tool,
                    item.server_fingerprint,
                    item.tool_definition_fingerprint,
                ),
            )
        ]

    def _write_state(
        self,
        trusted: set[MCPServerIdentity],
        allowed: set[MCPToolIdentity],
    ) -> bool:
        payload = yaml.safe_dump(
            {
                "version": self._VERSION,
                "trusted_servers": self._trusted_entries(trusted),
                "allowed_tools": self._allowed_entries(allowed),
            },
            allow_unicode=True,
            sort_keys=False,
        )
        try:
            secure_atomic_write_text(self.path, payload, root=self._root)
        except (OSError, UnicodeError):
            return False
        return True

    @contextmanager
    def _exclusive_lock(self):
        # Preserve the existing lock pathname for cooperating older writers.
        path = self.path.with_name(self.path.name + ".lock")
        with SidecarLock(path, root=self._root):
            yield

    def load_trusted(self) -> set[MCPServerIdentity]:
        _exists, valid, trusted, _allowed = self._snapshot()
        return trusted if valid else set()

    def is_trusted(self, identity: MCPServerIdentity) -> bool:
        return identity in self.load_trusted()

    def append_trust(self, identity: MCPServerIdentity) -> bool:
        try:
            with self._exclusive_lock():
                exists, valid, trusted, allowed = self._snapshot()
                if exists and not valid:
                    return False
                if exists and identity in trusted:
                    return True
                trusted.add(identity)
                return self._write_state(trusted, allowed)
        except OSError:
            return False

    def load_allowed(self) -> set[MCPToolIdentity]:
        _exists, valid, _trusted, allowed = self._snapshot()
        return allowed if valid else set()

    def append_allow(self, identity: MCPToolIdentity) -> bool:
        try:
            with self._exclusive_lock():
                exists, valid, trusted, allowed = self._snapshot()
                if exists and not valid:
                    return False
                if exists and identity in allowed:
                    return True
                allowed.add(identity)
                return self._write_state(trusted, allowed)
        except OSError:
            return False


class MCPToolPolicy:
    def __init__(
        self,
        config: MCPPolicyConfig | None = None,
        *,
        rule_store: MCPRuleStore | None = None,
        server_trust_store: MCPServerTrustStore | None = None,
        state_store: MCPStateStore | None = None,
        profile_registry: MCPToolProfileRegistry | None = None,
    ) -> None:
        self.config = config or MCPPolicyConfig()
        unified_store = state_store or MCPStateStore()
        self.state_store = unified_store
        # Keep the legacy injection points for callers/tests that intentionally
        # scope each store to a temporary path.  Normal production construction
        # has both attributes pointing at the unified state store.
        self.rule_store = rule_store or unified_store
        self.server_trust_store = server_trust_store or unified_store
        self.profile_registry = profile_registry or MCPToolProfileRegistry()
        self._session_allowed: set[MCPToolIdentity] = set()
        self._session_trusted_servers: set[MCPServerIdentity] = set()

    def server_trust_state(
        self, identity: MCPServerIdentity
    ) -> MCPServerTrustState:
        server_config = self.config.servers.get(identity.server)
        if server_config is not None and server_config.trusted is not None:
            return "allow" if server_config.trusted else "deny"
        if (
            identity in self._session_trusted_servers
            or self.server_trust_store.is_trusted(identity)
        ):
            return "allow"
        return "ask"

    def server_is_trusted(
        self, server: str, server_fingerprint: str
    ) -> bool:
        return self.server_trust_state(
            MCPServerIdentity(server, server_fingerprint)
        ) == "allow"

    def trust_server(self, identity: MCPServerIdentity) -> bool:
        self._session_trusted_servers.add(identity)
        return self.server_trust_store.append_trust(identity)

    def allow_for_session(self, identity: MCPToolIdentity) -> None:
        self._session_allowed.add(identity)

    def allow_always(self, identity: MCPToolIdentity) -> bool:
        return self.rule_store.append_allow(identity)

    def server_config(self, server: str) -> MCPServerPolicyConfig:
        return self.config.servers.get(
            server,
            MCPServerPolicyConfig(policy=self.config.default_policy),
        )

    def policy_for(self, server: str) -> MCPServicePolicy:
        return self.server_config(server).policy

    def is_tool_enabled(self, server: str, tool: str) -> bool:
        config = self.server_config(server)
        enabled = config.enabled_tools
        return (
            (enabled is None or tool in enabled)
            and tool not in config.disabled_tools
        )

    def assess_tool(self, config: Any, identity: MCPToolIdentity) -> MCPToolAssessment:
        return self.profile_registry.assess(config, identity)

    def evaluate(
        self,
        identity: MCPToolIdentity,
        hints: MCPToolHints,
        assessment: MCPToolAssessment,
        mode: PermissionMode,
    ) -> MCPPolicyDecision:
        server_identity = MCPServerIdentity(
            identity.server, identity.server_fingerprint
        )
        if self.server_trust_state(server_identity) != "allow":
            return MCPPolicyDecision("deny", "MCP server is not trusted")

        server_config = self.server_config(identity.server)
        tool_override = server_config.tools.get(identity.tool)
        approval = tool_override.approval if tool_override is not None else None

        if identity.tool in server_config.disabled_tools:
            return MCPPolicyDecision("deny", "MCP tool is explicitly disabled")

        if (
            server_config.enabled_tools is not None
            and identity.tool not in server_config.enabled_tools
        ):
            return MCPPolicyDecision("deny", "MCP tool is not enabled")

        if approval == "deny":
            return MCPPolicyDecision("deny", "MCP tool is denied by policy")

        if mode is PermissionMode.PLAN:
            if (
                assessment.source == "local_profile"
                and assessment.matched
                and assessment.effect == "read"
            ):
                return MCPPolicyDecision(
                    "allow",
                    "Plan allows locally audited read-only MCP tool",
                    assessment_source="local_profile",
                )
            return MCPPolicyDecision(
                "deny", "Plan denies MCP tool not locally audited read-only"
            )

        if mode is PermissionMode.BYPASS:
            return MCPPolicyDecision("allow", "bypassPermissions allows trusted MCP tool")

        if approval == "ask":
            if mode is PermissionMode.DONT_ASK:
                return MCPPolicyDecision("deny", "dontAsk cannot ask for MCP tool")
            return MCPPolicyDecision(
                "ask", "MCP tool is configured to ask for confirmation", persistence_allowed=False
            )

        if approval == "allow":
            return MCPPolicyDecision(
                "allow", "MCP tool is explicitly configured to allow"
            )

        persisted = (
            identity in self._session_allowed
            or identity in self.rule_store.load_allowed()
        )
        if persisted:
            return MCPPolicyDecision(
                "allow", "MCP tool has explicit approval", persistence_allowed=True
            )

        if mode is PermissionMode.CUSTOM:
            return MCPPolicyDecision(
                "ask", "custom mode requires confirmation", persistence_allowed=True
            )

        source: MCPAssessmentSource = assessment.source
        auto_read = False
        reason = "MCP tool is not locally proven read-only"
        if (
            server_config.policy in {"balanced", "service_hints"}
            and assessment.source == "local_profile"
            and assessment.matched
            and assessment.effect == "read"
        ):
            auto_read = True
            source = "local_profile"
            reason = "MCP tool is locally audited read-only"
        elif server_config.policy == "service_hints" and hints.read_only is True:
            source = "service_hint"
            if hints.destructive is not True:
                auto_read = True
                reason = "MCP service declares the tool read-only"
            else:
                reason = "MCP service declares conflicting destructive annotations"

        if auto_read:
            return MCPPolicyDecision("allow", reason, assessment_source=source)
        if mode is PermissionMode.DONT_ASK:
            return MCPPolicyDecision(
                "deny",
                "dontAsk denies MCP tool that would require confirmation",
                assessment_source=source,
            )
        return MCPPolicyDecision(
            "ask",
            reason,
            persistence_allowed=True,
            assessment_source=source,
        )
