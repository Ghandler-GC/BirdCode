from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from birdcode.config import MCPServerConfig
from birdcode.mcp.client import MCPClient
from birdcode.mcp.tool_wrapper import (
    MCPRemoteTaskCancelTool,
    MCPRemoteTaskStatusTool,
    MCPToolWrapper,
)
from birdcode.permissions.mcp_policy import (
    MCPServerIdentity,
    MCPToolIdentity,
    MCPToolPolicy,
    mcp_server_fingerprint,
    mcp_tool_definition_fingerprint,
)
from birdcode.sandbox import SandboxBackend, SandboxPolicy
from birdcode.tools import ToolRegistry
from birdcode.tools.base import Tool

logger = logging.getLogger(__name__)

MCPServerTrustCallback = Callable[
    [str, MCPServerConfig, str], Awaitable[bool]
]


@dataclass(frozen=True)
class MCPServerStatus:
    policy: str
    sandbox: str = "unknown"
    discovered_tools: int = 0
    registered_tools: int = 0
    filtered_tools: int = 0
    profile_matched_tools: int = 0
    profile_drifted_tools: int = 0


class MCPManager:


    def __init__(
        self,
        policy: MCPToolPolicy | None = None,
        *,
        sandbox_backend: SandboxBackend | None = None,
        sandbox_policy: SandboxPolicy | None = None,
    ) -> None:
        if (sandbox_backend is None) != (sandbox_policy is None):
            raise ValueError(
                "stdio MCP sandbox requires both a backend and a policy"
            )
        self._configs: dict[str, MCPServerConfig] = {}
        self._clients: dict[str, MCPClient] = {}
        self._policy = policy or MCPToolPolicy()
        self._sandbox_backend = sandbox_backend
        self._sandbox_policy = sandbox_policy
        self._status: dict[str, MCPServerStatus] = {}

    @property
    def sandbox_backend(self) -> SandboxBackend | None:
        return self._sandbox_backend

    def _new_client(self, config: MCPServerConfig) -> MCPClient:
        if self._sandbox_backend is None and self._sandbox_policy is None:
            return MCPClient(config)
        return MCPClient(
            config,
            sandbox_backend=self._sandbox_backend,
            sandbox_policy=self._sandbox_policy,
        )

    async def rebind_sandbox(self, policy: SandboxPolicy) -> None:
        """Restart live stdio clients before applying a changed sandbox boundary."""
        if self._sandbox_backend is None:
            raise RuntimeError("MCP manager has no sandbox backend")
        if policy == self._sandbox_policy:
            return
        self._sandbox_policy = policy
        for name, client in self._clients.items():
            config = self._configs.get(name)
            if config is not None and not config.is_stdio:
                continue
            await client.close()
            client.set_sandbox_boundary(self._sandbox_backend, policy)


    def load_configs(self, configs: list[MCPServerConfig]) -> None:
        for cfg in configs:
            self._configs[cfg.name] = cfg
            self._status[cfg.name] = MCPServerStatus(
                policy=self._policy.policy_for(cfg.name),
                sandbox=self._sandbox_summary(cfg),
            )

    def _sandbox_summary(self, config: MCPServerConfig) -> str:
        if not config.is_stdio:
            return "not applicable (remote HTTP service)"
        if self._sandbox_backend is None or self._sandbox_policy is None:
            return "missing (stdio unavailable)"
        enforcement = "enforced" if self._sandbox_backend.enforced else "not enforced"
        network = "allowed" if self._sandbox_policy.network_access else "denied"
        return (
            f"{self._sandbox_backend.name} {enforcement}; "
            f"mode={self._sandbox_policy.mode.value}; network={network}"
        )

    def server_status(self, name: str) -> MCPServerStatus:
        return self._status.get(
            name, MCPServerStatus(policy=self._policy.policy_for(name))
        )


    async def register_all_tools(
        self,
        registry: ToolRegistry,
        *,
        request_server_trust: MCPServerTrustCallback | None = None,
    ) -> list[str]:
        errors: list[str] = []
        for name, config in self._configs.items():
            fingerprint = mcp_server_fingerprint(config)
            identity = MCPServerIdentity(name, fingerprint)
            trust_state = self._policy.server_trust_state(identity)
            if trust_state == "deny":
                msg = f"MCP server '{name}' is explicitly not trusted"
                logger.warning(msg)
                errors.append(msg)
                continue
            if trust_state == "ask":
                if request_server_trust is None:
                    msg = f"MCP server '{name}' requires trust confirmation"
                    logger.warning(msg)
                    errors.append(msg)
                    continue
                try:
                    approved = await request_server_trust(
                        name, config, fingerprint
                    )
                except Exception as exc:
                    msg = (
                        f"MCP server '{name}' trust confirmation failed: {exc}"
                    )
                    logger.warning(msg)
                    errors.append(msg)
                    continue
                if not approved:
                    msg = f"MCP server '{name}' trust was declined"
                    logger.warning(msg)
                    errors.append(msg)
                    continue
                if not self._policy.trust_server(identity):
                    logger.warning(
                        "Could not persist trust for MCP server '%s'; "
                        "connection is trusted for this session only",
                        name,
                    )
            try:
                client = self._new_client(config)
                await client.connect()
                self._clients[name] = client

                tools = await client.list_tools()
                registered = 0
                filtered = 0
                profile_matched = 0
                profile_drifted = 0
                for tool_def in tools:
                    if not self._policy.is_tool_enabled(name, tool_def.name):
                        filtered += 1
                        logger.info(
                            "Filtered disabled MCP tool: %s.%s", name, tool_def.name
                        )
                        continue
                    definition_fingerprint = mcp_tool_definition_fingerprint(tool_def)
                    tool_identity = MCPToolIdentity(
                        server=name,
                        tool=tool_def.name,
                        server_fingerprint=fingerprint,
                        tool_definition_fingerprint=definition_fingerprint,
                    )
                    assessment = self._policy.assess_tool(config, tool_identity)
                    if assessment.source == "local_profile":
                        if assessment.matched:
                            profile_matched += 1
                        else:
                            profile_drifted += 1
                    try:
                        wrapper = MCPToolWrapper(
                            name,
                            tool_def,
                            client,
                            server_fingerprint=fingerprint,
                            assessment=assessment,
                        )
                    except Exception as exc:
                        # One malformed tool definition must not hide the
                        # server's remaining tools.
                        detail = str(exc).strip().splitlines()
                        msg = (
                            f"MCP server '{name}': tool '{tool_def.name}' skipped: "
                            f"invalid input schema: {detail[0] if detail else type(exc).__name__}"
                        )
                        logger.warning(msg)
                        errors.append(msg)
                        continue
                    registry.register(wrapper)
                    registered += 1
                    logger.info("Registered MCP tool: %s", wrapper.name)
                if client.supports_task_tools is True:
                    task_tools: list[Tool] = [MCPRemoteTaskStatusTool(name, client)]
                    if client.supports_task_cancel is True:
                        task_tools.append(MCPRemoteTaskCancelTool(name, client))
                    for task_tool in task_tools:
                        registry.register(task_tool)
                        logger.info(
                            "Registered MCP task control: %s", task_tool.name
                        )
                self._status[name] = MCPServerStatus(
                    policy=self._policy.policy_for(name),
                    sandbox=self._sandbox_summary(config),
                    discovered_tools=len(tools),
                    registered_tools=registered,
                    filtered_tools=filtered,
                    profile_matched_tools=profile_matched,
                    profile_drifted_tools=profile_drifted,
                )

            except Exception as e:
                msg = f"MCP server '{name}': {e}"
                logger.warning(msg)
                errors.append(msg)

        return errors


    async def get_client(self, name: str) -> MCPClient | None:
        config = self._configs.get(name)
        if config is None:
            return None
        fingerprint = mcp_server_fingerprint(config)
        if not self._policy.server_is_trusted(name, fingerprint):
            return None
        client = self._clients.get(name)
        if client is None:
            client = self._new_client(config)
            await client.connect()
            self._clients[name] = client
            return client

        if not client.is_alive:
            logger.info("Reconnecting MCP server '%s'", name)
            await client.close()
            client = self._new_client(self._configs[name])
            await client.connect()
            self._clients[name] = client

        return client


    async def shutdown(self) -> None:
        async def close_one(name: str, client: MCPClient) -> None:
            try:
                await client.close()
                logger.info("MCP server '%s' closed", name)
            except Exception:
                logger.debug("Error closing MCP server '%s'", name, exc_info=True)

        await asyncio.gather(
            *(close_one(name, client) for name, client in self._clients.items())
        )
        self._clients.clear()
