"""MCP 客户端系统的测试（第 6 章）。"""
from __future__ import annotations

import asyncio
import os
import textwrap
import tempfile
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import yaml

from birdcode.config import (
    AppConfig,
    ConfigError,
    MCPServerConfig,
    build_child_env,
    load_config,
    resolve_env_vars,
)
from birdcode.permissions import PermissionMode

# ===========================================================================
# resolve_env_vars
# ===========================================================================

class TestResolveEnvVars:

    def test_substitutes_existing_var(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("MY_TOKEN", "secret123")
        assert resolve_env_vars("${MY_TOKEN}") == "secret123"

    def test_preserves_missing_var(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("NONEXISTENT_VAR", raising=False)
        assert resolve_env_vars("${NONEXISTENT_VAR}") == "${NONEXISTENT_VAR}"

    def test_no_placeholder_passthrough(self) -> None:
        assert resolve_env_vars("plain-text") == "plain-text"

    def test_multiple_vars(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("A", "hello")
        monkeypatch.setenv("B", "world")
        assert resolve_env_vars("${A}-${B}") == "hello-world"

    def test_mixed_existing_and_missing(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("EXISTS", "yes")
        monkeypatch.delenv("NOPE", raising=False)
        assert resolve_env_vars("${EXISTS}/${NOPE}") == "yes/${NOPE}"

# ===========================================================================
# build_child_env
# ===========================================================================

class TestBuildChildEnv:
    def test_includes_path(self) -> None:
        env = build_child_env(None)
        assert "PATH" in env

    def test_includes_declared_vars(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("MY_SECRET", "abc")
        env = build_child_env({"TOKEN": "${MY_SECRET}"})
        assert env["TOKEN"] == "abc"
        assert "PATH" in env

    def test_excludes_host_vars(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-secret")
        env = build_child_env({"FOO": "bar"})
        assert "ANTHROPIC_API_KEY" not in env
        assert env["FOO"] == "bar"

    def test_empty_declared_env(self) -> None:
        env = build_child_env({})
        assert "PATH" in env
        assert len(env) == 1

# ===========================================================================
# load_config：解析 mcp_servers
# ===========================================================================

class TestLoadConfigMCP:
    def _write_config(self, tmp_path: Path, content: str, *, split_config) -> Path:
        p = tmp_path / "config.yaml"
        split_config(p, textwrap.dedent(content))
        return p

    def test_no_mcp_servers(self, tmp_path: Path, *, split_config) -> None:
        path = self._write_config(
            tmp_path,
            """\
            providers:
              - name: test
                protocol: openai
                base_url: http://localhost
                model: gpt-4o
        """,
            split_config=split_config,
        )
        config = load_config(path)
        assert config.mcp_servers == []

    def test_stdio_server(self, tmp_path: Path, *, split_config) -> None:
        path = self._write_config(
            tmp_path,
            """\
            providers:
              - name: test
                protocol: openai
                base_url: http://localhost
                model: gpt-4o
            mcp:
              servers:
                github:
                  command: npx
                  args: ["-y", "@modelcontextprotocol/server-github"]
                  env:
                    GITHUB_TOKEN: "${GITHUB_TOKEN}"
        """,
            split_config=split_config,
        )
        config = load_config(path)
        assert len(config.mcp_servers) == 1
        srv = config.mcp_servers[0]
        assert srv.name == "github"
        assert srv.command == "npx"
        assert srv.is_stdio is True
        assert srv.args == ["-y", "@modelcontextprotocol/server-github"]

    def test_http_server(self, tmp_path: Path, *, split_config) -> None:
        path = self._write_config(
            tmp_path,
            """\
            providers:
              - name: test
                protocol: openai
                base_url: http://localhost
                model: gpt-4o
            mcp:
              servers:
                remote:
                  url: "https://api.example.com/mcp"
                  headers:
                    Authorization: "Bearer ${TOKEN}"
        """,
            split_config=split_config,
        )
        config = load_config(path)
        srv = config.mcp_servers[0]
        assert srv.name == "remote"
        assert srv.url == "https://api.example.com/mcp"
        assert srv.is_stdio is False

    def test_both_command_and_url_errors(self, tmp_path: Path, *, split_config) -> None:
        path = self._write_config(
            tmp_path,
            """\
            providers:
              - name: test
                protocol: openai
                base_url: http://localhost
                model: gpt-4o
            mcp:
              servers:
                bad:
                  command: npx
                  url: "https://example.com"
        """,
            split_config=split_config,
        )
        with pytest.raises(ConfigError, match="cannot have both"):
            load_config(path)

    def test_neither_command_nor_url_errors(self, tmp_path: Path, *, split_config) -> None:
        path = self._write_config(
            tmp_path,
            """\
            providers:
              - name: test
                protocol: openai
                base_url: http://localhost
                model: gpt-4o
            mcp:
              servers:
                bad:
                  env:
                    FOO: bar
        """,
            split_config=split_config,
        )
        with pytest.raises(ConfigError, match="must have either"):
            load_config(path)

# ===========================================================================
# MCPToolWrapper
# ===========================================================================

class TestMCPToolWrapper:
    def test_name_format(self) -> None:
        from mcp import types as mcp_types
        from birdcode.mcp.tool_wrapper import MCPToolWrapper
        from birdcode.mcp.client import MCPClient

        tool_def = mcp_types.Tool(
            name="search_issues",
            description="Search GitHub issues",
            inputSchema={
                "type": "object",
                "properties": {
                    "repo": {"type": "string"},
                    "query": {"type": "string"},
                },
                "required": ["repo"],
            },
        )
        mock_client = MagicMock(spec=MCPClient)
        wrapper = MCPToolWrapper("github", tool_def, mock_client)

        assert wrapper.name == "mcp__github__search_issues"
        assert wrapper.category == "command"
        assert wrapper.description == "Search GitHub issues"

    def test_get_schema_uses_original_input_schema(self) -> None:
        from mcp import types as mcp_types
        from birdcode.mcp.tool_wrapper import MCPToolWrapper

        input_schema = {
            "type": "object",
            "properties": {"q": {"type": "string"}},
            "required": ["q"],
        }
        tool_def = mcp_types.Tool(
            name="search",
            description="Search",
            inputSchema=input_schema,
        )
        mock_client = MagicMock()
        wrapper = MCPToolWrapper("srv", tool_def, mock_client)

        schema = wrapper.get_schema()
        assert schema["name"] == "mcp__srv__search"
        assert schema["input_schema"] == input_schema

    @pytest.mark.parametrize(
        ("property_schema", "valid_values", "invalid_value"),
        [
            (
                {"type": ["string", "null"]},
                ["hello", None],
                123,
            ),
            (
                {"anyOf": [{"type": "integer"}, {"type": "null"}]},
                [123, None],
                "123",
            ),
            (
                {"type": "string", "enum": ["open", "closed"]},
                ["open", "closed"],
                "other",
            ),
            (
                {"type": "array", "items": {"type": "integer"}},
                [[1, 2, 3]],
                [1, "two"],
            ),
        ],
    )
    def test_params_model_preserves_json_schema_validation(
        self,
        property_schema: dict,
        valid_values: list,
        invalid_value: object,
    ) -> None:
        from mcp import types as mcp_types
        from pydantic import ValidationError

        from birdcode.mcp.tool_wrapper import MCPToolWrapper

        wrapper = MCPToolWrapper(
            "srv",
            mcp_types.Tool(
                name="run",
                inputSchema={
                    "type": "object",
                    "properties": {"value": property_schema},
                    "required": ["value"],
                    "additionalProperties": False,
                },
            ),
            MagicMock(),
        )

        for value in valid_values:
            assert wrapper.params_model.model_validate({"value": value})
        with pytest.raises(ValidationError):
            wrapper.params_model.model_validate({"value": invalid_value})

    @pytest.mark.asyncio
    async def test_explicit_null_is_forwarded_to_mcp_server(self) -> None:
        from mcp import types as mcp_types

        from birdcode.mcp.tool_wrapper import MCPToolWrapper

        client = MagicMock()
        client.is_alive = True
        client.call_tool = AsyncMock(
            return_value=mcp_types.CallToolResult(content=[])
        )
        wrapper = MCPToolWrapper(
            "srv",
            mcp_types.Tool(
                name="run",
                inputSchema={
                    "type": "object",
                    "properties": {
                        "value": {"type": ["string", "null"]},
                        "optional": {"type": "string"},
                    },
                    "required": ["value"],
                },
            ),
            client,
        )

        await wrapper.execute(wrapper.params_model.model_validate({"value": None}))

        client.call_tool.assert_awaited_once_with("run", {"value": None})


def test_stdio_mcp_parameters_use_the_sandbox_backend(tmp_path: Path) -> None:
    from birdcode.mcp.client import MCPClient
    from birdcode.sandbox import (
        BackendAvailability,
        SandboxBackend,
        SandboxConfig,
        SandboxManager,
    )

    class RecordingBackend(SandboxBackend):
        name = "recording"

        def probe(self):
            return BackendAvailability(True)

        def build_command(self, argv, *, policy, cwd):
            assert policy.workspace_roots == (tmp_path.resolve(),)
            assert cwd == tmp_path.resolve()
            return ("sandbox-launcher", "--", *argv)

    backend = RecordingBackend()
    manager = SandboxManager(
        tmp_path,
        SandboxConfig(enabled=True, required=True),
        backend=backend,
    )
    manager.initialize()
    try:
        client = MCPClient(
            MCPServerConfig(name="demo", command="demo-server", args=["--stdio"]),
            sandbox_backend=manager.backend,
            sandbox_policy=manager.policy_for(PermissionMode.DEFAULT),
        )
        params = client._stdio_parameters()
    finally:
        manager.close()

    assert params.command == "sandbox-launcher"
    assert params.args == ["--", "demo-server", "--stdio"]


def test_stdio_mcp_sandbox_boundary_is_atomic(tmp_path: Path) -> None:
    from birdcode.mcp.client import MCPClient
    from birdcode.sandbox import SandboxPolicy, UnsandboxedBackend

    config = MCPServerConfig(name="demo", command="demo-server")
    backend = UnsandboxedBackend()
    policy = SandboxPolicy.unrestricted(tmp_path)

    with pytest.raises(ValueError, match="requires an explicit sandbox boundary"):
        MCPClient(config)

    with pytest.raises(ValueError, match="both a backend and a policy"):
        MCPClient(config, sandbox_backend=backend)

    client = MCPClient(
        config,
        sandbox_backend=backend,
        sandbox_policy=policy,
    )
    client._alive = True
    with pytest.raises(RuntimeError, match="while the client is connected"):
        client.set_sandbox_boundary(backend, policy)


@pytest.mark.asyncio
async def test_mcp_client_collects_all_tool_pages() -> None:
    from mcp import types as mcp_types

    from birdcode.mcp.client import MCPClient

    client = MCPClient(MCPServerConfig(name="demo", url="https://example.test/mcp"))
    session = AsyncMock()
    session.list_tools.side_effect = [
        mcp_types.ListToolsResult(
            tools=[mcp_types.Tool(name="first", inputSchema={"type": "object"})],
            nextCursor="page-2",
        ),
        mcp_types.ListToolsResult(
            tools=[mcp_types.Tool(name="second", inputSchema={"type": "object"})]
        ),
    ]
    client._session = session

    tools = await client.list_tools()

    assert [tool.name for tool in tools] == ["first", "second"]
    assert [item.kwargs for item in session.list_tools.await_args_list] == [
        {"cursor": None},
        {"cursor": "page-2"},
    ]


@pytest.mark.asyncio
async def test_mcp_client_rejects_repeated_tool_cursor() -> None:
    from mcp import types as mcp_types

    from birdcode.mcp.client import MCPClient

    client = MCPClient(MCPServerConfig(name="demo", url="https://example.test/mcp"))
    session = AsyncMock()
    session.list_tools.side_effect = [
        mcp_types.ListToolsResult(tools=[], nextCursor="repeat"),
        mcp_types.ListToolsResult(tools=[], nextCursor="repeat"),
    ]
    client._session = session

    with pytest.raises(RuntimeError, match="repeated cursor"):
        await client.list_tools()


@pytest.mark.asyncio
async def test_mcp_client_tool_discovery_has_total_timeout() -> None:
    from mcp import types as mcp_types

    from birdcode.mcp.client import MCPClient

    client = MCPClient(
        MCPServerConfig(name="demo", url="https://example.test/mcp"),
        tool_discovery_timeout=0.01,
    )
    session = AsyncMock()
    page = 0

    async def return_first_page_then_wait(**_kwargs: Any) -> Any:
        nonlocal page
        page += 1
        if page == 1:
            return mcp_types.ListToolsResult(tools=[], nextCursor="page-2")
        await asyncio.sleep(30)

    session.list_tools.side_effect = return_first_page_then_wait
    client._session = session

    with pytest.raises(TimeoutError):
        await client.list_tools()
    assert session.list_tools.await_count == 2

# ===========================================================================
# _extract_text
# ===========================================================================

class TestExtractText:
    def test_text_content(self) -> None:
        from mcp import types as mcp_types
        from birdcode.mcp.tool_wrapper import _extract_text

        content = [
            mcp_types.TextContent(type="text", text="hello"),
            mcp_types.TextContent(type="text", text="world"),
        ]
        assert _extract_text(content) == "hello\nworld"

    def test_empty_content(self) -> None:
        from birdcode.mcp.tool_wrapper import _extract_text

        assert _extract_text([]) == "(no output)"

    def test_image_content(self) -> None:
        from mcp import types as mcp_types
        from birdcode.mcp.tool_wrapper import _extract_text

        content = [mcp_types.ImageContent(type="image", data="...", mimeType="image/png")]
        assert "[image: image/png]" in _extract_text(content)

    def test_call_result_uses_snake_case_error_flag(self) -> None:
        from mcp import types as mcp_types
        from birdcode.mcp.tool_wrapper import MCPToolWrapper

        client = MagicMock()
        client.is_alive = True
        client.call_tool = AsyncMock(
            return_value=mcp_types.CallToolResult(
                content=[mcp_types.TextContent(type="text", text="failed")],
                isError=True,
            )
        )
        wrapper = MCPToolWrapper(
            "srv",
            mcp_types.Tool(name="run", inputSchema={"type": "object", "properties": {}}),
            client,
        )

        result = asyncio.run(wrapper.execute(wrapper.params_model()))

        assert result.output == "failed"
        assert result.is_error is True

# ===========================================================================
# MCPManager：部分失败容错
# ===========================================================================

class TestMCPManagerPartialFailure:
    @pytest.mark.asyncio
    async def test_single_server_failure_does_not_block_others(self) -> None:
        from birdcode.mcp.manager import MCPManager
        from birdcode.permissions.mcp_policy import (
            MCPPolicyConfig,
            MCPServerPolicyConfig,
            MCPToolPolicy,
        )
        from birdcode.tools import ToolRegistry

        good_config = MCPServerConfig(
            name="good",
            command="echo",
            args=["hello"],
        )
        bad_config = MCPServerConfig(
            name="bad",
            command="nonexistent_command_xyz_12345",
        )

        manager = MCPManager(
            MCPToolPolicy(
                MCPPolicyConfig(
                    servers={
                        "good": MCPServerPolicyConfig(trusted=True),
                        "bad": MCPServerPolicyConfig(trusted=True),
                    }
                )
            )
        )
        manager.load_configs([bad_config, good_config])

        registry = ToolRegistry()

        with patch("birdcode.mcp.manager.MCPClient") as MockClient:
            good_instance = AsyncMock()
            good_instance.is_alive = True

            from mcp import types as mcp_types
            good_instance.list_tools.return_value = [
                mcp_types.Tool(
                    name="test_tool",
                    description="A test",
                    inputSchema={"type": "object", "properties": {}},
                )
            ]

            bad_instance = AsyncMock()
            bad_instance.connect.side_effect = RuntimeError("command not found")

            def make_client(config: MCPServerConfig) -> AsyncMock:
                if config.name == "bad":
                    return bad_instance
                return good_instance

            MockClient.side_effect = make_client

            errors = await manager.register_all_tools(registry)

        assert len(errors) == 1
        assert "bad" in errors[0]
        assert registry.get("mcp__good__test_tool") is not None


# ===========================================================================
# 真实 stdio 进程：协议错误、连接失效与重连
# ===========================================================================

_RAW_JSONRPC_SERVER = textwrap.dedent(
    """
    import json, os, sys

    for line in sys.stdin:
        msg = json.loads(line)
        mid, method = msg.get("id"), msg.get("method")
        if mid is None:
            continue
        if method == "initialize":
            result = {
                "protocolVersion": msg["params"]["protocolVersion"],
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "raw", "version": "1"},
            }
            out = {"jsonrpc": "2.0", "id": mid, "result": result}
        elif method == "tools/list":
            tools = [
                {"name": name, "inputSchema": {"type": "object", "properties": {}}}
                for name in ("pid", "bad", "crash")
            ]
            out = {"jsonrpc": "2.0", "id": mid, "result": {"tools": tools}}
        elif method == "tools/call":
            name = msg["params"]["name"]
            if name == "bad":
                error = {"code": -32602, "message": "Invalid arguments for tool bad"}
                out = {"jsonrpc": "2.0", "id": mid, "error": error}
            elif name == "crash":
                os._exit(3)
            else:
                text = str(os.getpid())
                out = {"jsonrpc": "2.0", "id": mid,
                       "result": {"content": [{"type": "text", "text": text}]}}
        else:
            out = {"jsonrpc": "2.0", "id": mid, "result": {}}
        sys.stdout.write(json.dumps(out) + "\\n")
        sys.stdout.flush()
    """
)


async def _raw_stdio_wrappers(tmp_path: Path) -> tuple[Any, dict[str, Any]]:
    import sys

    from birdcode.mcp.client import MCPClient
    from birdcode.mcp.tool_wrapper import MCPToolWrapper
    from birdcode.sandbox.backend import UnsandboxedBackend
    from birdcode.sandbox.policy import SandboxPolicy

    script = tmp_path / "raw_server.py"
    script.write_text(_RAW_JSONRPC_SERVER, encoding="utf-8")
    (tmp_path / "ws").mkdir()
    (tmp_path / "session-tmp").mkdir()
    client = MCPClient(
        MCPServerConfig(name="raw", command=sys.executable, args=[str(script)]),
        sandbox_backend=UnsandboxedBackend(),
        sandbox_policy=SandboxPolicy(
            workspace_roots=(tmp_path / "ws",),
            session_tmp=tmp_path / "session-tmp",
        ),
    )
    await client.connect()
    tools = await client.list_tools()
    wrappers = {tool.name: MCPToolWrapper("raw", tool, client) for tool in tools}
    return client, wrappers


async def _call(wrapper: Any) -> Any:
    return await asyncio.wait_for(
        wrapper.execute_authorized(wrapper.params_model()), timeout=10
    )


def _process_running(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    try:
        with open(f"/proc/{pid}/stat", encoding="utf-8") as stream:
            return stream.read().split()[2] != "Z"
    except OSError:
        return True


@pytest.mark.asyncio
async def test_mcp_server_reported_error_keeps_connection_usable(
    tmp_path: Path,
) -> None:
    client, wrappers = await _raw_stdio_wrappers(tmp_path)
    try:
        first_pid = int((await _call(wrappers["pid"])).output)

        failed = await _call(wrappers["bad"])

        assert failed.is_error is True
        assert "Invalid arguments" in failed.output
        assert client.is_alive is True
        second = await _call(wrappers["pid"])
        assert second.is_error is False
        assert int(second.output) == first_pid
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_mcp_reconnect_closes_the_stale_server_process(tmp_path: Path) -> None:
    import gc

    client, wrappers = await _raw_stdio_wrappers(tmp_path)
    try:
        stale_pid = int((await _call(wrappers["pid"])).output)
        client.mark_unavailable()

        reconnected = await _call(wrappers["pid"])
        gc.collect()
        await asyncio.sleep(0.2)
        again = await _call(wrappers["pid"])

        assert reconnected.is_error is False
        assert int(reconnected.output) != stale_pid
        assert again.output == reconnected.output
        assert _process_running(stale_pid) is False
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_mcp_reconnects_after_server_process_exits(tmp_path: Path) -> None:
    import gc

    client, wrappers = await _raw_stdio_wrappers(tmp_path)
    try:
        crashed = await _call(wrappers["crash"])
        assert crashed.is_error is True
        assert client.is_alive is False

        recovered = await _call(wrappers["pid"])
        gc.collect()
        await asyncio.sleep(0.2)
        again = await _call(wrappers["pid"])

        assert recovered.is_error is False
        assert again.output == recovered.output
    finally:
        await client.close()


# ===========================================================================
# 任务方式调用：按工具的 execution.taskSupport 协商（MCP 2025-11-25）
# ===========================================================================

# A server that supports task-augmented tools/call but not tasks/cancel, and
# enforces each tool's taskSupport the way the spec says it should: a task
# request for a forbidden tool and a plain request for a required one are
# answered with -32601. Every request is logged so tests can see what was sent.
_TASK_JSONRPC_SERVER = textwrap.dedent(
    """
    import json, sys
    from datetime import datetime, timezone

    log_path = sys.argv[1]
    SUPPORT = {"plain": None, "forbidden": "forbidden", "optional": "optional",
               "required": "required", "slow": "optional"}
    now = datetime.now(timezone.utc).isoformat()

    def task(name):
        status = "working" if name == "slow" else "completed"
        return {"taskId": "t-" + name, "status": status, "createdAt": now,
                "lastUpdatedAt": now, "ttl": None, "pollInterval": 50}

    for line in sys.stdin:
        msg = json.loads(line)
        mid, method = msg.get("id"), msg.get("method")
        params = msg.get("params") or {}
        with open(log_path, "a", encoding="utf-8") as stream:
            stream.write(json.dumps({"method": method, "task": "task" in params}) + "\\n")
        if mid is None:
            continue
        out = {"jsonrpc": "2.0", "id": mid}
        if method == "initialize":
            out["result"] = {
                "protocolVersion": params["protocolVersion"],
                "capabilities": {"tools": {},
                                 "tasks": {"requests": {"tools": {"call": {}}}}},
                "serverInfo": {"name": "tasks", "version": "1"},
            }
        elif method == "tools/list":
            tools = []
            for name, support in SUPPORT.items():
                tool = {"name": name, "inputSchema": {"type": "object", "properties": {}}}
                if support:
                    tool["execution"] = {"taskSupport": support}
                tools.append(tool)
            out["result"] = {"tools": tools}
        elif method == "tools/call":
            name = params["name"]
            support = SUPPORT[name] or "forbidden"
            as_task = "task" in params
            if (as_task and support == "forbidden") or (not as_task and support == "required"):
                out["error"] = {"code": -32601, "message": "Method not found"}
            elif as_task:
                out["result"] = {"task": task(name)}
            else:
                out["result"] = {"content": [{"type": "text", "text": name + ":plain"}]}
        elif method == "tasks/get":
            out["result"] = task(params["taskId"][2:])
        elif method == "tasks/result":
            name = params["taskId"][2:]
            out["result"] = {"content": [{"type": "text", "text": name + ":task"}]}
        else:
            out["error"] = {"code": -32601, "message": "Method not found"}
        sys.stdout.write(json.dumps(out) + "\\n")
        sys.stdout.flush()
    """
)


async def _task_stdio_wrappers(tmp_path: Path) -> tuple[Any, dict[str, Any], Path]:
    import sys

    from birdcode.mcp.client import MCPClient
    from birdcode.mcp.tool_wrapper import MCPToolWrapper
    from birdcode.sandbox.backend import UnsandboxedBackend
    from birdcode.sandbox.policy import SandboxPolicy

    script = tmp_path / "task_server.py"
    script.write_text(_TASK_JSONRPC_SERVER, encoding="utf-8")
    log = tmp_path / "requests.jsonl"
    (tmp_path / "ws").mkdir()
    (tmp_path / "session-tmp").mkdir()
    client = MCPClient(
        MCPServerConfig(name="tasks", command=sys.executable, args=[str(script), str(log)]),
        sandbox_backend=UnsandboxedBackend(),
        sandbox_policy=SandboxPolicy(
            workspace_roots=(tmp_path / "ws",),
            session_tmp=tmp_path / "session-tmp",
        ),
    )
    await client.connect()
    tools = await client.list_tools()
    wrappers = {tool.name: MCPToolWrapper("tasks", tool, client) for tool in tools}
    return client, wrappers, log


def _logged_requests(log: Path) -> list[dict[str, Any]]:
    import json

    if not log.exists():
        return []
    return [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]


@pytest.mark.asyncio
async def test_mcp_tools_are_called_as_tasks_only_when_they_declare_it(
    tmp_path: Path,
) -> None:
    client, wrappers, log = await _task_stdio_wrappers(tmp_path)
    try:
        outputs = {
            name: await _call(wrappers[name])
            for name in ("plain", "forbidden", "optional", "required")
        }
    finally:
        await client.close()

    assert {name: (r.is_error, r.output) for name, r in outputs.items()} == {
        "plain": (False, "plain:plain"),
        "forbidden": (False, "forbidden:plain"),
        "optional": (False, "optional:task"),
        "required": (False, "required:task"),
    }
    calls = [r["task"] for r in _logged_requests(log) if r["method"] == "tools/call"]
    assert calls == [False, False, True, True]


@pytest.mark.asyncio
async def test_interrupted_task_is_not_cancelled_on_a_server_without_tasks_cancel(
    tmp_path: Path,
) -> None:
    from birdcode.runtime.cancellation import CancellationStatus

    client, wrappers, log = await _task_stdio_wrappers(tmp_path)
    try:
        assert client.supports_task_tools is True
        assert client.supports_task_cancel is False
        running = asyncio.create_task(_call(wrappers["slow"]))
        for _ in range(250):
            if any(r["method"] == "tasks/get" for r in _logged_requests(log)):
                break
            await asyncio.sleep(0.02)
        running.cancel()
        with pytest.raises(asyncio.CancelledError):
            await running
        outcome = client.last_cancellation
    finally:
        await client.close()

    assert outcome is not None
    assert outcome.status is CancellationStatus.UNKNOWN
    assert outcome.task_id == "t-slow"
    assert "tasks/cancel" in outcome.message
    assert "tasks/cancel" not in {r["method"] for r in _logged_requests(log)}


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_supported", [True, False])
async def test_task_cancel_tool_is_registered_only_when_the_server_can_cancel(
    cancel_supported: bool,
) -> None:
    from mcp import types as mcp_types

    from birdcode.mcp.manager import MCPManager
    from birdcode.permissions.mcp_policy import (
        MCPPolicyConfig,
        MCPServerPolicyConfig,
        MCPToolPolicy,
    )
    from birdcode.tools import ToolRegistry

    manager = MCPManager(
        MCPToolPolicy(MCPPolicyConfig(servers={"srv": MCPServerPolicyConfig(trusted=True)}))
    )
    manager.load_configs([MCPServerConfig(name="srv", url="http://127.0.0.1:9/mcp")])
    client = AsyncMock()
    client.supports_task_tools = True
    client.supports_task_cancel = cancel_supported
    client.list_tools.return_value = [
        mcp_types.Tool(name="build", inputSchema={"type": "object", "properties": {}})
    ]
    registry = ToolRegistry()
    with patch.object(manager, "_new_client", return_value=client):
        assert await manager.register_all_tools(registry) == []

    assert registry.get("mcp__srv__task_status") is not None
    assert (registry.get("mcp__srv__task_cancel") is not None) is cancel_supported


class TestMCPInvalidToolSchema:
    """One tool with an invalid input schema must not hide the server's other tools."""

    @staticmethod
    async def _register(tools: list[Any]) -> tuple[Any, Any, list[str]]:
        from birdcode.mcp.manager import MCPManager
        from birdcode.permissions.mcp_policy import (
            MCPPolicyConfig,
            MCPServerPolicyConfig,
            MCPToolPolicy,
        )
        from birdcode.tools import ToolRegistry

        manager = MCPManager(
            MCPToolPolicy(MCPPolicyConfig(servers={"srv": MCPServerPolicyConfig(trusted=True)}))
        )
        manager.load_configs([MCPServerConfig(name="srv", url="http://127.0.0.1:9/mcp")])
        client = AsyncMock()
        client.supports_task_tools = False
        client.list_tools.return_value = tools
        registry = ToolRegistry()
        with patch.object(manager, "_new_client", return_value=client):
            errors = await manager.register_all_tools(registry)
        return manager, registry, errors

    @staticmethod
    def _tool(name: str, value_type: str = "string") -> Any:
        from mcp import types as mcp_types

        return mcp_types.Tool(
            name=name,
            inputSchema={"type": "object", "properties": {"q": {"type": value_type}}},
        )

    @pytest.mark.asyncio
    async def test_invalid_schema_skips_only_that_tool(self) -> None:
        manager, registry, errors = await self._register(
            [self._tool("search"), self._tool("broken", "strng"), self._tool("fetch"), self._tool("write")]
        )

        names = sorted(name for name in registry._tools if name.startswith("mcp__"))
        assert names == ["mcp__srv__fetch", "mcp__srv__search", "mcp__srv__write"]
        assert len(errors) == 1
        assert "srv" in errors[0] and "broken" in errors[0]
        assert "invalid input schema" in errors[0]
        assert "\n" not in errors[0]

        status = manager.server_status("srv")
        assert (status.discovered_tools, status.registered_tools) == (4, 3)

    @pytest.mark.asyncio
    async def test_valid_tools_produce_no_errors(self) -> None:
        manager, registry, errors = await self._register([self._tool("search"), self._tool("fetch")])

        assert errors == []
        assert manager.server_status("srv").registered_tools == 2
