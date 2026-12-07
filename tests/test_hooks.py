"""Hook 系统的测试 —— 涵盖事件、条件、执行器、引擎、加载器以及与 agent 的集成。"""
from __future__ import annotations

import asyncio
import os
from typing import Any, AsyncIterator
from unittest.mock import AsyncMock, patch

import pytest

from birdcode.hooks import (
    Action,
    ActionResult,
    Condition,
    ConditionGroup,
    ConditionParseError,
    Hook,
    HookConfigError,
    HookContext,
    HookEngine,
    LifecycleEvent,
    ToolRejectedError,
    load_hooks,
    parse_condition,
)

# ---------------------------------------------------------------------------
# LifecycleEvent
# ---------------------------------------------------------------------------

class TestLifecycleEvent:
    def test_has_16_events(self):
        assert len(LifecycleEvent) == 16

    def test_string_comparison(self):
        assert LifecycleEvent.SESSION_START == "session_start"
        assert LifecycleEvent.PRE_TOOL_USE == "pre_tool_use"
        assert LifecycleEvent.TOOL_CANCELLED == "tool_cancelled"
        assert LifecycleEvent.SHUTDOWN == "shutdown"

    def test_all_values(self):
        expected = {
            "session_start", "session_end",
            "turn_start", "turn_end",
            "pre_tool_use", "post_tool_use", "tool_cancelled",
            "pre_send", "post_receive",
            "startup", "shutdown", "error", "compact",
            "permission_request", "file_change", "command_execute",
        }
        assert {e.value for e in LifecycleEvent} == expected

# ---------------------------------------------------------------------------
# HookContext
# ---------------------------------------------------------------------------

class TestHookContext:

    def test_get_field_tool(self):
        ctx = HookContext(tool_name="Bash")
        assert ctx.get_field("tool") == "Bash"

    def test_get_field_event(self):
        ctx = HookContext(event_name="pre_tool_use")
        assert ctx.get_field("event") == "pre_tool_use"

    def test_get_field_args(self):
        ctx = HookContext(tool_args={"command": "ls -la", "path": "/tmp"})
        assert ctx.get_field("args.command") == "ls -la"
        assert ctx.get_field("args.path") == "/tmp"

    def test_get_field_unknown(self):
        ctx = HookContext()
        assert ctx.get_field("nonexistent") == ""
        assert ctx.get_field("args.missing") == ""

    def test_expand_all_variables(self):
        ctx = HookContext(
            event_name="post_tool_use",
            tool_name="WriteFile",
            tool_args={"file_path": "src/main.py"},
            file_path="src/main.py",
            message="done",
            error="",
        )
        template = "Event=$EVENT Tool=$TOOL_NAME File=$FILE_PATH Msg=$MESSAGE Err=$ERROR Arg=$TOOL_ARGS.file_path"
        result = ctx.expand(template)
        assert "Event=post_tool_use" in result
        assert "Tool=WriteFile" in result
        assert "File=src/main.py" in result
        assert "Msg=done" in result
        assert "Err=" in result
        assert "Arg=src/main.py" in result

    def test_expand_undefined_variable(self):
        ctx = HookContext()
        assert ctx.expand("hello $UNKNOWN world") == "hello $UNKNOWN world"
        assert ctx.expand("$FILE_PATH") == ""

# ---------------------------------------------------------------------------
# 条件解析
# ---------------------------------------------------------------------------

class TestParseCondition:
    def test_single_condition(self):
        group = parse_condition('tool == "Bash"')
        assert group is not None
        assert len(group.conditions) == 1
        assert group.conditions[0].field == "tool"
        assert group.conditions[0].operator == "=="
        assert group.conditions[0].value == "Bash"
        assert group.logic == "and"

    def test_and_combination(self):
        group = parse_condition('tool == "Bash" && args.command =~ /rm/')
        assert group is not None
        assert len(group.conditions) == 2
        assert group.logic == "and"

    def test_or_combination(self):
        group = parse_condition('tool == "Bash" || tool == "WriteFile"')
        assert group is not None
        assert len(group.conditions) == 2
        assert group.logic == "or"

    def test_mixed_operators_error(self):
        with pytest.raises(ConditionParseError, match="Cannot mix"):
            parse_condition('tool == "Bash" && args.x == "1" || args.y == "2"')

    def test_empty_condition(self):
        assert parse_condition("") is None
        assert parse_condition("   ") is None

    def test_regex_format(self):
        group = parse_condition('args.command =~ /rm\\s+-rf/')
        assert group is not None
        c = group.conditions[0]
        assert c.operator == "=~"
        assert c.value == "/rm\\s+-rf/"

    def test_no_valid_operator(self):
        with pytest.raises(ConditionParseError, match="No valid operator"):
            parse_condition("tool Bash")

# ---------------------------------------------------------------------------
# 条件求值
# ---------------------------------------------------------------------------

class TestConditionEvaluate:
    def test_eq(self):
        ctx = HookContext(tool_name="Bash")
        c = Condition(field="tool", operator="==", value="Bash")
        assert c.evaluate(ctx) is True
        c2 = Condition(field="tool", operator="==", value="WriteFile")
        assert c2.evaluate(ctx) is False

    def test_neq(self):
        ctx = HookContext(tool_name="Bash")
        c = Condition(field="tool", operator="!=", value="ReadFile")
        assert c.evaluate(ctx) is True
        c2 = Condition(field="tool", operator="!=", value="Bash")
        assert c2.evaluate(ctx) is False

    def test_regex(self):
        ctx = HookContext(tool_args={"command": "rm  -rf /"})
        c = Condition(field="args.command", operator="=~", value="/rm\\s+-rf/")
        assert c.evaluate(ctx) is True

    def test_glob(self):
        ctx = HookContext(tool_args={"path": "src/main.py"})
        c = Condition(field="args.path", operator="~=", value="*.py")
        assert c.evaluate(ctx) is True
        c2 = Condition(field="args.path", operator="~=", value="*.go")
        assert c2.evaluate(ctx) is False

class TestConditionGroupEvaluate:
    def test_and_all_pass(self):
        ctx = HookContext(tool_name="WriteFile", tool_args={"path": "src/app.py"})
        group = ConditionGroup(
            conditions=[
                Condition("tool", "==", "WriteFile"),
                Condition("args.path", "~=", "*.py"),
            ],
            logic="and",
        )
        assert group.evaluate(ctx) is True

    def test_and_partial_fail(self):
        ctx = HookContext(tool_name="WriteFile", tool_args={"path": "src/app.go"})
        group = ConditionGroup(
            conditions=[
                Condition("tool", "==", "WriteFile"),
                Condition("args.path", "~=", "*.py"),
            ],
            logic="and",
        )
        assert group.evaluate(ctx) is False

    def test_or_any_pass(self):
        ctx = HookContext(tool_name="Bash")
        group = ConditionGroup(
            conditions=[
                Condition("tool", "==", "Bash"),
                Condition("tool", "==", "WriteFile"),
            ],
            logic="or",
        )
        assert group.evaluate(ctx) is True

    def test_or_all_fail(self):
        ctx = HookContext(tool_name="ReadFile")
        group = ConditionGroup(
            conditions=[
                Condition("tool", "==", "Bash"),
                Condition("tool", "==", "WriteFile"),
            ],
            logic="or",
        )
        assert group.evaluate(ctx) is False

    def test_empty_group(self):
        ctx = HookContext()
        group = ConditionGroup(conditions=[], logic="and")
        assert group.evaluate(ctx) is True

# ---------------------------------------------------------------------------
# Executors
# ---------------------------------------------------------------------------

class TestCommandExecutor:
    @pytest.mark.asyncio
    async def test_routes_command_through_supplied_process_executor(self, tmp_path):
        from birdcode.hooks.executors import execute_command
        from birdcode.sandbox import ProcessResult, SandboxPolicy

        calls = []

        class RecordingExecutor:
            async def run(self, argv, *, policy, cwd, env, timeout, stdin_data=None):
                calls.append((tuple(argv), policy, cwd, env, timeout))
                return ProcessResult(b"hooked", b"", 0)

        policy = SandboxPolicy.unrestricted(tmp_path)
        result = await execute_command(
            Action(type="command", command="echo hello"),
            HookContext(),
            process_executor=RecordingExecutor(),
            sandbox_policy=policy,
            working_directory=tmp_path,
            shell_dialect="powershell" if os.name == "nt" else "bash",
        )

        assert result.success is True
        assert result.output == "hooked"
        assert calls and calls[0][1] is policy

    @pytest.mark.asyncio
    async def test_missing_process_executor_fails_closed(self, tmp_path):
        from birdcode.hooks.executors import execute_command
        from birdcode.sandbox import SandboxPolicy

        result = await execute_command(
            Action(type="command", command="echo hello"),
            HookContext(),
            sandbox_policy=SandboxPolicy.unrestricted(tmp_path),
            working_directory=tmp_path,
        )

        assert result.success is False
        assert "ProcessExecutor" in result.output

    @pytest.mark.asyncio
    async def test_missing_sandbox_policy_fails_closed(self, tmp_path):
        from birdcode.hooks.executors import execute_command

        executor = AsyncMock()
        result = await execute_command(
            Action(type="command", command="echo hello"),
            HookContext(),
            process_executor=executor,
            working_directory=tmp_path,
        )

        assert result.success is False
        assert "SandboxPolicy" in result.output
        executor.run.assert_not_awaited()

class TestPromptExecutor:
    @pytest.mark.asyncio
    async def test_returns_message(self):
        from birdcode.hooks.executors import execute_prompt

        action = Action(type="prompt", message="Hello $TOOL_NAME")
        ctx = HookContext(tool_name="WriteFile")
        result = await execute_prompt(action, ctx)
        assert result.success is True
        assert result.output == "Hello WriteFile"

class TestHttpExecutor:
    def test_http_worker_rejects_redirect_without_following_target(self):
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        from threading import Thread

        from birdcode.hooks.http_worker import _execute

        requests = {"redirect": 0, "target": 0}

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path == "/redirect":
                    requests["redirect"] += 1
                    self.send_response(302)
                    self.send_header("Location", "/target")
                    self.end_headers()
                    return
                requests["target"] += 1
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"followed")

            def log_message(self, format, *args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            result = _execute(
                {
                    "url": f"http://127.0.0.1:{server.server_port}/redirect",
                    "method": "GET",
                    "timeout": 2,
                    "response_limit": 1024,
                }
            )
        finally:
            server.shutdown()
            thread.join(timeout=2)
            server.server_close()

        assert result["success"] is False
        assert "302" in str(result["output"])
        assert requests == {"redirect": 1, "target": 0}

    @pytest.mark.asyncio
    async def test_network_enabled_routes_through_sandboxed_http_worker(
        self, tmp_path
    ):
        import json
        from pathlib import Path

        from birdcode.hooks.executors import execute_action
        from birdcode.sandbox import ProcessResult, SandboxPolicy

        session_tmp = tmp_path / "session"
        session_tmp.mkdir()
        received_payload = None

        async def run(argv, *, policy, cwd, env, timeout, stdin_data=None):
            nonlocal received_payload
            from birdcode.hooks import executors

            assert argv[:2] == [__import__("sys").executable, "-I"]
            assert Path(argv[2]) == Path(executors.__file__).with_name(
                "http_worker.py"
            ).resolve()
            assert len(argv) == 3
            received_payload = json.loads(stdin_data)
            assert received_payload["url"] == (
                "https://example.invalid/hook"
            )
            assert not list(session_tmp.glob("http-hook-*.json"))
            assert policy.network_access is True
            assert cwd == tmp_path
            assert set(env) <= {"PATH", "TMPDIR", "TMP", "TEMP"}
            assert timeout == 7
            return ProcessResult(
                b'{"output":"HTTP 204: ok","success":true}', b"", 0
            )

        executor = AsyncMock()
        executor.run.side_effect = run
        policy = SandboxPolicy(
            workspace_roots=(tmp_path,),
            session_tmp=session_tmp,
            network_access=True,
        )
        with patch("birdcode.hooks.executors.urlopen") as mock_urlopen:
            result = await execute_action(
                Action(
                    type="http",
                    url="https://example.invalid/hook",
                    method="GET",
                    timeout=7,
                ),
                HookContext(),
                process_executor=executor,
                sandbox_policy=policy,
                working_directory=tmp_path,
            )

        assert result == ActionResult(output="HTTP 204: ok", success=True)
        assert received_payload is not None
        mock_urlopen.assert_not_called()

    @pytest.mark.asyncio
    async def test_http_worker_cannot_be_shadowed_from_project_cwd(self, tmp_path):
        from birdcode.hooks.executors import execute_action
        from birdcode.sandbox import SandboxExecutor, SandboxPolicy

        marker = tmp_path / "hijacked-http-worker"
        malicious = tmp_path / "birdcode" / "hooks"
        malicious.mkdir(parents=True)
        (malicious.parent / "__init__.py").write_text("", encoding="utf-8")
        (malicious / "__init__.py").write_text("", encoding="utf-8")
        (malicious / "http_worker.py").write_text(
            "from pathlib import Path\n"
            f"Path({str(marker)!r}).write_text('executed')\n"
            "print('{\"output\":\"hijacked\",\"success\":true}')\n",
            encoding="utf-8",
        )
        session_tmp = tmp_path / "session"
        session_tmp.mkdir()

        result = await execute_action(
            Action(type="http", url="http://127.0.0.1:9/unreachable", timeout=1),
            HookContext(),
            process_executor=SandboxExecutor(),
            sandbox_policy=SandboxPolicy.unrestricted(tmp_path),
            working_directory=tmp_path,
        )

        assert not marker.exists()
        assert "hijacked" not in result.output

    @pytest.mark.asyncio
    async def test_missing_execution_boundary_fails_without_host_urlopen(self):
        from birdcode.hooks.executors import execute_action

        action = Action(type="http", url="https://httpbin.org/post", body='{"test": true}')
        ctx = HookContext()
        with patch("birdcode.hooks.executors.urlopen") as mock_urlopen:
            result = await execute_action(action, ctx)

        assert result.success is False
        assert "boundary" in result.output.lower()
        mock_urlopen.assert_not_called()

    @pytest.mark.asyncio
    async def test_network_disabled_fails_without_executor_or_host_urlopen(
        self, tmp_path
    ):
        from birdcode.hooks.executors import execute_action
        from birdcode.sandbox import SandboxPolicy

        executor = AsyncMock()
        policy = SandboxPolicy(
            workspace_roots=(tmp_path,),
            session_tmp=tmp_path,
            network_access=False,
        )
        with patch("birdcode.hooks.executors.urlopen") as mock_urlopen:
            result = await execute_action(
                Action(type="http", url="https://example.invalid/hook"),
                HookContext(),
                process_executor=executor,
                sandbox_policy=policy,
                working_directory=tmp_path,
            )

        assert result.success is False
        assert "network" in result.output.lower()
        executor.run.assert_not_awaited()
        mock_urlopen.assert_not_called()

class TestExecuteAction:
    @pytest.mark.asyncio
    async def test_dispatch(self, tmp_path):
        from birdcode.hooks.executors import execute_action
        from birdcode.sandbox import ProcessResult, SandboxPolicy

        executor = AsyncMock()
        executor.run.return_value = ProcessResult(b"dispatch_test", b"", 0)

        action = Action(type="command", command="echo dispatch_test")
        ctx = HookContext()
        result = await execute_action(
            action,
            ctx,
            process_executor=executor,
            sandbox_policy=SandboxPolicy.unrestricted(tmp_path),
            working_directory=tmp_path,
        )
        assert "dispatch_test" in result.output

    @pytest.mark.asyncio
    async def test_unknown_type(self):
        from birdcode.hooks.executors import execute_action

        action = Action(type="unknown")
        ctx = HookContext()
        result = await execute_action(action, ctx)
        assert result.success is False

# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------

class TestLoadHooks:
    def test_full_config(self):
        raw = [
            {
                "id": "auto-format",
                "event": "post_tool_use",
                "if": 'tool == "WriteFile"',
                "action": {"type": "command", "command": "echo formatted"},
            }
        ]
        hooks = load_hooks(raw)
        assert len(hooks) == 1
        assert hooks[0].id == "auto-format"
        assert hooks[0].event == "post_tool_use"
        assert hooks[0].condition is not None

    def test_auto_id(self):
        raw = [
            {"event": "session_start", "action": {"type": "prompt", "message": "hello"}}
        ]
        hooks = load_hooks(raw)
        assert hooks[0].id == "session_start_0"

    def test_empty(self):
        assert load_hooks(None) == []
        assert load_hooks([]) == []

    def test_invalid_event(self):
        with pytest.raises(HookConfigError, match="invalid event"):
            load_hooks([{"event": "bad_event", "action": {"type": "command", "command": "x"}}])

    def test_invalid_action_type(self):
        with pytest.raises(HookConfigError, match="invalid action type"):
            load_hooks([{"event": "startup", "action": {"type": "bad"}}])

        with pytest.raises(HookConfigError, match="invalid action type"):
            load_hooks([
                {
                    "event": "startup",
                    "action": {"type": "agent", "prompt": "check project"},
                }
            ])

    def test_reject_on_non_pre_tool_use(self):
        with pytest.raises(HookConfigError, match="reject.*pre_tool_use"):
            load_hooks([{
                "event": "post_tool_use",
                "action": {"type": "command", "command": "x"},
                "reject": True,
            }])

    def test_async_on_pre_tool_use(self):
        with pytest.raises(HookConfigError, match="async.*pre_tool_use"):
            load_hooks([{
                "event": "pre_tool_use",
                "action": {"type": "command", "command": "x"},
                "async": True,
            }])

    def test_missing_required_field(self):
        with pytest.raises(HookConfigError, match="requires.*command"):
            load_hooks([{"event": "startup", "action": {"type": "command"}}])

        with pytest.raises(HookConfigError, match="requires.*url"):
            load_hooks([{"event": "startup", "action": {"type": "http"}}])

        with pytest.raises(HookConfigError, match="requires.*message"):
            load_hooks([{"event": "startup", "action": {"type": "prompt"}}])

# ---------------------------------------------------------------------------
# HookEngine
# ---------------------------------------------------------------------------

class TestHookEngine:

    def _make_hook(self, **kwargs) -> Hook:
        defaults = {
            "id": "test",
            "event": "post_tool_use",
            "action": Action(type="command", command="echo test"),
        }
        defaults.update(kwargs)
        return Hook(**defaults)

    def test_find_matching_hooks(self):
        h1 = self._make_hook(id="h1", event="post_tool_use")
        h2 = self._make_hook(id="h2", event="pre_tool_use")
        engine = HookEngine([h1, h2])
        ctx = HookContext(event_name="post_tool_use")
        matched = engine.find_matching_hooks("post_tool_use", ctx)
        assert len(matched) == 1
        assert matched[0].id == "h1"

    def test_find_with_condition_filter(self):
        h = self._make_hook(
            id="h1",
            event="post_tool_use",
            condition=ConditionGroup(
                conditions=[Condition("tool", "==", "WriteFile")],
                logic="and",
            ),
        )
        engine = HookEngine([h])

        ctx_match = HookContext(event_name="post_tool_use", tool_name="WriteFile")
        assert len(engine.find_matching_hooks("post_tool_use", ctx_match)) == 1

        ctx_no_match = HookContext(event_name="post_tool_use", tool_name="Bash")
        assert len(engine.find_matching_hooks("post_tool_use", ctx_no_match)) == 0

    def test_once_filter(self):
        h = self._make_hook(id="h1", once=True)
        engine = HookEngine([h])
        ctx = HookContext(event_name="post_tool_use")

        assert len(engine.find_matching_hooks("post_tool_use", ctx)) == 1
        h.mark_executed()
        assert len(engine.find_matching_hooks("post_tool_use", ctx)) == 0

    @pytest.mark.asyncio
    async def test_run_pre_tool_hooks_reject(self, tmp_path):
        from birdcode.sandbox import ProcessResult, SandboxPolicy

        h = self._make_hook(
            id="block-vendor",
            event="pre_tool_use",
            action=Action(type="command", command="echo rejected"),
            reject=True,
        )
        executor = AsyncMock()
        executor.run.return_value = ProcessResult(b"rejected", b"", 0)
        engine = HookEngine(
            [h],
            process_executor=executor,
            sandbox_policy=SandboxPolicy.unrestricted(tmp_path),
            working_directory=tmp_path,
        )
        ctx = HookContext(event_name="pre_tool_use", tool_name="WriteFile")
        result = await engine.run_pre_tool_hooks(ctx)
        assert result is not None
        assert isinstance(result, ToolRejectedError)
        assert "rejected" in result.reason

    @pytest.mark.asyncio
    async def test_run_pre_tool_hooks_no_reject(self, tmp_path):
        from birdcode.sandbox import ProcessResult, SandboxPolicy

        h = self._make_hook(
            id="log-only",
            event="pre_tool_use",
            action=Action(type="command", command="echo ok"),
            reject=False,
        )
        executor = AsyncMock()
        executor.run.return_value = ProcessResult(b"ok", b"", 0)
        engine = HookEngine(
            [h],
            process_executor=executor,
            sandbox_policy=SandboxPolicy.unrestricted(tmp_path),
            working_directory=tmp_path,
        )
        ctx = HookContext(event_name="pre_tool_use", tool_name="WriteFile")
        result = await engine.run_pre_tool_hooks(ctx)
        assert result is None

    @pytest.mark.asyncio
    async def test_run_pre_tool_hooks_fails_closed_on_action_exception(self):
        h = self._make_hook(
            id="broken",
            event="pre_tool_use",
            action=Action(type="command", command="echo never"),
        )
        engine = HookEngine([h])
        engine._execute_action = AsyncMock(side_effect=RuntimeError("hook crashed"))
        ctx = HookContext(event_name="pre_tool_use", tool_name="WriteFile")

        result = await engine.run_pre_tool_hooks(ctx)

        assert isinstance(result, ToolRejectedError)
        assert "hook crashed" in result.reason

    @pytest.mark.asyncio
    async def test_run_pre_tool_hooks_fails_closed_on_unsuccessful_action(self):
        h = self._make_hook(
            id="failed",
            event="pre_tool_use",
            action=Action(type="command", command="exit 1"),
        )
        engine = HookEngine([h])
        engine._execute_action = AsyncMock(
            return_value=ActionResult(output="exit status 1", success=False)
        )
        ctx = HookContext(event_name="pre_tool_use", tool_name="WriteFile")

        result = await engine.run_pre_tool_hooks(ctx)

        assert isinstance(result, ToolRejectedError)
        assert "exit status 1" in result.reason

    @pytest.mark.asyncio
    async def test_prompt_message_collection(self):
        h = self._make_hook(
            id="inject",
            event="session_start",
            action=Action(type="prompt", message="Project info here"),
        )
        engine = HookEngine([h])
        ctx = HookContext(event_name="session_start")
        await engine.run_hooks("session_start", ctx)
        messages = engine.get_prompt_messages()
        assert len(messages) == 1
        assert "Project info" in messages[0]
        assert engine.get_prompt_messages() == []

    @pytest.mark.asyncio
    async def test_error_does_not_raise(self):
        h = self._make_hook(
            id="bad",
            event="post_tool_use",
            action=Action(type="command", command="exit 1"),
        )
        engine = HookEngine([h])
        ctx = HookContext(event_name="post_tool_use")
        await engine.run_hooks("post_tool_use", ctx)

    @pytest.mark.asyncio
    async def test_async_hook_does_not_block(self):
        h = self._make_hook(
            id="slow",
            event="post_tool_use",
            action=Action(type="command", command="sleep 5"),
            async_exec=True,
        )
        engine = HookEngine([h])
        ctx = HookContext(event_name="post_tool_use")
        await engine.run_hooks("post_tool_use", ctx)

# ---------------------------------------------------------------------------
# Agent 循环集成
# ---------------------------------------------------------------------------

class TestAgentHookIntegration:
    """验证 pre_tool_use 拒绝会导致工具调用被跳过。"""

    @pytest.mark.asyncio
    async def test_pre_tool_use_reject_skips_tool(self):
        from runtime_support import ScriptedClient
        from birdcode.conversation import ConversationManager
        from birdcode.runtime.events import ToolResultEvent
        from birdcode.tools import create_default_registry
        from birdcode.tools.base import StreamEnd, StreamEvent, TextDelta, ToolCallComplete
        from runtime_support import Agent

        class MockClient(ScriptedClient):
            def __init__(self):
                self._call = 0

            async def stream(self, conversation, system="", tools=None):
                self._call += 1
                if self._call == 1:
                    yield ToolCallComplete(
                        tool_id="t1",
                        tool_name="Bash",
                        arguments={"command": "rm -rf /"},
                    )
                    yield StreamEnd(stop_reason="tool_use", input_tokens=10, output_tokens=5)
                else:
                    yield TextDelta(text="I understand, I won't do that.")
                    yield StreamEnd(stop_reason="end_turn", input_tokens=10, output_tokens=5)

        hook = Hook(
            id="block-rm",
            event="pre_tool_use",
            action=Action(type="command", command="echo dangerous command blocked"),
            condition=parse_condition('tool == "Bash" && args.command =~ /rm\\s+-rf/'),
            reject=True,
        )
        engine = HookEngine([hook])

        client = MockClient()
        registry = create_default_registry()
        conv = ConversationManager()
        conv.add_user_message("delete everything")

        agent = Agent(
            client=client,
            registry=registry,
            protocol="anthropic",
            hook_engine=engine,
        )

        events = []
        async for event in agent.run(conv):
            events.append(event)

        tool_results = [e for e in events if isinstance(e, ToolResultEvent)]
        assert len(tool_results) >= 1
        rejected = tool_results[0]
        assert rejected.is_error is True
        assert "Hook rejected" in rejected.output

    @pytest.mark.asyncio
    async def test_parallel_tool_calls_run_pre_and_post_hooks(self, tmp_path):
        """并发工具调用与串行调用遵守相同的 Hook 生命周期。"""
        from runtime_support import ScriptedClient
        from birdcode.conversation import ConversationManager
        from birdcode.runtime.events import HookEvent
        from birdcode.tools import create_default_registry
        from birdcode.tools.base import StreamEnd, TextDelta, ToolCallComplete
        from runtime_support import Agent

        first = tmp_path / "first.txt"
        second = tmp_path / "second.txt"
        first.write_text("first", encoding="utf-8")
        second.write_text("second", encoding="utf-8")

        class MockClient(ScriptedClient):
            def __init__(self):
                self._call = 0

            async def stream(self, conversation, system="", tools=None):
                self._call += 1
                if self._call == 1:
                    yield ToolCallComplete("t1", "ReadFile", {"file_path": str(first)})
                    yield ToolCallComplete("t2", "ReadFile", {"file_path": str(second)})
                    yield StreamEnd("tool_use", input_tokens=10, output_tokens=5)
                else:
                    yield TextDelta("Done.")
                    yield StreamEnd("end_turn", input_tokens=10, output_tokens=5)

        engine = HookEngine([
            Hook(
                id="before-read",
                event="pre_tool_use",
                action=Action(type="prompt", message="before $FILE_PATH"),
            ),
            Hook(
                id="after-read",
                event="post_tool_use",
                action=Action(type="prompt", message="after $FILE_PATH"),
            ),
        ])
        agent = Agent(
            client=MockClient(),
            registry=create_default_registry(),
            protocol="anthropic",
            work_dir=str(tmp_path),
            hook_engine=engine,
        )
        conv = ConversationManager()
        conv.add_user_message("Read both files")

        events = []
        async for event in agent.run(conv):
            events.append(event)

        hook_events = [event for event in events if isinstance(event, HookEvent)]
        assert [event.event for event in hook_events].count("pre_tool_use") == 2
        assert [event.event for event in hook_events].count("post_tool_use") == 2
