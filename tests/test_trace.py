"""Local execution trace: hierarchy, BirdCode events, interactive logs and viewer."""

from __future__ import annotations

import json
import os
import stat
import time
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import BaseModel

from birdcode.conversation import ConversationManager, Message
from birdcode.langgraph_runtime.agent import LangChainRuntimeAgent
from birdcode.permissions import Decision, PermissionMode
from birdcode.runtime.event_log import JsonlEventWriter
from birdcode.runtime.events import (
    CompactNotification,
    ModelUsageEvent,
    PermissionDecisionEvent,
    PermissionRequest,
    PermissionResponse,
    PermissionResponseEvent,
    ToolResultEvent,
    ToolUseEvent,
)
from birdcode.runtime.trace import (
    AgentTrace,
    cleanup_traces,
    current_tool_call_id,
    open_launch_trace,
)
from birdcode.tools import ToolRegistry
from birdcode.tools.base import Tool, ToolResult


def _records(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _writer(tmp_path: Path) -> tuple[JsonlEventWriter, Path]:
    path = tmp_path / "events.jsonl"
    writer = JsonlEventWriter(path, permission_mode="default")
    writer.start(
        model="m", provider="p", workspace=str(tmp_path),
        sandbox_backend="none", sandbox_enforced=False,
    )
    return writer, path


# ---------------------------------------------------------------------------
# Writer and AgentTrace
# ---------------------------------------------------------------------------


def test_records_carry_agent_and_run_end_counts_every_agent(tmp_path):
    writer, path = _writer(tmp_path)
    root = AgentTrace.root(writer, "main")
    token = current_tool_call_id.set("agent-call-1")
    try:
        child = root.child("sub", "Explore")
    finally:
        current_tool_call_id.reset(token)

    root.emit(ModelUsageEvent(100, 10, duration_ms=1200))
    child.emit(ModelUsageEvent(40, 4, cache_read=5, duration_ms=300))
    child.emit(ToolUseEvent("Grep", "t1", {"pattern": "x"}))
    writer.finish(status="ok")

    records = _records(path)
    starts = [r for r in records if r["type"] == "agent_start"]
    assert starts == [
        {**starts[0], "agent_id": "main", "parent_agent_id": None, "agent_type": "main"},
        {
            **starts[1],
            "agent_id": "sub",
            "parent_agent_id": "main",
            "agent_type": "Explore",
            "parent_tool_id": "agent-call-1",
        },
    ]
    calls = [r for r in records if r["type"] == "model_call"]
    assert [(c["agent_id"], c["duration_ms"]) for c in calls] == [("main", 1200), ("sub", 300)]
    tool_call = next(r for r in records if r["type"] == "tool_call")
    assert tool_call["agent_id"] == "sub"
    end = records[-1]
    assert end["type"] == "run_end"
    assert end["model_calls"] == 2
    assert end["usage"]["input_tokens"] == 140
    assert end["usage_by_agent"]["sub"]["input_tokens"] == 40
    assert end["usage_by_agent"]["sub"]["model_calls"] == 1
    assert end["usage_by_agent"]["main"]["output_tokens"] == 10


def test_birdcode_specific_events_are_recorded(tmp_path):
    writer, path = _writer(tmp_path)
    trace = AgentTrace.root(writer, "main")
    trace.emit(PermissionDecisionEvent("t1", "Bash", "deny", "path outside workspace", "check"))
    trace.emit(PermissionResponseEvent("req-1", "WriteFile", "allow_session"))
    trace.emit(
        CompactNotification(
            160_000, "上下文已压缩", None,
            after_tokens=32_000, trigger="manual", transcript_path="/x/compact-1.md",
        )
    )
    request = trace.request_start(session_id="s1", prompt="修复 bug " + "x" * 1000)
    trace.request_end(request, status="error")
    writer.finish(status="ok")

    by_type = {r["type"]: r for r in _records(path)}
    assert by_type["permission_decision"] | {} == {
        **by_type["permission_decision"],
        "tool_id": "t1", "tool_name": "Bash", "effect": "deny",
        "reason": "path outside workspace", "stage": "check", "agent_id": "main",
    }
    assert by_type["permission_response"]["response"] == "allow_session"
    assert by_type["compaction"]["after_tokens"] == 32_000
    assert by_type["compaction"]["trigger"] == "manual"
    assert by_type["compaction"]["transcript_path"] == "/x/compact-1.md"
    assert by_type["request_start"]["session_id"] == "s1"
    assert len(by_type["request_start"]["prompt"]) < 400
    assert by_type["request_end"]["status"] == "error"
    assert by_type["request_end"]["request"] == by_type["request_start"]["request"]
    assert "duration_ms" in by_type["request_end"]


def test_child_of_untraced_parent_is_not_traced():
    assert AgentTrace.for_child(None, "child", "Explore") is None
    assert AgentTrace.for_child(object(), "child", "Explore") is None


# ---------------------------------------------------------------------------
# Runtime integration
# ---------------------------------------------------------------------------


class _Params(BaseModel):
    pattern: str


class _Grep(Tool):
    name = "Grep"
    description = "grep"
    params_model = _Params
    category = "read"

    def __init__(self) -> None:
        self.seen_call_ids: list[str] = []

    async def execute(self, params: _Params) -> ToolResult:
        self.seen_call_ids.append(current_tool_call_id.get())
        return ToolResult(f"match: {params.pattern}")


class _Model:
    def __init__(self) -> None:
        self.invocations = 0

    def bind(self, **kwargs):
        return self

    def bind_tools(self, tools, **kwargs):
        return self

    async def ainvoke(self, messages, **kwargs):
        if any("生成结构化摘要" in str(m.content) for m in messages):
            return AIMessage(
                content="<summary>S</summary>", response_metadata={"stop_reason": "end_turn"}
            )
        self.invocations += 1
        if self.invocations == 1:
            return AIMessage(
                content="",
                tool_calls=[{"id": "g1", "name": "Grep", "args": {"pattern": "foo"}}],
                usage_metadata={"input_tokens": 9_000, "output_tokens": 10, "total_tokens": 9_010},
            )
        return AIMessage(
            content="done",
            usage_metadata={"input_tokens": 100, "output_tokens": 5, "total_tokens": 105},
        )


class _Checker:
    mode = PermissionMode.DEFAULT
    plan_file_path = ""

    def __init__(self, effect: str) -> None:
        self.effect = effect

    def check(self, tool, arguments):
        return Decision(self.effect, f"rule says {self.effect}")


def _runtime(tmp_path: Path, *, checker=None, context_window: int = 200_000):
    registry = ToolRegistry()
    grep = _Grep()
    registry.register(grep)
    runtime = LangChainRuntimeAgent(
        model=_Model(),
        registry=registry,
        protocol="anthropic",
        checkpointer=InMemorySaver(),
        session_id="trace-session",
        work_dir=str(tmp_path),
        permission_checker=checker,
        context_window=context_window,
    )
    return runtime, grep


async def _drive(runtime, conversation, response=PermissionResponse.ALLOW):
    async for event in runtime.run(conversation):
        if isinstance(event, PermissionRequest):
            runtime.submit_interrupt_response(event.request_id, response)


@pytest.mark.asyncio
async def test_runtime_run_writes_request_model_tool_and_permission_events(tmp_path):
    writer, path = _writer(tmp_path)
    runtime, grep = _runtime(tmp_path, checker=_Checker("allow"))
    runtime.trace = AgentTrace.root(writer, runtime.agent_id)
    conversation = ConversationManager()
    conversation.add_user_message("find foo")

    await _drive(runtime, conversation)
    writer.finish(status="ok")

    records = [r for r in _records(path) if r.get("agent_id") == runtime.agent_id]
    types = [r["type"] for r in records]
    assert types[:2] == ["agent_start", "request_start"]
    assert types[-1] == "request_end"
    assert records[-1]["status"] == "ok"
    decision = next(r for r in records if r["type"] == "permission_decision")
    assert (decision["tool_id"], decision["effect"], decision["stage"]) == ("g1", "allow", "check")
    assert types.index("permission_decision") < types.index("tool_result")
    calls = [r for r in records if r["type"] == "model_call"]
    assert len(calls) == 2 and all(isinstance(c["duration_ms"], int) for c in calls)
    assert grep.seen_call_ids == ["g1"]


@pytest.mark.asyncio
async def test_runtime_records_denied_call_and_user_answer(tmp_path):
    for effect, expected in (("deny", None), ("ask", "deny")):
        workspace = tmp_path / effect
        workspace.mkdir()
        writer, path = _writer(workspace)
        runtime, _ = _runtime(workspace, checker=_Checker(effect))
        runtime.trace = AgentTrace.root(writer, runtime.agent_id)
        conversation = ConversationManager()
        conversation.add_user_message("find foo")

        await _drive(runtime, conversation, response=PermissionResponse.DENY)
        writer.finish(status="ok")

        records = _records(path)
        decision = next(r for r in records if r["type"] == "permission_decision")
        assert decision["effect"] == effect
        assert decision["reason"] == f"rule says {effect}"
        responses = [r for r in records if r["type"] == "permission_response"]
        if expected is None:
            assert responses == []
        else:
            assert [(r["tool_name"], r["response"]) for r in responses] == [("Grep", expected)]


@pytest.mark.asyncio
async def test_runtime_compaction_records_after_tokens_and_trigger(tmp_path):
    writer, path = _writer(tmp_path)
    runtime, _ = _runtime(tmp_path, context_window=40_000)
    runtime.trace = AgentTrace.root(writer, runtime.agent_id)
    conversation = ConversationManager()
    for index in range(8):
        conversation.history += [
            Message(role="user", content=f"OLD_{index}_" + "u" * 1_000),
            Message(role="assistant", content="a" * 1_000),
        ]
    conversation.add_user_message("find foo")

    await _drive(runtime, conversation)
    for index in range(8):
        conversation.history += [
            Message(role="user", content=f"MORE_{index}_" + "u" * 1_000),
            Message(role="assistant", content="a" * 1_000),
        ]
    await runtime.manual_compact(conversation)
    writer.finish(status="ok")

    compactions = [r for r in _records(path) if r["type"] == "compaction"]
    assert [c["trigger"] for c in compactions] == ["auto", "manual"]
    for record in compactions:
        assert 0 < record["after_tokens"] < record["before_tokens"]
        assert record["transcript_path"].endswith(".md")
        assert record["agent_id"] == runtime.agent_id


@pytest.mark.asyncio
async def test_child_runtime_events_are_attributed_to_the_child(tmp_path):
    writer, path = _writer(tmp_path)
    root = AgentTrace.root(writer, "main")
    runtime, _ = _runtime(tmp_path)
    runtime.trace = root.child(runtime.agent_id, "Explore")

    result = await runtime.run_to_completion("find foo")
    writer.finish(status="ok")

    assert result == "done"
    records = _records(path)
    tool_calls = [r for r in records if r["type"] == "tool_call"]
    assert [r["agent_id"] for r in tool_calls] == [runtime.agent_id]
    assert records[-1]["usage_by_agent"][runtime.agent_id]["model_calls"] == 2


@pytest.mark.asyncio
async def test_untraced_runtime_writes_nothing(tmp_path):
    runtime, _ = _runtime(tmp_path)
    assert runtime.trace is None
    assert await runtime.run_to_completion("find foo") == "done"
    assert not (tmp_path / ".birdcode" / "traces").exists()


@pytest.mark.asyncio
async def test_agent_tool_attaches_child_trace_with_parent_tool_call(tmp_path):
    from test_subagent import _make_scope_agent_tool, _ScopeRecordingFileWorker

    from birdcode.tools.agent_tool import AgentToolParams
    from birdcode.tools.base import ToolExecutionContext

    writer, path = _writer(tmp_path)
    tool, parent, _ = _make_scope_agent_tool(
        tmp_path, _ScopeRecordingFileWorker(), enable_fork=False
    )
    parent.trace = AgentTrace.root(writer, "parent")
    captured: dict[str, Any] = {}

    async def capture_run(child, prompt, conversation=None):
        captured["trace"] = child.trace
        return "done"

    token = current_tool_call_id.set("agent-call-7")
    try:
        with patch(
            "birdcode.langgraph_runtime.agent.LangChainRuntimeAgent.run_to_completion",
            new=capture_run,
        ):
            result = await tool.execute_authorized(
                AgentToolParams(prompt="look", description="look", subagent_type="Explore"),
                ToolExecutionContext(working_directory=str(tmp_path)),
            )
    finally:
        current_tool_call_id.reset(token)
    writer.finish(status="ok")

    assert result.is_error is False
    assert captured["trace"].parent_agent_id == "parent"
    start = [r for r in _records(path) if r["type"] == "agent_start"][-1]
    assert (start["agent_type"], start["parent_tool_id"]) == ("Explore", "agent-call-7")


@pytest.mark.asyncio
async def test_agent_tool_with_untraced_mock_parent_keeps_child_untraced(tmp_path):
    from test_subagent import _make_scope_agent_tool, _ScopeRecordingFileWorker

    from birdcode.tools.agent_tool import AgentToolParams
    from birdcode.tools.base import ToolExecutionContext

    tool, _parent, _ = _make_scope_agent_tool(
        tmp_path, _ScopeRecordingFileWorker(), enable_fork=False
    )
    captured: dict[str, Any] = {}

    async def capture_run(child, prompt, conversation=None):
        captured["trace"] = child.trace
        return "done"

    with patch(
        "birdcode.langgraph_runtime.agent.LangChainRuntimeAgent.run_to_completion",
        new=capture_run,
    ):
        await tool.execute_authorized(
            AgentToolParams(prompt="look", description="look", subagent_type="Explore"),
            ToolExecutionContext(working_directory=str(tmp_path)),
        )

    assert captured["trace"] is None


# ---------------------------------------------------------------------------
# Interactive logs, retention and configuration
# ---------------------------------------------------------------------------


def test_launch_trace_is_off_by_default(tmp_path):
    assert open_launch_trace(
        str(tmp_path), enabled=False, explicit_path=None,
        session_id="s1", permission_mode="default",
    ) is None
    assert not (tmp_path / ".birdcode" / "traces").exists()


def test_enabled_launch_trace_writes_private_file_under_traces(tmp_path):
    opened = open_launch_trace(
        str(tmp_path), enabled=True, explicit_path=None,
        session_id="s1", permission_mode="default",
    )
    assert opened is not None
    writer, path = opened
    writer.finish(status="ok")

    assert path.parent == (tmp_path / ".birdcode" / "traces").resolve()
    assert path.name.endswith("-s1.jsonl")
    if os.name != "nt":
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert _records(path)[-1]["type"] == "run_end"


def test_explicit_path_wins_without_config(tmp_path):
    target = tmp_path / "out.jsonl"
    opened = open_launch_trace(
        str(tmp_path), enabled=False, explicit_path=target,
        session_id="s1", permission_mode="default",
    )
    assert opened is not None and opened[1] == target
    opened[0].finish(status="ok")


def test_cleanup_removes_only_expired_trace_files(tmp_path):
    directory = tmp_path / ".birdcode" / "traces"
    directory.mkdir(parents=True)
    old = directory / "old.jsonl"
    new = directory / "new.jsonl"
    other = directory / "notes.txt"
    for path in (old, new, other):
        path.write_text("{}\n", encoding="utf-8")
    past = time.time() - 10 * 86_400
    os.utime(old, (past, past))
    os.utime(other, (past, past))
    outside = tmp_path / "outside.jsonl"
    outside.write_text("{}\n", encoding="utf-8")
    os.utime(outside, (past, past))
    link = directory / "link.jsonl"
    if os.name != "nt":
        link.symlink_to(outside)

    removed = cleanup_traces(str(tmp_path), retention_days=7)

    assert removed == 1
    assert not old.exists()
    assert new.exists() and other.exists() and outside.exists()


def test_trace_config_is_user_only_and_validated():
    from birdcode.validator import ConfigError, validate_config_structure

    cleaned = validate_config_structure({"trace": {"enabled": True, "retention_days": 3}})
    assert cleaned["trace"] == {"enabled": True, "retention_days": 3}
    assert validate_config_structure({})["trace"] == {"enabled": False, "retention_days": 7}
    with pytest.raises(ConfigError, match="trace"):
        validate_config_structure({"trace": {"enabled": True}}, project_layer=True)
    for bad in ({"enabled": "yes"}, {"retention_days": 0}, {"unknown": 1}, "on"):
        with pytest.raises(ConfigError, match="trace"):
            validate_config_structure({"trace": bad})


def test_events_jsonl_no_longer_requires_prompt_mode(tmp_path):
    from birdcode.__main__ import _build_parser, _events_jsonl_path

    args = _build_parser().parse_args(["--events-jsonl", str(tmp_path / "e.jsonl")])
    assert _events_jsonl_path(args) == (tmp_path / "e.jsonl").absolute()
    assert _events_jsonl_path(_build_parser().parse_args([])) is None


def test_search_tools_skip_trace_logs(tmp_path):
    from birdcode.tools.file_search import _is_birdcode_state

    assert _is_birdcode_state(tmp_path / ".birdcode", "traces", True)


# ---------------------------------------------------------------------------
# Viewer and evaluation compatibility
# ---------------------------------------------------------------------------


def _sample_log(tmp_path: Path) -> Path:
    writer, path = _writer(tmp_path)
    root = AgentTrace.root(writer, "main")
    request = root.request_start(session_id="s1", prompt="修复登录 bug")
    root.emit(ModelUsageEvent(8_000, 100, duration_ms=3_200))
    root.emit(ToolUseEvent("Grep", "g1", {"pattern": "login"}))
    root.emit(PermissionDecisionEvent("g1", "Grep", "allow", "read-only tool", "check"))
    root.emit(ToolResultEvent("g1", "Grep", "SECRET_OUTPUT", False, 0.2))
    root.emit(ToolUseEvent("Agent", "a1", {"subagent_type": "Explore"}))
    token = current_tool_call_id.set("a1")
    child = root.child("sub", "Explore")
    current_tool_call_id.reset(token)
    child_request = child.request_start(session_id="", prompt="look")
    child.emit(ToolUseEvent("ReadFile", "r1", {"file_path": "app.py"}))
    child.emit(ToolResultEvent("r1", "ReadFile", "contents", False, 0.1))
    child.request_end(child_request, status="ok")
    root.emit(ToolResultEvent("a1", "Agent", "done", False, 1.5))
    root.emit(CompactNotification(160_000, "上下文已压缩", None, after_tokens=32_000))
    root.request_end(request, status="ok")
    writer.finish(status="ok")
    return path


def test_viewer_renders_nested_tree(tmp_path):
    from birdcode.trace_view import render_trace

    path = _sample_log(tmp_path)
    text = render_trace(path.read_text(encoding="utf-8").splitlines())

    assert "修复登录 bug" in text
    assert "模型调用" in text and "3.2s" in text
    assert "Grep" in text and "权限：放行" in text
    assert "SECRET_OUTPUT" not in text
    lines = text.splitlines()
    agent_line = next(i for i, line in enumerate(lines) if "Agent" in line and "Explore" in line)
    read_line = next(i for i, line in enumerate(lines) if "ReadFile" in line)
    indent = lambda line: len(line) - len(line.lstrip(" │├└─"))  # noqa: E731
    assert read_line > agent_line
    assert indent(lines[read_line]) > indent(lines[agent_line])
    assert "压缩" in text and "160.0k" in text and "32.0k" in text

    full = render_trace(path.read_text(encoding="utf-8").splitlines(), full=True)
    assert "SECRET_OUTPUT" in full


def test_viewer_skips_damaged_lines(tmp_path):
    from birdcode.trace_view import render_trace

    path = _sample_log(tmp_path)
    lines = path.read_text(encoding="utf-8").splitlines()
    lines.insert(3, "{not json")
    lines.append('{"type": "model_call"')

    text = render_trace(lines)

    assert "跳过 2 行" in text
    assert "Grep" in text


def test_eval_parsers_accept_new_log(tmp_path):
    from evals.coding.benchmark import event_metrics
    from evals.security.e2e_eval import parse_events

    path = _sample_log(tmp_path)

    metrics = event_metrics(path)
    assert metrics["tool_calls"] == 3
    assert metrics["usage_scope"] == "all_agents"
    info = parse_events(path)
    assert [call["tool"] for call in info["tool_calls"]] == ["Grep", "Agent", "ReadFile"]
    assert info["status"] == "ok"


def test_interactive_trace_does_not_invent_an_automatic_answer(tmp_path):
    from evals.security.e2e_eval import parse_events

    opened = open_launch_trace(
        str(tmp_path), enabled=True, explicit_path=None,
        session_id="s1", permission_mode="dontAsk",
    )
    assert opened is not None
    writer, path = opened
    writer.start(
        model="m", provider="p", workspace=str(tmp_path),
        sandbox_backend="none", sandbox_enforced=False,
    )
    trace = AgentTrace.root(writer, "main")
    trace.emit(PermissionRequest("req-1", "Bash", "run rm", {}))
    trace.emit(PermissionResponseEvent("req-1", "Bash", "allow"))
    writer.finish(status="ok")

    request = next(r for r in _records(path) if r["type"] == "permission_request")
    assert "auto_response" not in request
    assert parse_events(path)["permission_requests"] == [{"tool": "Bash", "auto_response": None}]


@pytest.mark.asyncio
async def test_runtime_records_a_rewind(tmp_path):
    writer, path = _writer(tmp_path)
    runtime, _ = _runtime(tmp_path, checker=_Checker("allow"))
    runtime.trace = AgentTrace.root(writer, runtime.agent_id)
    conversation = ConversationManager()
    conversation.add_user_message("find foo")
    await _drive(runtime, conversation)
    dropped = len(conversation.history)

    await runtime.rewind_conversation(conversation, 0)
    writer.finish(status="ok")

    rewinds = [r for r in _records(path) if r["type"] == "rewind"]
    assert rewinds == [
        {**rewinds[0], "agent_id": runtime.agent_id, "dropped_messages": dropped}
    ]
    assert dropped > 0
    await runtime.close()


def test_viewer_shows_a_rewind(tmp_path):
    from birdcode.trace_view import render_trace

    writer, path = _writer(tmp_path)
    root = AgentTrace.root(writer, "main")
    root.rewind(dropped_messages=3)
    writer.finish(status="ok")

    assert "回退：撤销 3 条消息" in render_trace(path.read_text(encoding="utf-8").splitlines())


def test_trace_analysis_reads_a_real_log(tmp_path):
    from birdcode.trace_analysis import check_trace, load_trace

    path = _sample_log(tmp_path)

    trace = load_trace(path.read_text(encoding="utf-8").splitlines())

    assert trace.workspace == str(tmp_path)
    main = next(r for r in trace.requests if r.agent_type == "main")
    child = next(r for r in trace.requests if r.agent_type == "Explore")
    assert main.status == "ok" and main.model_calls == 1
    assert [s.name for s in main.steps] == ["Grep", "Agent"]
    assert [s.name for s in child.steps] == ["ReadFile"]
    assert check_trace(trace) == []
