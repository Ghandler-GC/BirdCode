"""`-p --events-jsonl`: per-model-call usage, tool calls and run totals as JSON lines."""

from __future__ import annotations

import json
import stat
import sys
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import BaseModel

from birdcode.conversation import ConversationManager
from birdcode.langgraph_runtime.agent import (
    LangChainRuntimeAgent,
    noninteractive_permission_response,
)
from birdcode.permissions import Decision, PermissionMode
from birdcode.runtime.event_log import JsonlEventWriter
from birdcode.runtime.events import (
    ModelUsageEvent,
    PermissionRequest,
    PermissionResponse,
    ToolResultEvent,
    ToolUseEvent,
)
from birdcode.tools import ToolRegistry
from birdcode.tools.base import Tool, ToolResult


class _Params(BaseModel):
    value: int


class _Tool(Tool):
    name = "Write"
    description = "write"
    params_model = _Params
    category = "write"

    async def execute(self, params: _Params) -> ToolResult:
        return ToolResult(f"wrote:{params.value}")


class _Checker:
    def __init__(self, effect: str, mode: str = "default") -> None:
        self.effect = effect
        self.mode = mode
        self.plan_file_path = ""

    def check(self, tool: Tool, arguments: dict[str, Any]) -> Decision:
        del tool, arguments
        return Decision(self.effect, "scripted")


def _usage(total_input: int, output: int, cache_read: int) -> dict[str, Any]:
    return {
        "input_tokens": total_input,
        "output_tokens": output,
        "total_tokens": total_input + output,
        "input_token_details": {"cache_read": cache_read},
    }


class _UsageModel:
    """Two model calls: one tool call, then a final answer, each with usage."""

    def __init__(self) -> None:
        self.invocations = 0

    def bind(self, **kwargs):
        del kwargs
        return self

    def bind_tools(self, tools, **kwargs):
        del tools, kwargs
        return self

    async def ainvoke(self, messages, **kwargs):
        del messages, kwargs
        self.invocations += 1
        if self.invocations == 1:
            return AIMessage(
                content="",
                tool_calls=[{"id": "call-1", "name": "Write", "args": {"value": 2}}],
                usage_metadata=_usage(1000, 20, 800),
            )
        return AIMessage(content="finished", usage_metadata=_usage(1200, 5, 1100))


def _runtime(checker: _Checker, session_id: str) -> LangChainRuntimeAgent:
    registry = ToolRegistry()
    registry.register(_Tool())
    return LangChainRuntimeAgent(
        model=_UsageModel(),
        registry=registry,
        protocol="openai",
        permission_checker=checker,  # type: ignore[arg-type]
        checkpointer=InMemorySaver(),
        session_id=session_id,
    )


@pytest.mark.asyncio
async def test_runtime_emits_usage_with_cache_reads_for_each_model_call() -> None:
    runtime = _runtime(_Checker("allow"), "usage-per-call")
    conversation = ConversationManager()
    conversation.add_user_message("write")

    events = [event async for event in runtime.run(conversation)]

    # input_tokens excludes cached tokens, matching the rest of BirdCode.
    usage = [event for event in events if isinstance(event, ModelUsageEvent)]
    assert [
        (e.input_tokens, e.output_tokens, e.cache_read, e.cache_creation) for e in usage
    ] == [(200, 20, 800, 0), (100, 5, 1100, 0)]
    # Each call also carries its measured wall time.
    assert all(isinstance(e.duration_ms, int) and e.duration_ms >= 0 for e in usage)


@pytest.mark.asyncio
async def test_run_to_completion_forwards_every_event_to_the_sink() -> None:
    runtime = _runtime(_Checker("ask"), "sink-forwarding")
    seen: list[Any] = []

    result = await runtime.run_to_completion("write", event_sink=seen.append)

    assert isinstance(result, str)
    kinds = [type(event) for event in seen]
    assert PermissionRequest in kinds
    assert ModelUsageEvent in kinds
    # Default mode denies non-interactive approvals, so the tool never ran.
    results = [event for event in seen if isinstance(event, ToolResultEvent)]
    assert results and all("wrote:" not in event.output for event in results)


def test_noninteractive_permission_response_matches_mode() -> None:
    assert noninteractive_permission_response(PermissionMode.DONT_ASK) is PermissionResponse.ALLOW
    assert noninteractive_permission_response(PermissionMode.DEFAULT) is PermissionResponse.DENY
    assert noninteractive_permission_response(PermissionMode.PLAN) is PermissionResponse.DENY


def _read_lines(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_writer_records_calls_tools_and_run_totals(tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    writer = JsonlEventWriter(path, permission_mode=PermissionMode.DONT_ASK)
    writer.start(model="deepseek-flash", provider="deepseek", workspace=str(tmp_path),
                 sandbox_backend="bubblewrap", sandbox_enforced=True)
    writer.write_event(ModelUsageEvent(input_tokens=200, output_tokens=20,
                                       cache_read=800, cache_creation=0))
    writer.write_event(ToolUseEvent("WriteFile", "call-1", {"path": "a.py", "content": "x" * 5000}))
    writer.write_event(PermissionRequest("req-1", "Bash", "run tests", {"command": "pytest"}))
    writer.write_event(ToolResultEvent("call-1", "WriteFile", "y" * 5000, False, 0.25))
    writer.write_event(ModelUsageEvent(input_tokens=100, output_tokens=5,
                                       cache_read=1100, cache_creation=0))
    writer.finish(status="ok")

    lines = _read_lines(path)
    assert [line["type"] for line in lines] == [
        "run_start", "model_call", "tool_call", "permission_request",
        "tool_result", "model_call", "run_end",
    ]
    assert [line["seq"] for line in lines] == list(range(len(lines)))
    assert all("ts" in line and "t_ms" in line for line in lines)

    start = lines[0]
    assert start["model"] == "deepseek-flash"
    assert start["permission_mode"] == "dontAsk"

    first_call = lines[1]
    assert first_call["index"] == 1
    assert first_call["prompt_tokens"] == 1000
    assert first_call["cache_hit_rate"] == pytest.approx(0.8)

    tool_call = lines[2]
    assert tool_call["arguments"]["path"] == "a.py"
    assert len(tool_call["arguments"]["content"]) < 5000
    assert lines[3]["auto_response"] == "allow"

    tool_result = lines[4]
    assert tool_result["output_chars"] == 5000
    assert tool_result["output_truncated"] is True
    assert len(tool_result["output"]) < 5000

    end = lines[-1]
    assert end["status"] == "ok"
    assert end["model_calls"] == 2
    assert end["tool_calls"] == 1
    assert end["tool_errors"] == 0
    assert end["usage"] == {
        "input_tokens": 300,
        "cache_read_tokens": 1900,
        "cache_creation_tokens": 0,
        "output_tokens": 25,
        "prompt_tokens": 2200,
    }
    assert end["cache_hit_rate"] == pytest.approx(1900 / 2200)


def test_writer_creates_private_file_and_never_overwrites(tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    writer = JsonlEventWriter(path, permission_mode=PermissionMode.DEFAULT)
    writer.finish(status="error", error="boom")

    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert _read_lines(path)[-1]["error"] == "boom"
    with pytest.raises(FileExistsError):
        JsonlEventWriter(path, permission_mode=PermissionMode.DEFAULT)


def _write_user_config(home: Path, split_config) -> None:
    user_config = home / ".birdcode" / "config.yaml"
    user_config.parent.mkdir(parents=True)
    split_config(
        user_config,
        "providers:\n"
        "  - name: test\n"
        "    protocol: openai\n"
        "    base_url: http://localhost\n"
        "    model: test-model\n"
        "    api_key: test-key\n",
        encoding="utf-8",
    )


def test_cli_accepts_events_jsonl_without_prompt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys, *, split_config
) -> None:
    # Interactive sessions can write a trace too; the flag is no longer -p only.
    import birdcode.__main__ as entrypoint

    home = tmp_path / "home"
    _write_user_config(home, split_config)
    monkeypatch.setenv("HOME", str(home))
    # A relative trace path must resolve inside the test directory.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        sys, "argv", ["birdcode", "-C", str(tmp_path), "--events-jsonl", "run.jsonl"]
    )

    def no_sandbox(*args, **kwargs):
        # Stop the launch at the sandbox on every machine. Where a sandbox
        # works, the launch would otherwise reach the interactive terminal
        # and wait for input forever.
        from birdcode.sandbox import SandboxUnavailableError

        raise SandboxUnavailableError("no sandbox in this test")

    monkeypatch.setattr(entrypoint, "_initialize_sandbox", no_sandbox)

    with pytest.raises(SystemExit) as exited:
        entrypoint.main()

    # The launch stops later, at the sandbox, not at argument parsing.
    err = capsys.readouterr().err
    assert exited.value.code == 1
    assert "no sandbox in this test" in err
    assert "requires -p" not in err


def test_cli_writes_events_relative_to_launch_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, split_config
) -> None:
    import birdcode.__main__ as entrypoint

    home = tmp_path / "home"
    _write_user_config(home, split_config)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    launch_dir = tmp_path / "launch"
    launch_dir.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.chdir(launch_dir)
    monkeypatch.setattr(
        sys,
        "argv",
        ["birdcode", "-C", str(workspace), "--allow-no-sandbox",
         "--events-jsonl", "out/run.jsonl", "-p", "hello"],
    )
    (launch_dir / "out").mkdir()

    async def _fake_run_to_completion(self, task, conversation=None,
                                      event_callback=None, event_sink=None):
        del task, conversation, event_callback, event_sink
        # The -p log is written through the Agent's own trace.
        assert self.trace is not None
        self.trace.emit(ModelUsageEvent(input_tokens=10, output_tokens=2,
                                        cache_read=90, cache_creation=0))
        return "done"

    monkeypatch.setattr(LangChainRuntimeAgent, "run_to_completion", _fake_run_to_completion)

    entrypoint.main()

    lines = _read_lines(launch_dir / "out" / "run.jsonl")
    assert [line["type"] for line in lines] == [
        "run_start", "agent_start", "model_call", "run_end"
    ]
    assert lines[0]["model"] == "test-model"
    assert lines[0]["workspace"] == str(workspace.resolve())
    assert lines[-1]["status"] == "ok"
    assert lines[-1]["cache_hit_rate"] == pytest.approx(0.9)
