"""The system prompt must stay byte-identical between model calls of one run.

Providers such as DeepSeek, OpenAI and Anthropic only reuse cached prompt
tokens for an identical prefix.  The system message is the start of every
request, so anything in it that changes per call (for example a clock with
seconds) makes the tool schemas and the whole conversation history after it
miss the cache on every call.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage, SystemMessage
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import BaseModel

import birdcode.prompts as prompts
from birdcode.conversation import ConversationManager
from birdcode.langgraph_runtime.agent import LangChainRuntimeAgent
from birdcode.permissions import Decision
from birdcode.prompts import build_environment_context, build_system_prompt
from birdcode.tools import ToolRegistry
from birdcode.tools.base import Tool, ToolResult


class _TickingClock(datetime):
    """``datetime`` whose ``now()`` moves forward one second per call, same day."""

    _current = datetime(2026, 11, 3, 10, 0, 0)

    @classmethod
    def now(cls, tz=None):  # noqa: ANN001, ANN206 - mirrors datetime.now
        del tz
        value = cls._current
        cls._current = value + timedelta(seconds=1)
        return value


@pytest.fixture
def ticking_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    _TickingClock._current = datetime(2026, 11, 3, 10, 0, 0)
    monkeypatch.setattr(prompts, "datetime", _TickingClock)


class _Params(BaseModel):
    value: int


class _ReadTool(Tool):
    name = "Read"
    description = "read"
    params_model = _Params
    category = "read"

    async def execute(self, params: _Params) -> ToolResult:
        return ToolResult(f"read:{params.value}")


class _AllowAll:
    mode = "default"
    plan_file_path = ""

    def check(self, tool: Tool, arguments: dict[str, Any]) -> Decision:
        del tool, arguments
        return Decision("allow", "test")


class _RecordingModel:
    """First call requests a tool, second call answers; records each request."""

    def __init__(self) -> None:
        self.requests: list[list[Any]] = []

    def bind(self, **kwargs):
        del kwargs
        return self

    def bind_tools(self, tools, **kwargs):
        del tools, kwargs
        return self

    async def ainvoke(self, messages, **kwargs):
        del kwargs
        self.requests.append(list(messages))
        if len(self.requests) == 1:
            return AIMessage(
                content="",
                tool_calls=[{"id": "call-1", "name": "Read", "args": {"value": 1}}],
            )
        return AIMessage(content="done")


def _system_text(request: list[Any]) -> str:
    systems = [message for message in request if isinstance(message, SystemMessage)]
    assert len(systems) == 1
    return str(systems[0].content)


def test_environment_context_does_not_change_within_a_day(ticking_clock: None) -> None:
    first = build_environment_context("/work")
    second = build_environment_context("/work")

    assert first == second
    assert "/work" in first


def test_system_prompt_does_not_change_within_a_day(ticking_clock: None) -> None:
    first = build_system_prompt(work_dir="/work")

    assert build_system_prompt(work_dir="/work") == first
    assert "Date: 2026-11-03" in first


@pytest.mark.asyncio
async def test_consecutive_model_calls_send_identical_system_prompt(
    ticking_clock: None,
) -> None:
    registry = ToolRegistry()
    registry.register(_ReadTool())
    model = _RecordingModel()
    runtime = LangChainRuntimeAgent(
        model=model,
        registry=registry,
        protocol="openai",
        permission_checker=_AllowAll(),  # type: ignore[arg-type]
        checkpointer=InMemorySaver(),
        session_id="prompt-cache-stability",
    )
    conversation = ConversationManager()
    conversation.add_user_message("read")

    [event async for event in runtime.run(conversation)]

    assert len(model.requests) == 2
    assert _system_text(model.requests[0]) == _system_text(model.requests[1])


# ---------------------------------------------------------------------------
# Long-term memory is a session snapshot
# ---------------------------------------------------------------------------
#
# The background memory pipeline may rewrite the summaries while a session
# runs.  If the system prompt re-read them on every model call, each write
# would invalidate the cached prefix of the whole conversation.  The prompt
# therefore keeps the memory read at session start; new memories take effect
# in the next session.


def _memory_runtime(tmp_path, monkeypatch: pytest.MonkeyPatch, **kwargs: Any):
    from birdcode.memory.store import MemoryStore

    home = tmp_path / "home"
    project = tmp_path / "project"
    home.mkdir()
    project.mkdir()
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    manager = MemoryStore(project)
    manager.write_consolidated("project", "## 项目知识\n- 初始记忆", "- 初始记忆")
    runtime = LangChainRuntimeAgent(
        model=_RecordingModel(),
        registry=ToolRegistry(),
        protocol="openai",
        work_dir=str(project),
        memory_manager=manager,
        checkpointer=InMemorySaver(),
        **kwargs,
    )
    return runtime, manager


def test_memory_written_during_session_does_not_change_system_prompt(
    tmp_path, monkeypatch: pytest.MonkeyPatch, ticking_clock: None
) -> None:
    runtime, manager = _memory_runtime(tmp_path, monkeypatch)
    first = runtime._system_prompt()
    assert "初始记忆" in first

    # The background pipeline consolidates while this session runs.
    manager.write_consolidated(
        "project", "## 项目知识\n- 初始记忆\n- 新整理的记忆", "- 初始记忆\n- 新整理的记忆"
    )

    assert runtime._system_prompt() == first


@pytest.mark.asyncio
async def test_new_session_reads_current_memory(
    tmp_path, monkeypatch: pytest.MonkeyPatch, ticking_clock: None
) -> None:
    runtime, manager = _memory_runtime(tmp_path, monkeypatch, session_id="old")
    runtime._system_prompt()
    manager.write_consolidated("project", "## 项目知识\n- 下个会话生效", "- 下个会话生效")

    await runtime.replace_session("new")

    prompt = runtime._system_prompt()
    assert "下个会话生效" in prompt
    assert "初始记忆" not in prompt


@pytest.mark.asyncio
async def test_memory_clear_command_removes_memory_from_current_prompt(
    tmp_path, monkeypatch: pytest.MonkeyPatch, ticking_clock: None
) -> None:
    from birdcode.commands.handlers.memory import handle_memory
    from birdcode.commands.registry import CommandContext

    runtime, manager = _memory_runtime(tmp_path, monkeypatch)
    assert "初始记忆" in runtime._system_prompt()

    class _UI:
        def add_system_message(self, text: str) -> None:
            del text

    await handle_memory(
        CommandContext(
            args="clear --yes",
            agent=runtime,
            conversation=None,
            session=None,
            session_manager=None,
            memory_manager=manager,
            ui=_UI(),  # type: ignore[arg-type]
            config={},
        )
    )

    assert "初始记忆" not in runtime._system_prompt()


# ---------------------------------------------------------------------------
# Plan mode is announced in the conversation, never in the system prompt
# ---------------------------------------------------------------------------


def _plan_runtime(tmp_path: Path) -> LangChainRuntimeAgent:
    from birdcode.permissions import PermissionMode

    checker = _AllowAll()
    checker.mode = PermissionMode.PLAN  # type: ignore[assignment]
    return LangChainRuntimeAgent(
        model=_RecordingModel(),
        registry=ToolRegistry(),
        protocol="openai",
        work_dir=str(tmp_path),
        permission_checker=checker,  # type: ignore[arg-type]
        checkpointer=InMemorySaver(),
        session_id="plan-cache",
    )


def _texts(messages: list[Any]) -> list[str]:
    return [str(message.content) for message in messages]


def test_entering_and_leaving_plan_mode_keeps_the_system_prompt(
    tmp_path, ticking_clock: None
) -> None:
    from birdcode.permissions import PermissionMode

    runtime = _plan_runtime(tmp_path)
    in_plan = runtime._system_prompt()
    assert "Plan mode is active" not in in_plan

    for loop_count in range(1, 31):
        runtime._loop_count = loop_count
        assert runtime._system_prompt() == in_plan, f"changed at loop {loop_count}"

    plan_path = runtime._get_plan_path()
    plan_path.parent.mkdir(parents=True, exist_ok=True)
    plan_path.write_text("# plan\n", encoding="utf-8")
    assert runtime._system_prompt() == in_plan

    runtime.permission_mode = PermissionMode.DEFAULT
    assert runtime._system_prompt() == in_plan


def test_plan_mode_changes_are_appended_once_each(tmp_path) -> None:
    from birdcode.permissions import PermissionMode

    runtime = _plan_runtime(tmp_path)

    entered = _texts(runtime._drain_model_notifications())
    assert len(entered) == 1
    assert "Plan mode is active" in entered[0]
    assert str(runtime._get_plan_path()) in entered[0]
    assert runtime._drain_model_notifications() == []

    runtime.permission_mode = PermissionMode.DEFAULT
    left = _texts(runtime._drain_model_notifications())
    assert len(left) == 1
    assert "Plan mode has ended" in left[0]
    assert runtime._drain_model_notifications() == []

    runtime.permission_mode = PermissionMode.PLAN
    again = _texts(runtime._drain_model_notifications())
    assert len(again) == 1
    assert "Plan mode is active" in again[0]


def test_default_mode_session_announces_nothing(tmp_path) -> None:
    from birdcode.permissions import PermissionMode

    runtime = _plan_runtime(tmp_path)
    runtime.permission_mode = PermissionMode.DEFAULT

    assert runtime._drain_model_notifications() == []


# ---------------------------------------------------------------------------
# Anthropic only caches prefixes marked with cache_control
# ---------------------------------------------------------------------------


def _recording_anthropic(base_url: str | None):
    from langchain_anthropic import ChatAnthropic
    from langchain_core.messages import AIMessageChunk
    from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult

    payloads: list[dict[str, Any]] = []

    class _RecordingAnthropic(ChatAnthropic):
        async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
            del run_manager
            payloads.append(self._get_request_payload(messages, stop=stop, **kwargs))
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content="done"))])

        async def _astream(self, messages, stop=None, run_manager=None, **kwargs):
            del run_manager
            payloads.append(self._get_request_payload(messages, stop=stop, **kwargs))
            yield ChatGenerationChunk(message=AIMessageChunk(content="done"))

    options: dict[str, Any] = {
        "model": "claude-sonnet-4-5",
        "api_key": "test-key",
        "streaming": True,
        "max_tokens": 1024,
    }
    if base_url is not None:
        options["base_url"] = base_url
    return _RecordingAnthropic(**options), payloads


async def _run_once(model: Any, protocol: str = "anthropic") -> None:
    registry = ToolRegistry()
    registry.register(_ReadTool())
    runtime = LangChainRuntimeAgent(
        model=model,
        registry=registry,
        protocol=protocol,
        permission_checker=_AllowAll(),  # type: ignore[arg-type]
        checkpointer=InMemorySaver(),
        session_id="anthropic-cache",
    )
    conversation = ConversationManager()
    conversation.add_user_message("hello")
    [event async for event in runtime.run(conversation)]


def _system_blocks_have_cache_control(payload: dict[str, Any]) -> bool:
    system = payload.get("system")
    return isinstance(system, list) and any(
        isinstance(block, dict) and "cache_control" in block for block in system
    )


@pytest.mark.asyncio
async def test_official_anthropic_requests_mark_prompt_for_caching(
    monkeypatch: pytest.MonkeyPatch, ticking_clock: None
) -> None:
    monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_URL", raising=False)
    model, payloads = _recording_anthropic(None)

    await _run_once(model)

    assert payloads, "model was not called"
    payload = payloads[0]
    assert _system_blocks_have_cache_control(payload)
    assert "cache_control" in payload["tools"][-1]
    # Top-level cache_control lets the API cache the conversation tail too.
    assert payload.get("cache_control", {}).get("type") == "ephemeral"


@pytest.mark.asyncio
async def test_custom_anthropic_endpoint_requests_are_left_unchanged(
    ticking_clock: None,
) -> None:
    model, payloads = _recording_anthropic("https://anthropic-compatible.example.com")

    await _run_once(model)

    assert payloads, "model was not called"
    payload = payloads[0]
    assert "cache_control" not in payload
    assert not _system_blocks_have_cache_control(payload)
    assert all("cache_control" not in tool for tool in payload.get("tools", []))
