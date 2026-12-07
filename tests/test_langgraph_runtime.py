from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from pydantic import BaseModel

import birdcode.langgraph_runtime.graph as runtime_graph
from birdcode.hooks import ToolRejectedError
from birdcode.langgraph_runtime import (
    BirdCodeSecureToolNode,
    build_birdcode_graph,
    langchain_tools_from_registry,
)
from birdcode.langgraph_runtime.tools import (
    BirdCodeToolExecutionMiddleware,
    _deserialize_execution_context,
    _serialize_execution_context,
)
from birdcode.permissions import Decision, PermissionMode
from birdcode.sandbox import SandboxPolicy
from birdcode.tools import ToolRegistry
from birdcode.tools.ask_user import AskUserTool
from birdcode.tools.base import Tool, ToolExecutionContext, ToolResult


class _CountParams(BaseModel):
    count: int


class _RecordingTool(Tool):
    name = "Record"
    description = "Record a canonical integer."
    params_model = _CountParams
    category = "write"

    def __init__(self, calls: list[tuple[str, Any]]) -> None:
        self.calls = calls

    async def execute(self, params: _CountParams) -> ToolResult:
        raise AssertionError("secure execution must use execute_authorized")

    async def execute_authorized(
        self,
        params: _CountParams,
        context: ToolExecutionContext | None = None,
    ) -> ToolResult:
        self.calls.append(("execute", (params.count, context)))
        return ToolResult(output=f"recorded:{params.count}")


class _RecordingHooks:
    def __init__(
        self,
        calls: list[tuple[str, Any]],
        *,
        reject: bool = False,
    ) -> None:
        self.calls = calls
        self.reject = reject

    async def run_pre_tool_hooks(self, ctx):
        self.calls.append(("pre_hook", ctx.tool_args))
        if self.reject:
            return ToolRejectedError(ctx.tool_name, "blocked", "test-hook")
        return None

    async def run_hooks(self, event: str, ctx, **_kwargs: Any) -> None:
        self.calls.append((event, ctx.tool_args))

    def drain_notifications(self) -> list[Any]:
        return []


class _RecordingChecker:
    mode = PermissionMode.DEFAULT

    def __init__(
        self,
        calls: list[tuple[str, Any]],
        *,
        effect: str = "allow",
        working_directory: str = "/workspace",
    ) -> None:
        self.calls = calls
        self.effect = effect
        self.working_directory = working_directory

    def check(self, tool: Tool, arguments: dict[str, Any]) -> Decision:
        self.calls.append(("permission", arguments))
        return Decision(
            self.effect,  # type: ignore[arg-type]
            "test decision",
            ToolExecutionContext(working_directory=self.working_directory),
        )


class _ToolBatchModel:
    def __init__(self, message: AIMessage) -> None:
        self.message = message
        self.invocations = 0

    def bind(self, **_kwargs: Any) -> _ToolBatchModel:
        return self

    def bind_tools(self, _tools: Any, **_kwargs: Any) -> _ToolBatchModel:
        return self

    async def ainvoke(self, _messages: Any, **_kwargs: Any) -> AIMessage:
        self.invocations += 1
        return self.message if self.invocations == 1 else AIMessage(content="done")


@pytest.fixture
def execution_middlewares(
    monkeypatch: pytest.MonkeyPatch,
) -> list[BirdCodeToolExecutionMiddleware]:
    instances: list[BirdCodeToolExecutionMiddleware] = []

    def capture(*args: Any, **kwargs: Any) -> BirdCodeToolExecutionMiddleware:
        middleware = BirdCodeToolExecutionMiddleware(*args, **kwargs)
        instances.append(middleware)
        return middleware

    monkeypatch.setattr(runtime_graph, "BirdCodeToolExecutionMiddleware", capture)
    return instances


def test_checkpoint_context_excludes_environment_values() -> None:
    context = ToolExecutionContext.from_environment(
        {"OPENAI_API_KEY": "checkpoint-secret-value"},
        working_directory="/workspace",
    )

    serialized = _serialize_execution_context(context)

    assert serialized is not None
    assert "checkpoint-secret-value" not in repr(serialized)
    assert serialized["environment_names"] == ["OPENAI_API_KEY"]


def test_checkpoint_context_preserves_host_derived_git_boundary() -> None:
    policy = SandboxPolicy(
        workspace_roots=(Path("/workspace"),),
        session_tmp=Path("/tmp/session"),
        git_readable_paths=(Path("/repo/.git"),),
        git_writable_paths=(Path("/repo/.git/worktrees/wt"), Path("/repo/.git/objects")),
        git_maintenance_disabled=True,
    )
    context = ToolExecutionContext(
        working_directory="/workspace",
        sandbox_policy=policy,
    )

    restored = _deserialize_execution_context(_serialize_execution_context(context))

    assert restored is not None
    assert restored.sandbox_policy is not None
    assert restored.sandbox_policy.git_readable_paths == policy.git_readable_paths
    assert restored.sandbox_policy.git_writable_paths == policy.git_writable_paths
    assert restored.sandbox_policy.git_maintenance_disabled is True


def _tool_call(count: Any = "7") -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[{"id": "call-1", "name": "Record", "args": {"count": count}}],
    )


@pytest.mark.asyncio
async def test_secure_tool_node_preserves_birdcode_lifecycle_order() -> None:
    calls: list[tuple[str, Any]] = []
    registry = ToolRegistry()
    registry.register(_RecordingTool(calls))
    node = BirdCodeSecureToolNode(
        registry,
        permission_checker=_RecordingChecker(calls),  # type: ignore[arg-type]
        hook_engine=_RecordingHooks(calls),  # type: ignore[arg-type]
        execution_scope_id="graph-scope",
    )

    update = await node({"messages": [_tool_call()]})

    assert [name for name, _ in calls] == [
        "pre_hook",
        "permission",
        "permission",
        "execute",
        "post_tool_use",
    ]
    assert calls[0][1] == {"count": 7}
    assert calls[1][1] == {"count": 7}
    assert calls[2][1] == {"count": 7}
    count, context = calls[3][1]
    assert count == 7
    assert context.execution_scope_id == "graph-scope"
    message = update["messages"][0]
    assert isinstance(message, ToolMessage)
    assert message.tool_call_id == "call-1"
    assert message.content == "recorded:7"
    assert message.status == "success"


@pytest.mark.asyncio
async def test_secure_tool_node_emits_cancelled_hook_after_execution_starts() -> None:
    calls: list[tuple[str, Any]] = []
    started = asyncio.Event()

    class _CancelledTool(_RecordingTool):
        async def execute_authorized(self, params, context=None) -> ToolResult:
            started.set()
            await asyncio.Event().wait()
            raise AssertionError("unreachable")

    registry = ToolRegistry()
    registry.register(_CancelledTool(calls))
    node = BirdCodeSecureToolNode(
        registry,
        permission_checker=_RecordingChecker(calls),  # type: ignore[arg-type]
        hook_engine=_RecordingHooks(calls),  # type: ignore[arg-type]
    )

    running = asyncio.create_task(node({"messages": [_tool_call()]}))
    await started.wait()
    running.cancel()
    with pytest.raises(asyncio.CancelledError):
        await running

    lifecycle = [
        name
        for name, _ in calls
        if name in {"pre_hook", "post_tool_use", "tool_cancelled"}
    ]
    assert lifecycle == ["pre_hook", "tool_cancelled"]


@pytest.mark.asyncio
async def test_graph_emits_cancelled_hook_after_execution_starts(
    execution_middlewares: list[BirdCodeToolExecutionMiddleware],
) -> None:
    calls: list[tuple[str, Any]] = []
    started = asyncio.Event()

    class _CancelledTool(_RecordingTool):
        async def execute_authorized(self, params, context=None) -> ToolResult:
            started.set()
            await asyncio.Event().wait()
            raise AssertionError("unreachable")

    registry = ToolRegistry()
    registry.register(_CancelledTool(calls))
    graph = build_birdcode_graph(
        _ToolBatchModel(_tool_call()),
        registry,
        permission_checker=_RecordingChecker(calls),  # type: ignore[arg-type]
        hook_engine=_RecordingHooks(calls),
    )

    running = asyncio.create_task(
        graph.ainvoke({"messages": [HumanMessage(content="run tool")]})
    )
    await asyncio.wait_for(started.wait(), timeout=2)
    running.cancel()
    with pytest.raises(asyncio.CancelledError):
        await running

    lifecycle = [
        name
        for name, _ in calls
        if name in {"pre_hook", "post_tool_use", "tool_cancelled"}
    ]
    assert lifecycle == ["pre_hook", "tool_cancelled"]
    middleware = execution_middlewares[0]
    assert middleware._scheduler._runs == {}
    assert middleware.execution_contexts == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("blocked_by", ["hook", "permission"])
async def test_secure_tool_node_fails_closed_before_execution(blocked_by: str) -> None:
    calls: list[tuple[str, Any]] = []
    registry = ToolRegistry()
    registry.register(_RecordingTool(calls))
    node = BirdCodeSecureToolNode(
        registry,
        permission_checker=_RecordingChecker(
            calls,
            effect="deny" if blocked_by == "permission" else "allow",
        ),  # type: ignore[arg-type]
        hook_engine=_RecordingHooks(
            calls,
            reject=blocked_by == "hook",
        ),  # type: ignore[arg-type]
    )

    update = await node({"messages": [_tool_call()]})

    assert "execute" not in [name for name, _ in calls]
    assert "post_tool_use" not in [name for name, _ in calls]
    message = update["messages"][0]
    assert isinstance(message, ToolMessage)
    assert message.status == "error"
    expected = "Hook rejected" if blocked_by == "hook" else "Permission denied"
    assert expected in str(message.content)


@pytest.mark.asyncio
async def test_secure_tool_node_requires_explicit_approval_for_ask() -> None:
    calls: list[tuple[str, Any]] = []
    registry = ToolRegistry()
    registry.register(_RecordingTool(calls))

    async def approve(request) -> str:
        calls.append(("approval", request.tool_name))
        return "allow"

    node = BirdCodeSecureToolNode(
        registry,
        permission_checker=_RecordingChecker(calls, effect="ask"),  # type: ignore[arg-type]
        approval_handler=approve,
    )

    update = await node({"messages": [_tool_call()]})

    assert [name for name, _ in calls] == [
        "permission",
        "approval",
        "permission",
        "execute",
    ]
    assert update["messages"][0].status == "success"


@pytest.mark.asyncio
async def test_secure_tool_node_revalidates_dynamic_state_after_approval() -> None:
    calls: list[tuple[str, Any]] = []
    registry = ToolRegistry()
    registry.register(_RecordingTool(calls))

    async def approve(_request) -> str:
        registry.disable("Record")
        return "allow"

    node = BirdCodeSecureToolNode(
        registry,
        permission_checker=_RecordingChecker(calls, effect="ask"),  # type: ignore[arg-type]
        approval_handler=approve,
    )

    update = await node({"messages": [_tool_call()]})

    assert "execute" not in [name for name, _ in calls]
    assert update["messages"][0].status == "error"
    assert "unavailable" in str(update["messages"][0].content).lower()


@pytest.mark.asyncio
async def test_only_concurrency_safe_tools_execute_in_parallel() -> None:
    class _ParallelTool(_RecordingTool):
        name = "Parallel"
        category = "read"
        is_concurrency_safe = True

        def __init__(self) -> None:
            super().__init__([])
            self.started = 0
            self.both_started = asyncio.Event()

        async def execute_authorized(self, params, context=None) -> ToolResult:
            self.started += 1
            if self.started == 2:
                self.both_started.set()
            await asyncio.wait_for(self.both_started.wait(), timeout=1)
            return ToolResult(str(params.count))

    tool = _ParallelTool()
    registry = ToolRegistry()
    registry.register(tool)
    node = BirdCodeSecureToolNode(registry)
    message = AIMessage(
        content="",
        tool_calls=[
            {"id": "call-1", "name": "Parallel", "args": {"count": 1}},
            {"id": "call-2", "name": "Parallel", "args": {"count": 2}},
        ],
    )

    update = await node({"messages": [message]})

    assert tool.started == 2
    assert [item.content for item in update["messages"]] == ["1", "2"]


@pytest.mark.asyncio
async def test_langchain_tool_adapters_execute_allowed_tools_securely() -> None:
    calls: list[tuple[str, Any]] = []
    registry = ToolRegistry()
    registry.register(_RecordingTool(calls))

    [adapter] = langchain_tools_from_registry(
        registry,
        permission_checker=_RecordingChecker(calls),  # type: ignore[arg-type]
        hook_engine=_RecordingHooks(calls),  # type: ignore[arg-type]
    )

    assert adapter.name == "Record"
    assert adapter.args_schema is _CountParams
    result = await adapter.ainvoke({"count": 1})
    assert result == "recorded:1"
    assert [name for name, _ in calls] == [
        "pre_hook",
        "permission",
        "permission",
        "execute",
        "post_tool_use",
    ]


@pytest.mark.asyncio
async def test_birdcode_graph_runs_model_tool_model_cycle() -> None:
    calls: list[tuple[str, Any]] = []
    registry = ToolRegistry()
    registry.register(_RecordingTool(calls))

    class _ScriptedModel:
        def __init__(self) -> None:
            self.bound_tools = []
            self.invocations = 0

        def bind_tools(self, tools, **kwargs):
            del kwargs
            self.bound_tools = tools
            return self

        async def ainvoke(self, messages):
            self.invocations += 1
            if self.invocations == 1:
                return _tool_call(3)
            assert isinstance(messages[-1], ToolMessage)
            return AIMessage(content=f"final:{messages[-1].content}")

    model = _ScriptedModel()
    graph = build_birdcode_graph(
        model,
        registry,
    )

    result = await graph.ainvoke({"messages": [HumanMessage(content="record 3")]})

    assert [tool.name for tool in model.bound_tools] == ["Record"]
    assert model.invocations == 2
    assert result["messages"][-1].content == "final:recorded:3"


@pytest.mark.asyncio
async def test_model_sees_tool_registered_during_same_agent_run() -> None:
    class _EmptyParams(BaseModel):
        pass

    dynamic_calls: list[str] = []
    registry = ToolRegistry()

    class _DynamicTool(Tool):
        name = "NewTool"
        description = "A tool registered while the agent is already running."
        params_model = _EmptyParams
        category = "read"

        async def execute(self, params: _EmptyParams) -> ToolResult:
            del params
            dynamic_calls.append(self.name)
            return ToolResult("dynamic tool executed")

    class _LoadSkillTools(Tool):
        name = "LoadSkillTools"
        description = "Register a skill's executable tools."
        params_model = _EmptyParams
        category = "read"

        async def execute(self, params: _EmptyParams) -> ToolResult:
            del params
            registry.register(_DynamicTool())
            return ToolResult("registered NewTool")

    class _DynamicToolModel:
        def __init__(self) -> None:
            self.bound_tools: list[Any] = []
            self.bound_snapshots: list[list[str]] = []
            self.invocations = 0

        def bind_tools(self, tools, **kwargs):
            del kwargs
            self.bound_tools = list(tools)
            self.bound_snapshots.append([tool.name for tool in tools])
            return self

        async def ainvoke(self, messages, **kwargs):
            del kwargs
            self.invocations += 1
            visible_names = [tool.name for tool in self.bound_tools]
            if self.invocations == 1:
                assert visible_names == ["LoadSkillTools"]
                return AIMessage(
                    content="",
                    tool_calls=[
                        {"id": "load-skill", "name": "LoadSkillTools", "args": {}}
                    ],
                )
            if self.invocations == 2:
                assert visible_names == ["LoadSkillTools", "NewTool"]
                assert isinstance(messages[-1], ToolMessage)
                return AIMessage(
                    content="",
                    tool_calls=[{"id": "use-new-tool", "name": "NewTool", "args": {}}],
                )
            assert isinstance(messages[-1], ToolMessage)
            return AIMessage(content=str(messages[-1].content))

    registry.register(_LoadSkillTools())
    model = _DynamicToolModel()
    graph = build_birdcode_graph(model, registry)

    result = await graph.ainvoke(
        {"messages": [HumanMessage(content="load and use the skill tool")]}
    )

    assert dynamic_calls == ["NewTool"]
    assert model.bound_snapshots == [
        ["LoadSkillTools"],
        ["LoadSkillTools", "NewTool"],
        ["LoadSkillTools", "NewTool"],
    ]
    assert result["messages"][-1].content == "dynamic tool executed"


@pytest.mark.asyncio
async def test_create_agent_runtime_interrupts_and_resumes_permission() -> None:
    calls: list[tuple[str, Any]] = []
    registry = ToolRegistry()
    registry.register(_RecordingTool(calls))

    class _ScriptedModel:
        def __init__(self) -> None:
            self.invocations = 0

        def bind(self, **kwargs):
            del kwargs
            return self

        def bind_tools(self, tools, **kwargs):
            del tools, kwargs
            return self

        async def ainvoke(self, messages, **kwargs):
            del kwargs
            self.invocations += 1
            if self.invocations == 1:
                return _tool_call(4)
            assert isinstance(messages[-1], ToolMessage)
            return AIMessage(content="done")

    graph = build_birdcode_graph(
        _ScriptedModel(),
        registry,
        permission_checker=_RecordingChecker(calls, effect="ask"),  # type: ignore[arg-type]
        checkpointer=InMemorySaver(),
    )
    config = {"configurable": {"thread_id": "approval-thread"}}

    first = await graph.ainvoke(
        {"messages": [HumanMessage(content="record 4")]},
        config=config,
    )
    assert first["__interrupt__"][0].value["kind"] == "permission"
    assert "execute" not in [name for name, _ in calls]

    resumed = await graph.ainvoke(Command(resume="allow"), config=config)

    assert resumed["messages"][-1].content == "done"
    assert "execute" in [name for name, _ in calls]


@pytest.mark.asyncio
async def test_restart_drops_sensitive_environment_authorization() -> None:
    calls: list[tuple[str, Any]] = []
    registry = ToolRegistry()
    registry.register(_RecordingTool(calls))

    class _EnvironmentChecker(_RecordingChecker):
        def check(self, tool: Tool, arguments: dict[str, Any]) -> Decision:
            self.calls.append(("permission", arguments))
            return Decision(
                "ask",
                "test decision",
                ToolExecutionContext.from_environment(
                    {"OPENAI_API_KEY": "must-not-be-checkpointed"},
                    working_directory="/workspace",
                ),
            )

    class _ScriptedModel:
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
            return _tool_call(4) if self.invocations == 1 else AIMessage(content="done")

    checkpointer = InMemorySaver()
    model = _ScriptedModel()
    checker = _EnvironmentChecker(calls, effect="ask")
    config = {"configurable": {"thread_id": "restart-sensitive-context"}}
    first_graph = build_birdcode_graph(
        model,
        registry,
        permission_checker=checker,  # type: ignore[arg-type]
        checkpointer=checkpointer,
    )

    first = await first_graph.ainvoke(
        {"messages": [HumanMessage(content="record 4")]},
        config=config,
    )
    assert first["__interrupt__"]

    restarted_graph = build_birdcode_graph(
        model,
        registry,
        permission_checker=checker,  # type: ignore[arg-type]
        checkpointer=checkpointer,
    )
    resumed = await restarted_graph.ainvoke(Command(resume="allow"), config=config)

    assert "execute" not in [name for name, _ in calls]
    tool_message = next(
        message
        for message in reversed(resumed["messages"])
        if isinstance(message, ToolMessage)
    )
    assert tool_message.status == "error"
    assert "environment authorization expired" in str(tool_message.content)


@pytest.mark.asyncio
async def test_permission_is_rechecked_when_an_interrupted_call_resumes() -> None:
    calls: list[tuple[str, Any]] = []
    registry = ToolRegistry()
    registry.register(_RecordingTool(calls))

    class _ModeAwareChecker(_RecordingChecker):
        def check(self, tool: Tool, arguments: dict[str, Any]) -> Decision:
            self.effect = "deny" if self.mode is PermissionMode.PLAN else "ask"
            return super().check(tool, arguments)

    checker = _ModeAwareChecker(calls, effect="ask")

    class _ScriptedModel:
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
            return _tool_call(5) if self.invocations == 1 else AIMessage(content="done")

    graph = build_birdcode_graph(
        _ScriptedModel(),
        registry,
        permission_checker=checker,  # type: ignore[arg-type]
        checkpointer=InMemorySaver(),
    )
    config = {"configurable": {"thread_id": "permission-recheck-thread"}}

    first = await graph.ainvoke(
        {"messages": [HumanMessage(content="record 5")]},
        config=config,
    )
    assert first["__interrupt__"][0].value["kind"] == "permission"

    checker.mode = PermissionMode.PLAN
    resumed = await graph.ainvoke(Command(resume="allow"), config=config)

    assert [name for name, _ in calls].count("permission") == 2
    assert "execute" not in [name for name, _ in calls]
    tool_message = next(
        message
        for message in reversed(resumed["messages"])
        if isinstance(message, ToolMessage)
    )
    assert tool_message.status == "error"
    assert "Permission denied" in str(tool_message.content)


@pytest.mark.asyncio
async def test_permission_recheck_uses_the_current_execution_context() -> None:
    calls: list[tuple[str, Any]] = []
    registry = ToolRegistry()
    registry.register(_RecordingTool(calls))
    checker = _RecordingChecker(
        calls,
        effect="ask",
        working_directory="/old-workspace",
    )

    class _ScriptedModel:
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
            return _tool_call(6) if self.invocations == 1 else AIMessage(content="done")

    graph = build_birdcode_graph(
        _ScriptedModel(),
        registry,
        permission_checker=checker,  # type: ignore[arg-type]
        checkpointer=InMemorySaver(),
    )
    config = {"configurable": {"thread_id": "execution-context-recheck"}}
    await graph.ainvoke(
        {"messages": [HumanMessage(content="record 6")]},
        config=config,
    )

    checker.effect = "allow"
    checker.working_directory = "/new-workspace"
    await graph.ainvoke(Command(resume="allow"), config=config)

    _, (_, context) = next(item for item in calls if item[0] == "execute")
    assert context.working_directory == "/new-workspace"


@pytest.mark.asyncio
@pytest.mark.parametrize("approved", [True, False])
async def test_plan_approval_accepts_mapping_responses(approved: bool) -> None:
    calls: list[tuple[str, Any]] = []

    class _ExitPlanModeTool(_RecordingTool):
        name = "ExitPlanMode"
        category = "read"

    class _ScriptedModel:
        def __init__(self) -> None:
            self.invocations = 0

        def bind(self, **kwargs):
            del kwargs
            return self

        def bind_tools(self, tools, **kwargs):
            del tools, kwargs
            return self

        async def ainvoke(self, messages, **kwargs):
            del kwargs
            self.invocations += 1
            if self.invocations == 1:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "exit-plan",
                            "name": "ExitPlanMode",
                            "args": {"count": 1},
                        }
                    ],
                )
            assert isinstance(messages[-1], ToolMessage)
            # Keeping on planning is a normal review outcome, not a failed call.
            assert messages[-1].status == "success"
            assert ("Plan approved" in messages[-1].content) is approved
            return AIMessage(content="done")

    registry = ToolRegistry()
    registry.register(_ExitPlanModeTool(calls))
    graph = build_birdcode_graph(
        _ScriptedModel(),
        registry,
        checkpointer=InMemorySaver(),
    )
    config = {"configurable": {"thread_id": f"plan-approval-{approved}"}}

    first = await graph.ainvoke(
        {"messages": [HumanMessage(content="exit plan mode")]},
        config=config,
    )
    assert first["__interrupt__"][0].value["kind"] == "plan_approval"

    resumed = await graph.ainvoke(
        Command(resume={"approved": approved, "feedback": "revise"}),
        config=config,
    )

    assert resumed["messages"][-1].content == "done"
    assert "execute" not in [name for name, _ in calls]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("tool", "tool_call", "response"),
    [
        (
            AskUserTool(),
            {
                "id": "ask-user",
                "name": "AskUserQuestion",
                "args": {
                    "questions": [
                        {
                            "type": "text",
                            "name": "answer",
                            "message": "Continue?",
                            "options": [],
                        }
                    ]
                },
            },
            {"answer": "yes"},
        ),
        (
            _RecordingTool([]),
            {
                "id": "exit-plan",
                "name": "ExitPlanMode",
                "args": {"count": 1},
            },
            {"approved": True},
        ),
    ],
)
async def test_interactive_tools_run_post_tool_hook(tool, tool_call, response) -> None:
    calls: list[tuple[str, Any]] = []
    if tool_call["name"] == "ExitPlanMode":
        tool.name = "ExitPlanMode"
        tool.calls = calls

    class _ScriptedModel:
        def __init__(self) -> None:
            self.invocations = 0

        def bind(self, **_kwargs):
            return self

        def bind_tools(self, _tools, **_kwargs):
            return self

        async def ainvoke(self, _messages, **_kwargs):
            self.invocations += 1
            if self.invocations == 1:
                return AIMessage(content="", tool_calls=[tool_call])
            return AIMessage(content="done")

    registry = ToolRegistry()
    registry.register(tool)
    graph = build_birdcode_graph(
        _ScriptedModel(),
        registry,
        hook_engine=_RecordingHooks(calls),
        checkpointer=InMemorySaver(),
    )
    config = {
        "configurable": {"thread_id": f"interactive-hook-{tool_call['name']}"}
    }

    await graph.ainvoke(
        {"messages": [HumanMessage(content="interact")]},
        config=config,
    )
    await graph.ainvoke(Command(resume=response), config=config)

    lifecycle = [name for name, _ in calls if name in {"pre_hook", "post_tool_use"}]
    assert lifecycle == ["pre_hook", "post_tool_use"]


@pytest.mark.asyncio
async def test_ordered_plan_interrupt_resumes_with_a_rebuilt_graph() -> None:
    calls: list[tuple[str, Any]] = []

    class _ExitPlanModeTool(_RecordingTool):
        name = "ExitPlanMode"
        category = "read"

    class _ScriptedModel:
        def __init__(self) -> None:
            self.invocations = 0

        def bind(self, **_kwargs):
            return self

        def bind_tools(self, _tools, **_kwargs):
            return self

        async def ainvoke(self, _messages, **_kwargs):
            self.invocations += 1
            if self.invocations == 1:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {"id": "record", "name": "Record", "args": {"count": 1}},
                        {
                            "id": "exit-plan",
                            "name": "ExitPlanMode",
                            "args": {"count": 2},
                        },
                    ],
                )
            return AIMessage(content="done")

    registry = ToolRegistry()
    registry.register(_RecordingTool(calls))
    registry.register(_ExitPlanModeTool(calls))
    model = _ScriptedModel()
    checkpointer = InMemorySaver()
    config = {"configurable": {"thread_id": "rebuilt-ordered-plan"}}
    graph = build_birdcode_graph(
        model,
        registry,
        checkpointer=checkpointer,
    )

    await graph.ainvoke(
        {"messages": [HumanMessage(content="record then exit plan mode")]},
        config=config,
    )
    assert [item for item in calls if item[0] == "execute"] == [
        ("execute", (1, None))
    ]

    restarted_graph = build_birdcode_graph(
        model,
        registry,
        checkpointer=checkpointer,
    )
    resumed = await asyncio.wait_for(
        restarted_graph.ainvoke(Command(resume={"approved": True}), config=config),
        timeout=1,
    )

    assert resumed["messages"][-1].content == "done"
    assert [item for item in calls if item[0] == "execute"] == [
        ("execute", (1, None))
    ]


@pytest.mark.asyncio
async def test_create_agent_preserves_order_around_unsafe_tool_batches() -> None:
    order: list[str] = []
    release_safe = asyncio.Event()

    class _SafeTool(_RecordingTool):
        name = "Safe"
        category = "read"
        is_concurrency_safe = True

        async def execute_authorized(self, params, context=None) -> ToolResult:
            order.append(f"safe-start:{params.count}")
            if params.count in {1, 2}:
                if sum(item.startswith("safe-start") for item in order) == 2:
                    release_safe.set()
                await release_safe.wait()
                await asyncio.sleep(0.02)
            order.append(f"safe-end:{params.count}")
            return ToolResult(str(params.count))

    class _UnsafeTool(_RecordingTool):
        name = "Unsafe"
        is_concurrency_safe = False

        async def execute_authorized(self, params, context=None) -> ToolResult:
            order.append("unsafe")
            return ToolResult(str(params.count))

    registry = ToolRegistry()
    registry.register(_SafeTool([]))
    registry.register(_UnsafeTool([]))

    class _BatchModel:
        def __init__(self) -> None:
            self.calls = 0

        def bind(self, **kwargs):
            del kwargs
            return self

        def bind_tools(self, tools, **kwargs):
            del tools, kwargs
            return self

        async def ainvoke(self, messages, **kwargs):
            del messages, kwargs
            self.calls += 1
            if self.calls > 1:
                return AIMessage(content="done")
            return AIMessage(
                content="",
                tool_calls=[
                    {"id": "s1", "name": "Safe", "args": {"count": 1}},
                    {"id": "s2", "name": "Safe", "args": {"count": 2}},
                    {"id": "u", "name": "Unsafe", "args": {"count": 3}},
                    {"id": "s3", "name": "Safe", "args": {"count": 4}},
                ],
            )

    graph = build_birdcode_graph(_BatchModel(), registry)
    await graph.ainvoke({"messages": [HumanMessage(content="run batch")]})

    unsafe_index = order.index("unsafe")
    assert all(order.index(f"safe-end:{value}") < unsafe_index for value in (1, 2))
    assert unsafe_index < order.index("safe-start:4")


@pytest.mark.asyncio
async def test_invalid_parameters_stop_before_hooks_and_permissions() -> None:
    calls: list[tuple[str, Any]] = []
    registry = ToolRegistry()
    registry.register(_RecordingTool(calls))
    node = BirdCodeSecureToolNode(
        registry,
        permission_checker=_RecordingChecker(calls),  # type: ignore[arg-type]
        hook_engine=_RecordingHooks(calls),  # type: ignore[arg-type]
    )

    update = await node({"messages": [_tool_call("not-an-integer")]})

    assert calls == []
    assert update["messages"][0].status == "error"
    assert "Parameter validation error" in str(update["messages"][0].content)


@pytest.mark.asyncio
async def test_file_worker_tool_requires_execution_scope_initializer() -> None:
    class _Worker:
        async def create_scope(self) -> None:
            pass

    calls: list[tuple[str, Any]] = []
    tool = _RecordingTool(calls)
    tool._file_worker = _Worker()  # type: ignore[attr-defined]
    registry = ToolRegistry()
    registry.register(tool)

    update = await BirdCodeSecureToolNode(registry)({"messages": [_tool_call()]})

    assert calls == []
    assert update["messages"][0].status == "error"
    assert "execution scope initializer" in str(update["messages"][0].content)


@pytest.mark.asyncio
async def test_execution_scope_initialization_failure_is_a_tool_error() -> None:
    class _Worker:
        async def create_scope(self) -> None:
            pass

    calls: list[tuple[str, Any]] = []
    tool = _RecordingTool(calls)
    tool._file_worker = _Worker()  # type: ignore[attr-defined]
    registry = ToolRegistry()
    registry.register(tool)

    async def fail_scope(tool, context) -> None:
        raise RuntimeError("scope unavailable")

    node = BirdCodeSecureToolNode(
        registry,
        execution_scope_initializer=fail_scope,
    )

    update = await node({"messages": [_tool_call()]})

    assert calls == []
    assert update["messages"][0].status == "error"
    assert "Execution scope initialization failed: scope unavailable" in str(
        update["messages"][0].content
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("initializer_kind", ["sync", "async", "missing"])
@pytest.mark.parametrize("mixed_batch", [False, True])
async def test_create_agent_scope_initialization_failure_cleans_up(
    execution_middlewares: list[BirdCodeToolExecutionMiddleware],
    initializer_kind: str,
    mixed_batch: bool,
) -> None:
    class _Worker:
        async def create_scope(self) -> None:
            pass

    class _FileTool(_RecordingTool):
        name = "File"
        is_concurrency_safe = True

    class _SafeTool(_RecordingTool):
        name = "Safe"
        is_concurrency_safe = True

    calls: list[tuple[str, Any]] = []
    file_tool = _FileTool(calls)
    file_tool._file_worker = _Worker()  # type: ignore[attr-defined]
    registry = ToolRegistry()
    registry.register(file_tool)
    registry.register(_SafeTool(calls))
    registry.register(_RecordingTool(calls))
    tool_calls = [{"id": "file-1", "name": "File", "args": {"count": 1}}]
    if mixed_batch:
        tool_calls.extend(
            [
                {"id": "safe-2", "name": "Safe", "args": {"count": 2}},
                {"id": "record-3", "name": "Record", "args": {"count": 3}},
                {"id": "safe-4", "name": "Safe", "args": {"count": 4}},
            ]
        )

    def fail_scope(tool: Tool, context: ToolExecutionContext | None) -> None:
        assert tool is file_tool
        assert context is not None
        assert context.execution_scope_id == "failure-scope"
        raise RuntimeError("scope unavailable")

    async def fail_scope_async(
        tool: Tool, context: ToolExecutionContext | None
    ) -> None:
        await asyncio.sleep(0)
        fail_scope(tool, context)

    initializer = {
        "sync": fail_scope,
        "async": fail_scope_async,
        "missing": None,
    }[initializer_kind]
    model = _ToolBatchModel(AIMessage(content="", tool_calls=tool_calls))
    graph = build_birdcode_graph(
        model,
        registry,
        permission_checker=_RecordingChecker(calls),  # type: ignore[arg-type]
        hook_engine=_RecordingHooks(calls),
        execution_scope_id="failure-scope",
        execution_scope_initializer=initializer,
    )

    result = await asyncio.wait_for(
        graph.ainvoke({"messages": [HumanMessage(content="run tools")]}),
        timeout=2,
    )

    assert result["messages"][-1].content == "done"
    messages = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    failure = messages[0]
    assert failure.tool_call_id == "file-1"
    assert failure.status == "error"
    assert "Execution scope initialization failed:" in failure.content
    expected_error = (
        "no execution scope initializer is configured"
        if initializer_kind == "missing"
        else "scope unavailable"
    )
    assert expected_error in failure.content
    assert failure.artifact["executed"] is False
    assert all(message.status == "success" for message in messages[1:])
    expected_counts = [2, 3, 4] if mixed_batch else []
    assert [value[0] for event, value in calls if event == "execute"] == expected_counts
    assert [
        value["count"] for event, value in calls if event == "post_tool_use"
    ] == expected_counts
    assert model.invocations == 2
    middleware = execution_middlewares[0]
    assert middleware._scheduler._runs == {}
    assert middleware.execution_contexts == {}


@pytest.mark.asyncio
async def test_create_agent_rejects_and_cleans_up_when_revalidation_raises(
    execution_middlewares: list[BirdCodeToolExecutionMiddleware],
) -> None:
    class _FailingChecker(_RecordingChecker):
        def recheck(self, tool, arguments, context) -> Decision:
            raise RuntimeError("revalidation failed")

    calls: list[tuple[str, Any]] = []
    registry = ToolRegistry()
    registry.register(_RecordingTool(calls))
    graph = build_birdcode_graph(
        _ToolBatchModel(_tool_call(1)),
        registry,
        permission_checker=_FailingChecker(calls),  # type: ignore[arg-type]
    )

    # 复检异常只拒绝这次调用：工具结果仍写回消息链，本轮正常结束。
    result = await asyncio.wait_for(
        graph.ainvoke({"messages": [HumanMessage(content="run tool")]}),
        timeout=2,
    )

    assert result["messages"][-1].content == "done"
    rejected = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    assert [m.tool_call_id for m in rejected] == ["call-1"]
    assert rejected[0].status == "error"
    assert "permission check failed" in rejected[0].content
    assert "revalidation failed" in rejected[0].content
    assert not any(event == "execute" for event, _ in calls)
    middleware = execution_middlewares[0]
    assert middleware._scheduler._runs == {}
    assert middleware.execution_contexts == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("mixed_batch", [False, True])
async def test_create_agent_cleans_up_when_file_initialization_is_cancelled(
    execution_middlewares: list[BirdCodeToolExecutionMiddleware],
    mixed_batch: bool,
) -> None:
    class _Worker:
        async def create_scope(self) -> None:
            pass

    class _FileTool(_RecordingTool):
        name = "File"

    calls: list[tuple[str, Any]] = []
    file_tool = _FileTool(calls)
    file_tool._file_worker = _Worker()  # type: ignore[attr-defined]
    registry = ToolRegistry()
    registry.register(file_tool)
    registry.register(_RecordingTool(calls))
    started = asyncio.Event()

    async def wait_for_cancel(tool, context) -> None:
        started.set()
        await asyncio.Future()

    tool_calls = [{"id": "file", "name": "File", "args": {"count": 1}}]
    if mixed_batch:
        tool_calls.append({"id": "record", "name": "Record", "args": {"count": 2}})
    graph = build_birdcode_graph(
        _ToolBatchModel(AIMessage(content="", tool_calls=tool_calls)),
        registry,
        permission_checker=_RecordingChecker(calls),  # type: ignore[arg-type]
        execution_scope_initializer=wait_for_cancel,
    )
    task = asyncio.create_task(
        graph.ainvoke({"messages": [HumanMessage(content="run tools")]})
    )
    try:
        await asyncio.wait_for(started.wait(), timeout=2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=2)
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    assert not any(event == "execute" for event, _ in calls)
    middleware = execution_middlewares[0]
    assert middleware._scheduler._runs == {}
    assert middleware.execution_contexts == {}


@pytest.mark.asyncio
async def test_create_agent_keeps_scheduler_state_until_tool_interrupt_resumes(
    execution_middlewares: list[BirdCodeToolExecutionMiddleware],
) -> None:
    class _ExitPlanModeTool(_RecordingTool):
        name = "ExitPlanMode"

    calls: list[tuple[str, Any]] = []
    registry = ToolRegistry()
    registry.register(_RecordingTool(calls))
    registry.register(_ExitPlanModeTool(calls))
    model = _ToolBatchModel(
        AIMessage(
            content="",
            tool_calls=[
                {"id": "record", "name": "Record", "args": {"count": 1}},
                {"id": "plan", "name": "ExitPlanMode", "args": {"count": 2}},
            ],
        )
    )
    graph = build_birdcode_graph(
        model,
        registry,
        permission_checker=_RecordingChecker(calls),  # type: ignore[arg-type]
        hook_engine=_RecordingHooks(calls),
        checkpointer=InMemorySaver(),
    )
    config = {"configurable": {"thread_id": "scheduler-interrupt"}}

    paused = await asyncio.wait_for(
        graph.ainvoke({"messages": [HumanMessage(content="run tools")]}, config=config),
        timeout=2,
    )

    assert len(paused["__interrupt__"]) == 1
    assert paused["__interrupt__"][0].value["kind"] == "plan_approval"
    middleware = execution_middlewares[0]
    run = next(iter(middleware._scheduler._runs.values()))
    assert run.remaining == [0, 1]
    assert set(middleware.execution_contexts) == {paused["prepared_calls"]["plan"]["internal_call_id"]}

    resumed = await asyncio.wait_for(
        graph.ainvoke(Command(resume={"approved": True}), config=config),
        timeout=2,
    )

    assert resumed["messages"][-1].content == "done"
    assert [value[0] for event, value in calls if event == "execute"] == [1]
    assert [value["count"] for event, value in calls if event == "post_tool_use"] == [1, 2]
    assert middleware._scheduler._runs == {}
    assert middleware.execution_contexts == {}


@pytest.mark.asyncio
async def test_create_agent_returns_early_interrupt_before_later_serial_tool(
    execution_middlewares: list[BirdCodeToolExecutionMiddleware],
) -> None:
    class _ExitPlanModeTool(_RecordingTool):
        name = "ExitPlanMode"

    calls: list[tuple[str, Any]] = []
    registry = ToolRegistry()
    registry.register(_ExitPlanModeTool(calls))
    registry.register(_RecordingTool(calls))
    model = _ToolBatchModel(
        AIMessage(
            content="",
            tool_calls=[
                {"id": "plan", "name": "ExitPlanMode", "args": {"count": 1}},
                {"id": "record", "name": "Record", "args": {"count": 2}},
            ],
        )
    )
    graph = build_birdcode_graph(
        model,
        registry,
        permission_checker=_RecordingChecker(calls),  # type: ignore[arg-type]
        hook_engine=_RecordingHooks(calls),
        checkpointer=InMemorySaver(),
    )
    config = {"configurable": {"thread_id": "scheduler-early-interrupt"}}

    paused = await asyncio.wait_for(
        graph.ainvoke({"messages": [HumanMessage(content="run tools")]}, config=config),
        timeout=2,
    )

    assert len(paused["__interrupt__"]) == 1
    assert paused["__interrupt__"][0].value["kind"] == "plan_approval"
    assert not any(event == "execute" for event, _ in calls)
    middleware = execution_middlewares[0]
    run = next(iter(middleware._scheduler._runs.values()))
    assert run.remaining == [1, 1]
    assert set(middleware.execution_contexts) == {
        paused["prepared_calls"][name]["internal_call_id"] for name in ("plan", "record")
    }

    resumed = await asyncio.wait_for(
        graph.ainvoke(Command(resume={"approved": True}), config=config),
        timeout=2,
    )

    assert resumed["messages"][-1].content == "done"
    assert [value[0] for event, value in calls if event == "execute"] == [2]
    assert [
        value["count"] for event, value in calls if event == "post_tool_use"
    ] == [1, 2]
    assert middleware._scheduler._runs == {}
    assert middleware.execution_contexts == {}


@pytest.mark.asyncio
async def test_later_plan_call_is_validated_before_its_own_interrupt() -> None:
    class _ExitPlanModeTool(_RecordingTool):
        name = "ExitPlanMode"

        def __init__(self, calls: list[tuple[str, Any]]) -> None:
            super().__init__(calls)
            self.validation_count = 0

        def validate_request(self) -> None:
            self.validation_count += 1

    calls: list[tuple[str, Any]] = []
    plan_tool = _ExitPlanModeTool(calls)
    registry = ToolRegistry()
    registry.register(plan_tool)
    model = _ToolBatchModel(
        AIMessage(
            content="",
            tool_calls=[
                {"id": "plan-1", "name": "ExitPlanMode", "args": {"count": 1}},
                {"id": "plan-2", "name": "ExitPlanMode", "args": {"count": 2}},
            ],
        )
    )
    graph = build_birdcode_graph(
        model,
        registry,
        permission_checker=_RecordingChecker(calls),  # type: ignore[arg-type]
        checkpointer=InMemorySaver(),
    )
    config = {"configurable": {"thread_id": "validate-later-plan"}}

    first_pause = await asyncio.wait_for(
        graph.ainvoke({"messages": [HumanMessage(content="run tools")]}, config=config),
        timeout=2,
    )

    assert len(first_pause["__interrupt__"]) == 1
    assert first_pause["__interrupt__"][0].value["request_id"] == "plan-1"
    assert plan_tool.validation_count == 1

    second_pause = await asyncio.wait_for(
        graph.ainvoke(Command(resume={"approved": True}), config=config),
        timeout=2,
    )

    assert len(second_pause["__interrupt__"]) == 1
    assert second_pause["__interrupt__"][0].value["request_id"] == "plan-2"
    assert plan_tool.validation_count == 2


@pytest.mark.asyncio
async def test_later_invalid_plan_call_returns_error_without_interrupt() -> None:
    class _ExitPlanModeTool(_RecordingTool):
        name = "ExitPlanMode"

        def __init__(self, calls: list[tuple[str, Any]]) -> None:
            super().__init__(calls)
            self.validation_count = 0

        def validate_request(self) -> ToolResult | None:
            self.validation_count += 1
            if self.validation_count == 2:
                return ToolResult("second plan is invalid", is_error=True)
            return None

    calls: list[tuple[str, Any]] = []
    plan_tool = _ExitPlanModeTool(calls)
    registry = ToolRegistry()
    registry.register(plan_tool)
    model = _ToolBatchModel(
        AIMessage(
            content="",
            tool_calls=[
                {"id": "plan-1", "name": "ExitPlanMode", "args": {"count": 1}},
                {"id": "plan-2", "name": "ExitPlanMode", "args": {"count": 2}},
            ],
        )
    )
    graph = build_birdcode_graph(
        model,
        registry,
        permission_checker=_RecordingChecker(calls),  # type: ignore[arg-type]
        checkpointer=InMemorySaver(),
    )
    config = {"configurable": {"thread_id": "reject-later-plan"}}

    first_pause = await graph.ainvoke(
        {"messages": [HumanMessage(content="run tools")]}, config=config
    )
    result = await graph.ainvoke(Command(resume={"approved": True}), config=config)

    assert len(first_pause["__interrupt__"]) == 1
    assert "__interrupt__" not in result
    assert plan_tool.validation_count == 2
    plan_result = next(
        message
        for message in result["messages"]
        if isinstance(message, ToolMessage) and message.tool_call_id == "plan-2"
    )
    assert plan_result.status == "error"
    assert plan_result.content == "second plan is invalid"


@pytest.mark.asyncio
async def test_early_interrupt_resumes_later_tool_with_a_rebuilt_graph() -> None:
    class _ExitPlanModeTool(_RecordingTool):
        name = "ExitPlanMode"

    calls: list[tuple[str, Any]] = []
    registry = ToolRegistry()
    registry.register(_ExitPlanModeTool(calls))
    registry.register(_RecordingTool(calls))
    model = _ToolBatchModel(
        AIMessage(
            content="",
            tool_calls=[
                {"id": "plan", "name": "ExitPlanMode", "args": {"count": 1}},
                {"id": "record", "name": "Record", "args": {"count": 2}},
            ],
        )
    )
    checkpointer = InMemorySaver()
    config = {"configurable": {"thread_id": "rebuilt-early-interrupt"}}
    graph = build_birdcode_graph(
        model,
        registry,
        permission_checker=_RecordingChecker(calls),  # type: ignore[arg-type]
        checkpointer=checkpointer,
    )

    paused = await asyncio.wait_for(
        graph.ainvoke({"messages": [HumanMessage(content="run tools")]}, config=config),
        timeout=2,
    )
    rebuilt_graph = build_birdcode_graph(
        model,
        registry,
        permission_checker=_RecordingChecker(calls),  # type: ignore[arg-type]
        checkpointer=checkpointer,
    )
    resumed = await asyncio.wait_for(
        rebuilt_graph.ainvoke(Command(resume={"approved": True}), config=config),
        timeout=2,
    )

    assert len(paused["__interrupt__"]) == 1
    assert resumed["messages"][-1].content == "done"
    assert [value[0] for event, value in calls if event == "execute"] == [2]


@pytest.mark.asyncio
async def test_tool_event_does_not_duplicate_unbounded_tool_output() -> None:
    class _LargeOutputTool(_RecordingTool):
        async def execute_authorized(self, params, context=None) -> ToolResult:
            return ToolResult("x" * 5000)

    registry = ToolRegistry()
    registry.register(_LargeOutputTool([]))

    update = await BirdCodeSecureToolNode(registry)({"messages": [_tool_call()]})

    assert len(update["messages"][0].content) == 5000
    event = update["tool_events"][0]
    assert "output" not in event
    assert event["output_preview"] == "x" * 1000


class _RaisingChecker(_RecordingChecker):
    def __init__(self, calls: list[tuple[str, Any]], *, fail_on: int) -> None:
        super().__init__(calls)
        self.fail_on = fail_on

    def check(self, tool: Tool, arguments: dict[str, Any]) -> Decision:
        decision = super().check(tool, arguments)
        if sum(name == "permission" for name, _ in self.calls) == self.fail_on:
            raise ValueError("embedded null byte")
        return decision


@pytest.mark.asyncio
@pytest.mark.parametrize("fail_on", [1, 2], ids=["prepare", "revalidate"])
async def test_secure_tool_node_rejects_call_when_permission_check_raises(
    fail_on: int,
) -> None:
    calls: list[tuple[str, Any]] = []
    registry = ToolRegistry()
    registry.register(_RecordingTool(calls))
    node = BirdCodeSecureToolNode(
        registry,
        permission_checker=_RaisingChecker(calls, fail_on=fail_on),  # type: ignore[arg-type]
    )

    update = await node({"messages": [_tool_call()]})

    assert "execute" not in [name for name, _ in calls]
    message = update["messages"][0]
    assert isinstance(message, ToolMessage)
    assert message.tool_call_id == "call-1"
    assert message.status == "error"
    assert "permission check failed" in str(message.content)
    assert "embedded null byte" in str(message.content)
