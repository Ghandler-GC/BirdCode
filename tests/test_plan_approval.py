from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import BaseModel

from birdcode.conversation import ConversationManager
from birdcode.langgraph_runtime.agent import LangChainRuntimeAgent
from birdcode.line_terminal import LineTerminalRunner
from birdcode.permissions import (
    DangerousCommandDetector,
    PathSandbox,
    PermissionChecker,
    PermissionMode,
    RuleEngine,
)
from birdcode.runtime.events import PlanApprovalRequest, StreamText, ToolResultEvent
from birdcode.tools import ToolRegistry
from birdcode.tools.base import Tool, ToolResult
from birdcode.tools.exit_plan_mode import ExitPlanModeTool


class _PlanAgent:
    def __init__(self) -> None:
        self.registry = SimpleNamespace(get=lambda _name: None)
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.permission_mode = PermissionMode.PLAN
        self.permission_checker = None
        self.session_id = "plan-session"
        self.file_history = None
        self.plan_responses: list[tuple[str, PermissionMode | None]] = []
        self.feedback: list[str] = []

    def submit_plan_approval(
        self,
        request_id: str,
        permission_mode: PermissionMode | None,
        feedback: str = "",
    ) -> None:
        self.plan_responses.append((request_id, permission_mode))
        self.feedback.append(feedback)


class _WriteParams(BaseModel):
    value: int


class _WriteTool(Tool):
    name = "Write"
    description = "write a value"
    params_model = _WriteParams
    category = "write"

    def __init__(self, calls: list[int]) -> None:
        self.calls = calls

    async def execute(self, params: BaseModel) -> ToolResult:
        assert isinstance(params, _WriteParams)
        self.calls.append(params.value)
        return ToolResult(f"wrote:{params.value}")


class _PlanContentParams(BaseModel):
    content: str


class _PlanContentTool(Tool):
    name = "WritePlan"
    description = "write the current plan"
    params_model = _PlanContentParams
    category = "read"

    def __init__(self, path: Path, writes: list[str]) -> None:
        self.path = path
        self.writes = writes

    async def execute(self, params: BaseModel) -> ToolResult:
        assert isinstance(params, _PlanContentParams)
        self.path.write_text(params.content, encoding="utf-8")
        self.writes.append(params.content)
        return ToolResult("plan written")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("answer", "expected_mode"),
    [
        ("1", PermissionMode.ACCEPT_EDITS),
        ("acceptEdits", PermissionMode.ACCEPT_EDITS),
        ("2", PermissionMode.DEFAULT),  # the mode before plan mode; default when unknown
        ("3", PermissionMode.BYPASS),
        ("bypassPermissions", PermissionMode.BYPASS),
        ("dontAsk", PermissionMode.DONT_ASK),
        ("cancel", None),
        (None, None),
    ],
)
async def test_line_plan_approval_uses_shared_permission_modes(
    answer: str | None, expected_mode: PermissionMode | None
) -> None:
    agent = _PlanAgent()
    runner = LineTerminalRunner(agent, input_fn=lambda _prompt: answer)  # type: ignore[arg-type]
    event = PlanApprovalRequest("plan-request", "plan.md", "Write the feature")

    await runner._approve_plan(event)

    assert agent.plan_responses == [("plan-request", expected_mode)]


@pytest.mark.asyncio
@pytest.mark.parametrize("before", ["default", "acceptEdits", "bypassPermissions"])
async def test_line_plan_approval_can_return_to_the_mode_before_plan(before: str) -> None:
    agent = _PlanAgent()
    prompts: list[str] = []

    def read_input(prompt: str) -> str:
        prompts.append(prompt)
        return "2"

    runner = LineTerminalRunner(agent, input_fn=read_input)  # type: ignore[arg-type]
    runner._permission_mode_before_plan = before

    await runner._approve_plan(PlanApprovalRequest("plan-request", "plan.md", "Write the feature"))

    assert f"back to {before}" in prompts[0]
    assert agent.plan_responses == [("plan-request", PermissionMode(before))]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("answers", "expected_feedback"),
    [(["4", "第二步改用 Redis"], "第二步改用 Redis"), (["4", ""], ""), (["keep", None], "")],
)
async def test_line_plan_approval_can_keep_planning_with_feedback(
    answers: list[str | None], expected_feedback: str
) -> None:
    agent = _PlanAgent()
    replies = iter(answers)
    prompts: list[str] = []

    def read_input(prompt: str) -> str | None:
        prompts.append(prompt)
        return next(replies)

    runner = LineTerminalRunner(agent, input_fn=read_input)  # type: ignore[arg-type]

    await runner._approve_plan(PlanApprovalRequest("plan-request", "plan.md", "Write the feature"))

    assert "[4]" in prompts[0] and "keep planning" in prompts[0]
    assert "dontAsk" not in prompts[0]  # it cannot run tests, so it is no longer offered
    assert agent.plan_responses == [("plan-request", None)]
    assert agent.feedback == [expected_feedback]


@pytest.mark.asyncio
async def test_line_plan_approval_warns_about_bypass_scope() -> None:
    prompts: list[str] = []

    def read_input(prompt: str) -> str:
        prompts.append(prompt)
        return "cancel"

    runner = LineTerminalRunner(_PlanAgent(), input_fn=read_input)  # type: ignore[arg-type]

    await runner._approve_plan(
        PlanApprovalRequest("plan-request", "plan.md", "Write the feature")
    )

    assert "bypassPermissions" in prompts[0]
    assert "bypasses permission rules and sandbox restrictions" in prompts[0]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "permission_mode", [PermissionMode.DONT_ASK, PermissionMode.BYPASS]
)
async def test_runtime_applies_plan_permission_mode_before_resuming(
    permission_mode: PermissionMode,
) -> None:
    checker = SimpleNamespace(
        mode=PermissionMode.PLAN,
        plan_file_path="plan.md",
        sandbox_manager=None,
    )
    runtime = LangChainRuntimeAgent(
        registry=ToolRegistry(),
        protocol="anthropic",
        permission_checker=checker,  # type: ignore[arg-type]
    )
    future = asyncio.get_running_loop().create_future()
    runtime._pending_responses["plan-request"] = future

    runtime.submit_plan_approval("plan-request", permission_mode)

    assert runtime.permission_mode is permission_mode
    assert checker.mode is permission_mode
    assert await future == {
        "approved": True,
        "permission_mode": permission_mode.value,
    }


@pytest.mark.asyncio
async def test_runtime_plan_cancellation_stays_in_plan_mode() -> None:
    checker = SimpleNamespace(
        mode=PermissionMode.PLAN,
        plan_file_path="plan.md",
        sandbox_manager=None,
    )
    runtime = LangChainRuntimeAgent(
        registry=ToolRegistry(),
        protocol="anthropic",
        permission_checker=checker,  # type: ignore[arg-type]
    )
    future = asyncio.get_running_loop().create_future()
    runtime._pending_responses["plan-request"] = future

    runtime.submit_plan_approval("plan-request", None)

    assert runtime.permission_mode is PermissionMode.PLAN
    assert checker.mode is PermissionMode.PLAN
    assert await future == {"approved": False, "feedback": ""}


@pytest.mark.asyncio
async def test_runtime_keeps_plan_mode_and_passes_feedback() -> None:
    runtime = LangChainRuntimeAgent(registry=ToolRegistry(), protocol="anthropic")
    runtime.set_permission_mode(PermissionMode.PLAN)
    future = asyncio.get_running_loop().create_future()
    runtime._pending_responses["plan-request"] = future

    runtime.submit_plan_approval("plan-request", None, feedback="第二步改用 Redis")

    assert runtime.permission_mode is PermissionMode.PLAN
    assert await future == {"approved": False, "feedback": "第二步改用 Redis"}


@pytest.mark.asyncio
async def test_runtime_rejects_plan_as_the_execution_mode() -> None:
    runtime = LangChainRuntimeAgent(
        registry=ToolRegistry(),
        protocol="anthropic",
    )
    runtime.set_permission_mode(PermissionMode.PLAN)
    future = asyncio.get_running_loop().create_future()
    runtime._pending_responses["plan-request"] = future

    with pytest.raises(ValueError, match="plan mode"):
        runtime.submit_plan_approval("plan-request", PermissionMode.PLAN)

    assert runtime.permission_mode is PermissionMode.PLAN
    assert future.done() is False


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", [PermissionMode.DEFAULT, PermissionMode.ACCEPT_EDITS])
async def test_runtime_executes_an_approved_plan_in_ordinary_modes(mode: PermissionMode) -> None:
    runtime = LangChainRuntimeAgent(registry=ToolRegistry(), protocol="anthropic")
    runtime.set_permission_mode(PermissionMode.PLAN)
    future = asyncio.get_running_loop().create_future()
    runtime._pending_responses["plan-request"] = future

    runtime.submit_plan_approval("plan-request", mode)

    assert runtime.permission_mode is mode
    assert await future == {"approved": True, "permission_mode": mode.value}


@pytest.mark.asyncio
async def test_plan_approval_reads_plan_after_preceding_tool_finishes(
    tmp_path: Path,
) -> None:
    class _WriteThenExitModel:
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
                        {
                            "id": "write-plan",
                            "name": "WritePlan",
                            "args": {"content": "NEW PLAN"},
                        },
                        {"id": "exit-plan", "name": "ExitPlanMode", "args": {}},
                    ],
                )
            return AIMessage(content="done")

    writes: list[str] = []
    registry = ToolRegistry()
    runtime = LangChainRuntimeAgent(
        model=_WriteThenExitModel(),
        registry=registry,
        protocol="anthropic",
        checkpointer=InMemorySaver(),
        work_dir=str(tmp_path),
        session_id="ordered-plan-approval",
    )
    runtime.set_permission_mode(PermissionMode.PLAN)
    plan_path = runtime._get_plan_path()
    plan_path.write_text("OLD PLAN", encoding="utf-8")
    registry.register(_PlanContentTool(plan_path, writes))
    registry.register(
        ExitPlanModeTool(
            is_plan_mode=lambda: runtime.plan_mode,
            plan_exists=plan_path.exists,
        )
    )
    conversation = ConversationManager()
    conversation.add_user_message("finish the plan")

    approvals: list[tuple[str, list[str]]] = []
    plan_results: list[ToolResultEvent] = []
    async for event in runtime.run(conversation):
        if isinstance(event, PlanApprovalRequest):
            approvals.append((event.plan_content, list(writes)))
            runtime.submit_plan_approval(event.request_id, PermissionMode.DONT_ASK)
        elif isinstance(event, ToolResultEvent) and event.tool_name == "ExitPlanMode":
            plan_results.append(event)

    assert approvals == [("NEW PLAN", ["NEW PLAN"])]
    assert writes == ["NEW PLAN"]
    assert plan_path.read_text(encoding="utf-8") == "NEW PLAN"
    assert len(plan_results) == 1
    assert plan_results[0].is_error is False
    assert plan_results[0].output.startswith("Plan approved. Continue with implementation.")
    # Execution starts by turning the plan into a tracked checklist.
    assert "TodoWrite" in plan_results[0].output


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("start_in_plan_mode", "create_plan", "expected_error"),
    [
        (False, True, "You are not in plan mode"),
        (True, False, "No plan file found"),
    ],
)
async def test_exit_plan_mode_checks_preconditions_before_requesting_approval(
    tmp_path: Path,
    start_in_plan_mode: bool,
    create_plan: bool,
    expected_error: str,
) -> None:
    class _ExitModel:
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
                        {"id": "exit-plan", "name": "ExitPlanMode", "args": {}}
                    ],
                )
            return AIMessage(content="done")

    registry = ToolRegistry()
    runtime = LangChainRuntimeAgent(
        model=_ExitModel(),
        registry=registry,
        protocol="anthropic",
        checkpointer=InMemorySaver(),
        work_dir=str(tmp_path),
        session_id=f"plan-precondition-{start_in_plan_mode}-{create_plan}",
    )
    if start_in_plan_mode:
        runtime.set_permission_mode(PermissionMode.PLAN)
    plan_path = runtime._get_plan_path()
    if create_plan:
        plan_path.write_text("PLAN", encoding="utf-8")
    registry.register(
        ExitPlanModeTool(
            is_plan_mode=lambda: runtime.plan_mode,
            plan_exists=plan_path.exists,
        )
    )
    conversation = ConversationManager()
    conversation.add_user_message("exit plan mode")

    approval_requests = 0
    results: list[ToolResultEvent] = []
    async for event in runtime.run(conversation):
        if isinstance(event, PlanApprovalRequest):
            approval_requests += 1
            runtime.submit_interrupt_response(event.request_id, {"approved": False})
        elif isinstance(event, ToolResultEvent):
            results.append(event)

    assert approval_requests == 0
    assert any(result.is_error and expected_error in result.output for result in results)


@pytest.mark.asyncio
async def test_dont_ask_plan_approval_allows_following_write(tmp_path) -> None:
    class _PlanThenWriteModel:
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
                        {"id": "exit-plan", "name": "ExitPlanMode", "args": {}}
                    ],
                )
            if self.invocations == 2:
                return AIMessage(
                    content="",
                    tool_calls=[{"id": "write", "name": "Write", "args": {"value": 7}}],
                )
            return AIMessage(content="done")

    calls: list[int] = []
    registry = ToolRegistry()
    registry.register(ExitPlanModeTool())
    registry.register(_WriteTool(calls))
    checker = PermissionChecker(
        detector=DangerousCommandDetector(),
        sandbox=PathSandbox(str(tmp_path)),
        rule_engine=RuleEngine(),
        mode=PermissionMode.PLAN,
    )
    runtime = LangChainRuntimeAgent(
        model=_PlanThenWriteModel(),
        registry=registry,
        protocol="anthropic",
        permission_checker=checker,
        checkpointer=InMemorySaver(),
        work_dir=str(tmp_path),
        session_id="approved-plan-write",
    )
    conversation = ConversationManager()
    conversation.add_user_message("implement the plan")

    events = []
    async for event in runtime.run(conversation):
        events.append(event)
        if isinstance(event, PlanApprovalRequest):
            runtime.submit_plan_approval(event.request_id, PermissionMode.DONT_ASK)

    assert calls == [7]
    assert runtime.permission_mode is PermissionMode.DONT_ASK
    assert "done" in "".join(
        event.text for event in events if isinstance(event, StreamText)
    )


class _ExitThenReviseModel:
    """Submit the plan, then record what the review told it."""

    def __init__(self) -> None:
        self.invocations = 0
        self.seen: list[str] = []

    def bind(self, **_kwargs):
        return self

    def bind_tools(self, _tools, **_kwargs):
        return self

    async def ainvoke(self, messages, **_kwargs):
        self.invocations += 1
        if self.invocations == 1:
            return AIMessage(content="", tool_calls=[{"id": "exit-plan", "name": "ExitPlanMode", "args": {}}])
        self.seen.append(str(messages[-1].content))
        return AIMessage(content="revising")


@pytest.mark.asyncio
@pytest.mark.parametrize("feedback", ["第二步改用 Redis", ""])
async def test_rejected_plan_returns_feedback_and_stays_in_plan_mode(tmp_path: Path, feedback: str) -> None:
    model = _ExitThenReviseModel()
    registry = ToolRegistry()
    runtime = LangChainRuntimeAgent(
        model=model,
        registry=registry,
        protocol="anthropic",
        checkpointer=InMemorySaver(),
        work_dir=str(tmp_path),
        session_id=f"keep-planning-{bool(feedback)}",
    )
    runtime.set_permission_mode(PermissionMode.PLAN)
    plan_path = runtime._get_plan_path()
    plan_path.write_text("PLAN", encoding="utf-8")
    registry.register(ExitPlanModeTool(is_plan_mode=lambda: runtime.plan_mode, plan_exists=plan_path.exists))
    conversation = ConversationManager()
    conversation.add_user_message("plan it")

    results: list[ToolResultEvent] = []
    async for event in runtime.run(conversation):
        if isinstance(event, PlanApprovalRequest):
            runtime.submit_plan_approval(event.request_id, None, feedback=feedback)
        elif isinstance(event, ToolResultEvent):
            results.append(event)

    assert runtime.permission_mode is PermissionMode.PLAN
    output = results[-1].output
    assert results[-1].is_error is False
    assert "plan mode" in output
    if feedback:
        assert feedback in output and "ExitPlanMode again" in output
    else:
        assert "end your turn" in output
    assert model.seen and output in model.seen[0]


@pytest.mark.asyncio
async def test_plan_file_is_writable_on_the_first_plan_mode_turn(tmp_path: Path) -> None:
    # Real-model smoke test: the per-run checker snapshot was taken before the
    # plan path was known, so every plan file write in the first turn was denied.
    class _WriteFileParams(BaseModel):
        file_path: str
        content: str

    class _WriteFile(Tool):
        name = "WriteFile"
        description = "write a file"
        params_model = _WriteFileParams
        category = "write"

        def __init__(self) -> None:
            self.paths: list[str] = []

        async def execute(self, params: BaseModel) -> ToolResult:
            assert isinstance(params, _WriteFileParams)
            self.paths.append(params.file_path)
            return ToolResult("written")

    class _WritePlanModel:
        def __init__(self) -> None:
            self.invocations = 0
            self.plan_path = ""

        def bind(self, **_kwargs):
            return self

        def bind_tools(self, _tools, **_kwargs):
            return self

        async def ainvoke(self, _messages, **_kwargs):
            self.invocations += 1
            if self.invocations == 1:
                return AIMessage(
                    content="",
                    tool_calls=[{"id": "w", "name": "WriteFile", "args": {"file_path": self.plan_path, "content": "# Plan"}}],
                )
            return AIMessage(content="done")

    writer = _WriteFile()
    registry = ToolRegistry()
    registry.register(writer)
    checker = PermissionChecker(
        detector=DangerousCommandDetector(),
        sandbox=PathSandbox(str(tmp_path)),
        rule_engine=RuleEngine(),
        mode=PermissionMode.DEFAULT,
    )
    model = _WritePlanModel()
    runtime = LangChainRuntimeAgent(
        model=model,
        registry=registry,
        protocol="anthropic",
        permission_checker=checker,
        checkpointer=InMemorySaver(),
        work_dir=str(tmp_path),
        session_id="first-plan-turn",
    )
    runtime.set_permission_mode(PermissionMode.PLAN)
    model.plan_path = str(tmp_path / ".birdcode" / "plans" / "plan-first-plan-turn.md")
    conversation = ConversationManager()
    conversation.add_user_message("plan it")

    results = [event async for event in runtime.run(conversation) if isinstance(event, ToolResultEvent)]

    assert results and not results[0].is_error, results[0].output
    assert writer.paths == [model.plan_path]
