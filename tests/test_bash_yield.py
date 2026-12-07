"""A slow Bash command hands its output back and keeps running, like Codex.

Before, a Bash call without ``timeout`` waited for the command forever, so a
slow or hung test suite blocked the agent until an outer deadline killed the
whole run and its edits. Now a command still running after ``yield_seconds``
returns its output so far and a task ID; ProcessOutput waits for it and
reports its exit code, and the turn evidence counts that exit code.
"""

from __future__ import annotations

import asyncio
import json
import os
import platform
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from birdcode.agents.parser import AgentDef
from birdcode.agents.tool_filter import resolve_agent_tools
from birdcode.config import LoopGuardConfig
from birdcode.langgraph_runtime.loop_guard import find_reminder
from birdcode.runtime.cancellation import CancellationStatus
from birdcode.runtime.turn_evidence import (
    UNKNOWN,
    VERIFIED,
    TurnEvidenceRecorder,
)
from birdcode.sandbox import SandboxExecutor, SandboxPolicy
from birdcode.sandbox.policy import SandboxMode
from birdcode.skills.executor import filter_tool_registry
from birdcode.tools import ToolRegistry, create_default_registry
from birdcode.tools.base import ToolExecutionContext
from birdcode.tools.bash import Bash, Params
from birdcode.tools.process import OutputParams, ProcessOutput, ProcessStop

pytestmark = pytest.mark.skipif(os.name == "nt", reason="uses POSIX shell commands")


def _context(tmp_path: Path, policy: SandboxPolicy | None = None) -> ToolExecutionContext:
    return ToolExecutionContext.from_environment(
        {"PATH": os.environ.get("PATH", "")},
        working_directory=str(tmp_path),
        sandbox_policy=policy or SandboxPolicy.unrestricted(tmp_path),
    )


def _tools(executor: SandboxExecutor | None = None) -> tuple[Bash, ProcessOutput]:
    bash = Bash("bash", process_executor=executor or SandboxExecutor())
    return bash, ProcessOutput(bash.process_task_manager)


# --- a command that finishes in time looks exactly as before ------------------


@pytest.mark.asyncio
async def test_a_quick_command_returns_its_result_and_leaves_no_task(tmp_path: Path) -> None:
    bash, _ = _tools()
    result = await bash.execute_authorized(
        Params(command="echo out; echo err >&2; exit 3"), _context(tmp_path)
    )

    # Same shape as a foreground run, including the log-path line.
    assert result.output.startswith("Exit code: 3\nSTDOUT:\nout\n\nSTDERR:\nerr\n\n[Output logs: ")
    assert (result.is_error, result.exit_code, result.outcome) == (True, 3, None)
    assert bash.process_task_manager.list_tasks() == []


# --- a slow command yields and keeps running ---------------------------------


@pytest.mark.asyncio
async def test_a_slow_command_yields_and_process_output_reports_its_exit(
    tmp_path: Path,
) -> None:
    bash, output = _tools()
    context = _context(tmp_path)

    started = time.monotonic()
    result = await bash.execute_authorized(
        Params(command="echo alpha; sleep 2; echo omega; exit 4", yield_seconds=1),
        context,
    )
    assert time.monotonic() - started < 1.9
    assert result.outcome == "running"
    assert (result.is_error, result.exit_code) == (False, None)
    assert "alpha" in result.output and "omega" not in result.output
    task_id = result.output.split("task_id=")[1].split(")")[0]

    waited = await output.execute_authorized(
        OutputParams(process_id=task_id, wait_seconds=10), context
    )
    assert waited.output.startswith("Status: exited with code 4")
    # Only what the model has not seen yet.
    assert "omega" in waited.output and "alpha" not in waited.output
    assert (waited.is_error, waited.exit_code, waited.outcome) == (True, 4, None)


@pytest.mark.asyncio
async def test_waiting_returns_early_and_reports_a_running_task(tmp_path: Path) -> None:
    bash, output = _tools()
    context = _context(tmp_path)
    result = await bash.execute_authorized(
        Params(command="sleep 30", yield_seconds=1), context
    )
    task_id = result.output.split("task_id=")[1].split(")")[0]

    started = time.monotonic()
    waited = await output.execute_authorized(
        OutputParams(process_id=task_id, wait_seconds=1), context
    )
    assert 0.8 < time.monotonic() - started < 5
    assert waited.output.startswith("Status: running for")
    assert waited.outcome == "running" and waited.exit_code is None

    stopped = await ProcessStop(bash.process_task_manager).execute_authorized(
        type("P", (), {"process_id": task_id})(), context
    )
    assert stopped.is_error is False
    final = await output.execute_authorized(OutputParams(process_id=task_id), context)
    assert final.outcome == "unknown" and "unconfirmed" in final.output


@pytest.mark.asyncio
async def test_an_explicit_timeout_still_waits_and_stops_the_command(tmp_path: Path) -> None:
    bash, _ = _tools()
    started = time.monotonic()
    result = await bash.execute_authorized(
        Params(command="sleep 30", timeout=2, yield_seconds=1), _context(tmp_path)
    )
    assert time.monotonic() - started >= 1.9
    assert "timed out after 2s" in result.output
    assert result.outcome == "unknown"
    assert bash.process_task_manager.active_tasks == []


@pytest.mark.asyncio
async def test_interrupting_the_wait_stops_the_process_tree(tmp_path: Path) -> None:
    bash, _ = _tools()
    marker = tmp_path / "survived"
    call = asyncio.create_task(
        bash.execute_authorized(
            Params(command=f"sleep 2; touch {marker}", yield_seconds=10),
            _context(tmp_path),
        )
    )
    await asyncio.sleep(0.5)
    call.cancel()
    with pytest.raises(asyncio.CancelledError):
        await call

    assert bash.last_cancellation is not None
    assert bash.last_cancellation.status is CancellationStatus.CONFIRMED
    assert bash.process_task_manager.active_tasks == []
    await asyncio.sleep(2.5)
    assert not marker.exists()


@pytest.mark.asyncio
async def test_large_output_shows_new_bytes_and_points_to_the_logs(tmp_path: Path) -> None:
    bash, output = _tools()
    context = _context(tmp_path)
    # 200 KiB, more than the 64 KiB a task keeps in memory per stream.
    result = await bash.execute_authorized(
        Params(command="sleep 1.5; head -c 204800 /dev/zero | tr '\\0' x", yield_seconds=1),
        context,
    )
    task_id = result.output.split("task_id=")[1].split(")")[0]
    waited = await output.execute_authorized(
        OutputParams(process_id=task_id, wait_seconds=10), context
    )
    assert "earlier bytes not shown" in waited.output
    assert waited.exit_code == 0


# --- the turn evidence counts the exit code ProcessOutput reports -------------


@pytest.mark.asyncio
async def test_a_check_still_running_is_unconfirmed_until_its_exit_code_arrives(
    tmp_path: Path,
) -> None:
    commands = {"t1": "python -m pytest -q"}
    recorder = TurnEvidenceRecorder(tmp_path, use_git=False, process_commands=commands.get)
    recorder.record_call("1", "EditFile", {"file_path": "app.py"})
    await recorder.record_result("1", "EditFile", is_error=False)

    recorder.record_call("2", "Bash", {"command": "python -m pytest -q"})
    await recorder.record_result("2", "Bash", is_error=False, outcome="running")
    evidence = recorder.evidence()
    assert evidence.status == UNKNOWN
    assert "仍在后台运行" in evidence.render()
    assert "ProcessOutput" in evidence.continuation_prompt()

    recorder.record_call("3", "ProcessOutput", {"process_id": "t1", "wait_seconds": 60})
    await recorder.record_result("3", "ProcessOutput", is_error=False, outcome="running")
    assert recorder.evidence().status == UNKNOWN

    recorder.record_call("4", "ProcessOutput", {"process_id": "t1", "wait_seconds": 60})
    await recorder.record_result("4", "ProcessOutput", is_error=False, exit_code=0)
    assert recorder.evidence().status == VERIFIED


@pytest.mark.asyncio
async def test_the_agent_links_process_output_to_the_original_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from langgraph.checkpoint.memory import InMemorySaver

    from birdcode.conversation import ConversationManager
    from birdcode.langgraph_runtime.agent import LangChainRuntimeAgent
    from birdcode.runtime.events import TurnEvidenceEvent

    registry = create_default_registry(shell_dialect="bash")
    check = "sleep 2 && python -m compileall -q ."
    # Many systems only have python3 on PATH; the running interpreter's
    # directory always has python (a virtual environment's bin does).
    monkeypatch.setenv(
        "PATH", f"{Path(sys.executable).parent}{os.pathsep}{os.environ.get('PATH', '')}"
    )

    class Script:
        def __init__(self) -> None:
            self.calls: list[list[Any]] = []

        def bind(self, **kwargs: Any) -> Script:
            return self

        def bind_tools(self, tools: Any, **kwargs: Any) -> Script:
            return self

        async def ainvoke(self, messages: list[Any], **kwargs: Any) -> AIMessage:
            self.calls.append(list(messages))
            step = len(self.calls)
            if step == 1:
                reply = _call("WriteFile", {"file_path": str(tmp_path / "a.py"), "content": "x = 1\n"}, "c1")
            elif step == 2:
                reply = _call("Bash", {"command": check, "yield_seconds": 1}, "c2")
            elif step == 3:
                text = str(messages[-1].content)
                task_id = text.split("task_id=")[1].split(")")[0]
                reply = _call("ProcessOutput", {"process_id": task_id, "wait_seconds": 30}, "c3")
            else:
                reply = AIMessage(content="done")
            return reply.model_copy(
                update={"usage_metadata": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2}}
            )

    agent = LangChainRuntimeAgent(
        model=Script(),
        registry=registry,
        protocol="anthropic",
        checkpointer=InMemorySaver(),
        session_id="yield",
        work_dir=str(tmp_path),
        completion_check="annotate",
    )
    conversation = ConversationManager()
    conversation.add_user_message("write a.py and check it")
    try:
        events = [event async for event in agent.run(conversation)]
    finally:
        await agent.close()
        await registry.get("Bash").process_task_manager.shutdown()

    evidence = [e for e in events if isinstance(e, TurnEvidenceEvent)]
    assert evidence, "no evidence event"
    assert evidence[-1].evidence.status == VERIFIED
    assert evidence[-1].evidence.checks[-1].command == check


def _call(name: str, args: dict[str, Any], call_id: str) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"id": call_id, "name": name, "args": args}])


# --- waiting repeatedly is not a loop ----------------------------------------


@pytest.mark.asyncio
async def test_repeated_waits_on_a_running_task_are_not_a_repeat(tmp_path: Path) -> None:
    bash, output = _tools()
    context = _context(tmp_path)
    result = await bash.execute_authorized(
        Params(command="sleep 30", yield_seconds=1), context
    )
    task_id = result.output.split("task_id=")[1].split(")")[0]
    arguments = {"process_id": task_id, "wait_seconds": 1}
    messages: list[Any] = [HumanMessage("run the tests")]
    try:
        for index in range(6):
            waited = await output.execute_authorized(OutputParams(**arguments), context)
            call_id = f"w{index}"
            messages.append(_call("ProcessOutput", arguments, call_id))
            messages.append(ToolMessage(waited.output, tool_call_id=call_id, name="ProcessOutput"))
    finally:
        await bash.process_task_manager.shutdown()

    assert find_reminder(messages, LoopGuardConfig()) is None


# --- every tool set with Bash can read and stop yielded commands --------------


def _registry() -> ToolRegistry:
    return create_default_registry(shell_dialect="bash")


def test_an_agent_allowed_bash_also_gets_process_output_and_stop() -> None:
    definition = AgentDef(agent_type="t", when_to_use="", tools=["Bash", "ReadFile"], source="project")
    names = {tool.name for tool in resolve_agent_tools(_registry(), definition).list_tools()}
    assert {"Bash", "ProcessOutput", "ProcessStop"} <= names
    assert "ProcessList" not in names

    blocked = AgentDef(
        agent_type="t", when_to_use="", tools=["Bash"], disallowed_tools=["ProcessStop"],
        source="project",
    )
    names = {tool.name for tool in resolve_agent_tools(_registry(), blocked).list_tools()}
    assert "ProcessOutput" in names and "ProcessStop" not in names


def test_a_skill_allowed_bash_also_gets_process_output_and_stop() -> None:
    names = {tool.name for tool in filter_tool_registry(_registry(), ["Bash"]).list_tools()}
    assert {"Bash", "ProcessOutput", "ProcessStop"} <= names


# --- a yielded command stays inside the OS sandbox ---------------------------


@pytest.mark.asyncio
async def test_a_yielded_command_still_runs_inside_bubblewrap(tmp_path: Path) -> None:
    if platform.system() != "Linux" or shutil.which("bwrap") is None:
        pytest.skip("live bubblewrap integration requires Linux and bwrap")
    from birdcode.sandbox import BubblewrapBackend

    # Unprivileged containers cannot mount a fresh /proc; reuse the existing
    # one read-only there. The filesystem rules under test are the same.
    backend = BubblewrapBackend(shutil.which("bwrap"), weaker_nested_proc=True)
    availability = backend.probe()
    if not availability.available:
        pytest.skip(availability.reason)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    policy = SandboxPolicy(
        workspace_roots=(workspace,),
        session_tmp=tmp_path / "session",
        mode=SandboxMode.WORKSPACE_WRITE,
    )
    bash, output = _tools(SandboxExecutor(backend))
    context = _context(workspace, policy)

    result = await bash.execute_authorized(
        Params(
            command=f"sleep 1.5; touch inside; touch {outside}/escaped",
            yield_seconds=1,
        ),
        context,
    )
    assert result.outcome == "running"
    task_id = result.output.split("task_id=")[1].split(")")[0]
    waited = await output.execute_authorized(
        OutputParams(process_id=task_id, wait_seconds=10), context
    )

    assert waited.exit_code not in (None, 0), waited.output
    assert (workspace / "inside").exists()
    assert not (outside / "escaped").exists()
    assert json.dumps(waited.output)  # output is plain text
