"""Evidence-based completion: the runtime, not the model, says what was checked.

A turn's evidence is built only from tool calls the runtime executed: which
files changed, which checks ran after the last change and with what exit code,
and which calls failed or have an unconfirmed outcome. The footer, the
``require`` completion check, ``turn_end`` hooks, the team board and the
evaluation report all read that record.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import BaseModel

from evals.agent import scoring
from birdcode.conversation import ConversationManager
from birdcode.hooks import HookContext, HookEngine
from birdcode.hooks.engine import _block_reason
from birdcode.hooks.loader import load_hooks
from birdcode.hooks.models import Action, ActionResult, Hook
from birdcode.langgraph_runtime.agent import LangChainRuntimeAgent
from birdcode.runtime.event_log import JsonlEventWriter
from birdcode.runtime.events import LoopComplete, ToolResultEvent, TurnEvidenceEvent
from birdcode.runtime.turn_evidence import (
    FAILED,
    NO_CHANGE,
    UNKNOWN,
    UNVERIFIED,
    VERIFIED,
    TurnEvidence,
    TurnEvidenceRecorder,
    current_turn_evidence,
    turn_evidence_notice,
)
from birdcode.sandbox import ProcessResult, SandboxPolicy
from birdcode.teams.manager import TeamManager
from birdcode.teams.shared_task import SharedTaskStore
from birdcode.tools import ToolRegistry
from birdcode.tools.base import Tool, ToolExecutionContext, ToolResult
from birdcode.tools.lead_team_tools import TeamReviewParams, TeamReviewTool
from birdcode.tools.task_list import TaskListParams, TaskListTool
from birdcode.tools.task_update import TaskUpdateParams, TaskUpdateTool


# ── the recorder decides the status from executed calls ─────────────────


def _recorder(tmp_path: Path) -> TurnEvidenceRecorder:
    return TurnEvidenceRecorder(tmp_path, use_git=False)


async def _edit(recorder: TurnEvidenceRecorder, call_id: str, path: str, **result: Any) -> None:
    recorder.record_call(call_id, "EditFile", {"file_path": path})
    await recorder.record_result(call_id, "EditFile", is_error=result.pop("is_error", False), **result)


async def _shell(recorder: TurnEvidenceRecorder, call_id: str, command: str, **result: Any) -> None:
    recorder.record_call(call_id, "Bash", {"command": command})
    await recorder.record_result(call_id, "Bash", is_error=result.pop("is_error", False), **result)


@pytest.mark.asyncio
async def test_a_turn_that_changes_nothing_has_no_footer(tmp_path: Path) -> None:
    recorder = _recorder(tmp_path)
    await _shell(recorder, "1", "pytest", exit_code=0)

    evidence = recorder.evidence()

    assert evidence.status == NO_CHANGE
    assert evidence.render() == ""


@pytest.mark.asyncio
async def test_a_change_without_a_later_check_is_unverified(tmp_path: Path) -> None:
    recorder = _recorder(tmp_path)
    await _shell(recorder, "1", "pytest", exit_code=0)
    await _edit(recorder, "2", "src/auth.py")

    evidence = recorder.evidence()

    assert evidence.status == UNVERIFIED
    assert evidence.changed_files == ("src/auth.py",)
    assert "改动后没有运行检查" in evidence.render()
    assert not evidence.settled


@pytest.mark.asyncio
async def test_a_passing_check_after_the_change_verifies_it(tmp_path: Path) -> None:
    recorder = _recorder(tmp_path)
    await _edit(recorder, "1", str(tmp_path / "src" / "auth.py"))
    await _shell(recorder, "2", "python -m pytest tests/test_auth.py", exit_code=0)

    evidence = recorder.evidence()

    assert evidence.status == VERIFIED
    assert evidence.changed_files == ("src/auth.py",)
    text = evidence.render()
    assert "退出码 0" in text and "不代表全部功能正确" in text


@pytest.mark.asyncio
async def test_a_failing_check_after_the_change_is_failed(tmp_path: Path) -> None:
    recorder = _recorder(tmp_path)
    await _edit(recorder, "1", "a.py")
    await _shell(recorder, "2", "pytest", exit_code=1, is_error=True)

    evidence = recorder.evidence()

    assert evidence.status == FAILED
    assert "exited with code 1" in evidence.continuation_prompt()


@pytest.mark.asyncio
async def test_a_check_that_timed_out_leaves_the_change_unconfirmed(tmp_path: Path) -> None:
    recorder = _recorder(tmp_path)
    await _edit(recorder, "1", "a.py")
    await _shell(recorder, "2", "pytest", is_error=True, outcome="unknown")

    evidence = recorder.evidence()

    assert evidence.status == UNKNOWN
    assert "结果未确认" in evidence.render()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "command",
    ["python -m pytest -q | tail -3", "pytest -q || true", "pytest -q; echo done"],
)
async def test_a_check_whose_exit_code_is_hidden_does_not_verify(
    tmp_path: Path, command: str
) -> None:
    # The exit code is tail's / true's / echo's: it says nothing about the tests.
    recorder = _recorder(tmp_path)
    await _edit(recorder, "1", "a.py")
    await _shell(recorder, "2", command, exit_code=0)

    evidence = recorder.evidence()

    assert evidence.status == UNKNOWN
    assert not evidence.settled
    assert "掩盖" in evidence.render()
    assert "pipefail" in evidence.continuation_prompt()


@pytest.mark.asyncio
@pytest.mark.parametrize("command", ["cat pytest.ini", "pip install pytest"])
async def test_a_command_that_only_mentions_a_check_does_not_verify(
    tmp_path: Path, command: str
) -> None:
    recorder = _recorder(tmp_path)
    await _edit(recorder, "1", "a.py")
    await _shell(recorder, "2", command, exit_code=0)

    evidence = recorder.evidence()

    assert evidence.status == UNVERIFIED
    assert evidence.checks == ()


@pytest.mark.asyncio
async def test_a_masked_check_survives_the_evidence_round_trip(tmp_path: Path) -> None:
    recorder = _recorder(tmp_path)
    await _edit(recorder, "1", "a.py")
    await _shell(recorder, "2", "pytest | tail -3", exit_code=0)

    restored = TurnEvidence.from_dict(recorder.evidence().to_dict())

    assert restored.status == UNKNOWN
    assert restored.checks[0].outcome == "masked"
    assert "掩盖" in restored.render()


@pytest.mark.asyncio
async def test_only_the_latest_run_of_each_check_counts(tmp_path: Path) -> None:
    recorder = _recorder(tmp_path)
    await _edit(recorder, "1", "a.py")
    await _shell(recorder, "2", "pytest", exit_code=1, is_error=True)
    await _shell(recorder, "3", "pytest", exit_code=0)
    assert recorder.evidence().status == VERIFIED

    await _shell(recorder, "4", "ruff check .", exit_code=1, is_error=True)
    assert recorder.evidence().status == FAILED


@pytest.mark.asyncio
async def test_editing_again_after_the_check_needs_a_new_check(tmp_path: Path) -> None:
    recorder = _recorder(tmp_path)
    await _edit(recorder, "1", "a.py")
    await _shell(recorder, "2", "pytest", exit_code=0)
    await _edit(recorder, "3", "a.py")

    assert recorder.evidence().status == UNVERIFIED


@pytest.mark.asyncio
async def test_documentation_only_changes_need_no_check(tmp_path: Path) -> None:
    recorder = _recorder(tmp_path)
    await _edit(recorder, "1", "README.md")

    assert recorder.evidence().status == NO_CHANGE


@pytest.mark.asyncio
async def test_failed_refused_and_unconfirmed_calls_are_listed(tmp_path: Path) -> None:
    recorder = _recorder(tmp_path)
    await _edit(recorder, "1", "a.py", is_error=True)
    await _shell(recorder, "2", "rm -rf build", executed=False)
    await _shell(recorder, "3", "make install", is_error=True, outcome="unknown")

    evidence = recorder.evidence()

    assert evidence.status == NO_CHANGE
    text = evidence.render()
    assert "EditFile a.py 失败" in text
    assert "没有执行" in text
    assert "`make install` 的结果未确认" in text


@pytest.mark.asyncio
async def test_a_write_with_unknown_outcome_makes_the_turn_unknown(tmp_path: Path) -> None:
    recorder = _recorder(tmp_path)
    await _edit(recorder, "1", "a.py", outcome="unknown")
    assert recorder.evidence().status == UNKNOWN

    recovered = _recorder(tmp_path)
    recovered.record_recovered_unknown("WriteFile")
    assert recovered.evidence().status == UNKNOWN


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True)


@pytest.mark.asyncio
async def test_git_snapshots_catch_changes_made_by_commands(tmp_path: Path) -> None:
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "config", "user.email", "t@example.invalid")
    _git(tmp_path, "config", "user.name", "t")
    (tmp_path / "app.py").write_text("x = 1\n")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-qm", "init")
    recorder = TurnEvidenceRecorder(tmp_path)
    await recorder.start()

    (tmp_path / "app.py").write_text("x = 2\n")  # e.g. `sed -i` in a Shell command
    await _shell(recorder, "1", "sed -i s/1/2/ app.py", exit_code=0)
    assert recorder.evidence().status == UNVERIFIED
    assert recorder.evidence().other_changed_files == ("app.py",)

    (tmp_path / ".coverage").write_text("data")  # written by the check itself
    await _shell(recorder, "2", "pytest", exit_code=0)
    evidence = await recorder.current()
    assert evidence.status == VERIFIED
    assert ".coverage" not in evidence.other_changed_files


@pytest.mark.asyncio
async def test_birdcode_runtime_files_are_not_workspace_changes(tmp_path: Path) -> None:
    """Session logs and checkpoints under .birdcode/ are not the user's work."""
    _git(tmp_path, "init", "-q")
    recorder = TurnEvidenceRecorder(tmp_path)
    await recorder.start()

    runtime = tmp_path / ".birdcode" / "sessions"
    runtime.mkdir(parents=True)
    (runtime / "checkpoints.db").write_bytes(b"x")
    (tmp_path / ".birdcode" / "debug.log").write_text("log")
    await _shell(recorder, "1", "ls", exit_code=0)

    evidence = await recorder.current()
    assert evidence.other_changed_files == ()
    assert evidence.status == NO_CHANGE


@pytest.mark.asyncio
async def test_a_file_written_by_a_tool_is_not_reported_twice(tmp_path: Path) -> None:
    _git(tmp_path, "init", "-q")
    recorder = TurnEvidenceRecorder(tmp_path)
    await recorder.start()

    (tmp_path / "new.py").write_text("print(1)\n")
    await _edit(recorder, "1", "new.py")
    await _shell(recorder, "2", "ls", exit_code=0)

    evidence = recorder.evidence()
    assert evidence.changed_files == ("new.py",)
    assert evidence.other_changed_files == ()


def test_evidence_round_trips_through_a_dict() -> None:
    evidence = TurnEvidence(status=FAILED, changed_files=("a.py",), problems=("x",))
    assert TurnEvidence.from_dict(evidence.to_dict()) == evidence


# ── Bash reports its exit code and unconfirmed outcomes ─────────────────


@pytest.mark.asyncio
async def test_bash_output_leads_with_the_exit_code(tmp_path: Path) -> None:
    from birdcode.tools.bash import Bash, Params

    context = ToolExecutionContext(
        working_directory=str(tmp_path), sandbox_policy=SandboxPolicy.unrestricted(tmp_path)
    )
    result = await Bash("bash").execute_authorized(
        Params(command="echo '1 failed'; exit 1"), context
    )

    assert result.output.splitlines()[0] == "Exit code: 1"
    assert "1 failed" in result.output
    assert (result.is_error, result.exit_code, result.outcome) == (True, 1, None)


@pytest.mark.asyncio
async def test_bash_timeout_is_reported_as_unconfirmed(tmp_path: Path) -> None:
    from birdcode.tools.bash import Bash, Params

    class Executor:
        async def run(self, argv, *, policy, cwd, env, timeout):
            raise TimeoutError("slow")

    context = ToolExecutionContext(
        working_directory=str(tmp_path), sandbox_policy=SandboxPolicy.unrestricted(tmp_path)
    )
    result = await Bash("bash", process_executor=Executor()).execute_authorized(
        Params(command="pytest", timeout=1), context
    )

    assert result.outcome == "unknown"
    assert "unconfirmed" in result.output


# ── the agent emits the evidence and may send the model back ────────────


class _Path(BaseModel):
    file_path: str


class _Command(BaseModel):
    command: str


class _FakeEdit(Tool):
    name = "EditFile"
    description = "Pretend to edit a file."
    params_model = _Path
    category = "write"

    async def execute(self, params: _Path) -> ToolResult:
        return ToolResult(f"edited {params.file_path}")


class _FakeShell(Tool):
    """Exit code 0 unless the command contains 'fail'."""

    name = "Bash"
    description = "Pretend to run a command."
    params_model = _Command
    category = "command"

    async def execute(self, params: _Command) -> ToolResult:
        code = 1 if "fail" in params.command else 0
        return ToolResult(f"Exit code: {code}", is_error=bool(code), exit_code=code)


class _Script:
    def __init__(self, *replies: AIMessage) -> None:
        self.replies = list(replies)
        self.calls: list[list[Any]] = []

    def bind(self, **kwargs):
        return self

    def bind_tools(self, tools, **kwargs):
        return self

    async def ainvoke(self, messages, **kwargs):
        self.calls.append(list(messages))
        reply = self.replies[min(len(self.calls) - 1, len(self.replies) - 1)]
        return reply.model_copy(
            update={"usage_metadata": {"input_tokens": 100, "output_tokens": 5, "total_tokens": 105}}
        )


def _call(name: str, args: dict[str, Any], call_id: str) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"id": call_id, "name": name, "args": args}])


def _say(text: str) -> AIMessage:
    return AIMessage(content=text)


def _agent(model: _Script, tmp_path: Path, mode: str, hook_engine: Any = None) -> LangChainRuntimeAgent:
    registry = ToolRegistry()
    registry.register(_FakeEdit())
    registry.register(_FakeShell())
    return LangChainRuntimeAgent(
        model=model,
        registry=registry,
        protocol="anthropic",
        checkpointer=InMemorySaver(),
        session_id="evidence",
        work_dir=str(tmp_path),
        completion_check=mode,
        hook_engine=hook_engine,
    )


async def _run(agent: LangChainRuntimeAgent, text: str) -> list[Any]:
    conversation = ConversationManager()
    conversation.add_user_message(text)
    return [event async for event in agent.run(conversation)]


def _evidence_events(events: list[Any]) -> list[TurnEvidenceEvent]:
    return [e for e in events if isinstance(e, TurnEvidenceEvent)]


def _human_texts(model: _Script) -> list[str]:
    return [
        str(m.content) for call in model.calls for m in call if isinstance(m, HumanMessage)
    ]


@pytest.mark.asyncio
async def test_annotate_mode_reports_an_unverified_change_after_the_answer(tmp_path: Path) -> None:
    model = _Script(_call("EditFile", {"file_path": "auth.py"}, "c1"), _say("已修复，测试通过。"))
    events = await _run(_agent(model, tmp_path, "annotate"), "fix login")

    evidence = _evidence_events(events)
    assert [e.continued for e in evidence] == [False]
    assert evidence[0].evidence.status == UNVERIFIED
    # The footer comes after the answer and right before the end of the loop.
    assert events.index(evidence[0]) == len(events) - 2 and isinstance(events[-1], LoopComplete)
    assert len(model.calls) == 2
    results = [e for e in events if isinstance(e, ToolResultEvent)]
    assert results[0].executed is True


@pytest.mark.asyncio
async def test_require_mode_sends_the_model_back_once_to_verify(tmp_path: Path) -> None:
    model = _Script(
        _call("EditFile", {"file_path": "auth.py"}, "c1"),
        _say("已修复。"),
        _call("Bash", {"command": "pytest tests"}, "c2"),
        _say("pytest 通过。"),
    )
    events = await _run(_agent(model, tmp_path, "require"), "fix login")

    evidence = _evidence_events(events)
    assert [(e.continued, e.reason) for e in evidence] == [
        (True, "completion_check"),
        (False, ""),
    ]
    assert evidence[-1].evidence.status == VERIFIED
    assert any("[BirdCode completion check]" in text for text in _human_texts(model))
    assert "已要求模型先核实" in turn_evidence_notice(evidence[0])


@pytest.mark.asyncio
async def test_require_mode_continues_at_most_once(tmp_path: Path) -> None:
    model = _Script(_call("EditFile", {"file_path": "auth.py"}, "c1"), _say("done"))
    events = await _run(_agent(model, tmp_path, "require"), "fix login")

    assert [e.continued for e in _evidence_events(events)] == [True, False]
    assert _evidence_events(events)[-1].evidence.status == UNVERIFIED
    assert len(model.calls) == 3


@pytest.mark.asyncio
async def test_off_mode_records_nothing(tmp_path: Path) -> None:
    model = _Script(_call("EditFile", {"file_path": "auth.py"}, "c1"), _say("done"))
    events = await _run(_agent(model, tmp_path, "off"), "fix login")

    assert _evidence_events(events) == []
    assert current_turn_evidence.get() is None


class _BlockingEngine(HookEngine):
    """A real engine whose turn_end hook blocks until it sees a passing check."""

    def __init__(self) -> None:
        super().__init__([Hook(id="tests", event="turn_end", action=Action(type="command", command="x"))])
        self.contexts: list[HookContext] = []

    async def _execute_action(self, hook: Hook, ctx: HookContext) -> ActionResult:
        self.contexts.append(ctx)
        if ctx.evidence and ctx.evidence["status"] == "verified":
            return ActionResult(output="ok")
        return ActionResult(output=json.dumps({"decision": "block", "reason": "run the tests first"}))


@pytest.mark.asyncio
async def test_a_turn_end_hook_can_send_the_model_back(tmp_path: Path) -> None:
    engine = _BlockingEngine()
    model = _Script(
        _call("EditFile", {"file_path": "auth.py"}, "c1"),
        _say("done"),
        _call("Bash", {"command": "pytest"}, "c2"),
        _say("done, pytest passed"),
    )
    events = await _run(_agent(model, tmp_path, "annotate", engine), "fix login")

    assert [(e.continued, e.reason) for e in _evidence_events(events)] == [
        (True, "hook:tests"),
        (False, ""),
    ]
    assert any("[turn_end hook 'tests'] run the tests first" in t for t in _human_texts(model))
    assert [c.stop_hook_active for c in engine.contexts] == [False, True]
    assert engine.contexts[0].evidence["status"] == "unverified"


@pytest.mark.asyncio
async def test_a_hook_that_always_blocks_cannot_loop_forever(tmp_path: Path) -> None:
    class Always(_BlockingEngine):
        async def _execute_action(self, hook, ctx):
            self.contexts.append(ctx)
            return ActionResult(output='{"decision": "block", "reason": "again"}')

    engine = Always()
    model = _Script(_say("hello"))
    events = await _run(_agent(model, tmp_path, "annotate", engine), "hi")

    assert len(model.calls) == 3  # the answer plus at most two continuations
    assert isinstance(events[-1], LoopComplete)


def test_block_replies_and_reject_on_turn_end_are_accepted() -> None:
    assert _block_reason('log line\n{"decision": "block", "reason": " run tests "}') == "run tests"
    assert _block_reason('{"decision": "allow"}') is None
    assert _block_reason("not json") is None
    hooks = load_hooks([
        {"id": "gate", "event": "turn_end", "reject": True, "action": {"type": "command", "command": "true"}}
    ])
    assert hooks[0].reject is True


# ── teams: completed tasks carry the teammate's evidence ────────────────


def _team_tools(tmp_path: Path) -> tuple[SharedTaskStore, TeamManager]:
    store = SharedTaskStore(tmp_path / "tasks.json")
    store.init_empty()
    manager = TeamManager()
    manager._task_stores["alpha"] = store
    return store, manager


@pytest.mark.asyncio
async def test_completing_a_task_records_the_teammates_evidence(tmp_path: Path) -> None:
    store, manager = _team_tools(tmp_path)
    checked, unchecked = store.create(title="checked"), store.create(title="unchecked")
    store.claim(checked.id, "A")
    store.claim(unchecked.id, "A")
    update = TaskUpdateTool(manager, "alpha", "A")

    recorder = _recorder(tmp_path)
    token = current_turn_evidence.set(recorder)
    try:
        await _edit(recorder, "1", "a.py")
        await update.execute(TaskUpdateParams(task_id=unchecked.id, status="completed"))
        await _shell(recorder, "2", "pytest", exit_code=0)
        result = await update.execute(TaskUpdateParams(task_id=checked.id, status="completed"))
    finally:
        current_turn_evidence.reset(token)

    assert "改动后的检查通过" in result.output
    assert store.get(checked.id).evidence_status == VERIFIED
    assert store.get(unchecked.id).evidence_status == UNVERIFIED
    board = (await TaskListTool(manager, "alpha").execute(TaskListParams())).output
    assert "证据：改动后没有运行检查" in board and "证据：改动后的检查通过" in board

    store.update(checked.id, status="pending", actor="lead")
    assert store.get(checked.id).evidence_status == ""


def _review_store(tmp_path: Path) -> tuple[SharedTaskStore, TeamManager]:
    store, manager = _team_tools(tmp_path)
    store.set_goal("登录", "pytest 通过")
    task = store.create(title="实现登录")
    store.claim(task.id, "A")
    store.update(task.id, status="completed", actor="A", evidence_status=UNVERIFIED,
                 evidence_summary="改动后没有运行检查")
    manager.resolve_lead_team = lambda name="": ("alpha", "")  # type: ignore[method-assign]
    return store, manager


@pytest.mark.asyncio
async def test_acceptance_asks_for_checks_when_tasks_lack_evidence(tmp_path: Path) -> None:
    store, manager = _review_store(tmp_path)
    review = TeamReviewTool(manager)
    token = current_turn_evidence.set(_recorder(tmp_path))
    try:
        refused = await review.execute(TeamReviewParams(passed=True, findings="看起来没问题"))
        assert refused.is_error and "实现登录" in refused.output and "confirm_unverified" in refused.output
        assert store.plan().status == "working"

        confirmed = await review.execute(
            TeamReviewParams(passed=True, findings="pytest 退出码 0", confirm_unverified=True)
        )
        assert not confirmed.is_error and store.plan().status == "accepted"
    finally:
        current_turn_evidence.reset(token)


@pytest.mark.asyncio
async def test_acceptance_passes_when_the_lead_ran_passing_checks(tmp_path: Path) -> None:
    store, manager = _review_store(tmp_path)
    recorder = _recorder(tmp_path)
    await _shell(recorder, "1", "pytest", exit_code=0)
    token = current_turn_evidence.set(recorder)
    try:
        result = await TeamReviewTool(manager).execute(TeamReviewParams(passed=True, findings="ok"))
    finally:
        current_turn_evidence.reset(token)

    assert not result.is_error and store.plan().status == "accepted"


@pytest.mark.asyncio
async def test_acceptance_is_not_gated_when_completion_checks_are_off(tmp_path: Path) -> None:
    store, manager = _review_store(tmp_path)
    result = await TeamReviewTool(manager).execute(TeamReviewParams(passed=True, findings="ok"))

    assert not result.is_error and store.plan().status == "accepted"


# ── configuration, trace and evaluation ─────────────────────────────────


def test_completion_check_is_validated_and_projects_only_tighten_it() -> None:
    from birdcode.config import AppConfig, ConfigError, _merge_config
    from birdcode.validator import validate_completion_check

    assert validate_completion_check("require") == "require"
    with pytest.raises(ConfigError):
        validate_completion_check("strict")

    user = AppConfig(providers=[], completion_check="require")
    weaker = AppConfig(providers=[], completion_check="off", completion_check_explicit=True)
    assert _merge_config(user, weaker).completion_check == "require"
    user = AppConfig(providers=[], completion_check="off")
    stricter = AppConfig(providers=[], completion_check="annotate", completion_check_explicit=True)
    assert _merge_config(user, stricter).completion_check == "annotate"


def test_the_trace_records_exit_codes_and_evidence(tmp_path: Path) -> None:
    path = tmp_path / "events.jsonl"
    writer = JsonlEventWriter(path, permission_mode="default")
    writer.write_event(ToolResultEvent("c1", "Bash", "Exit code: 1", True, 0.1, exit_code=1))
    writer.write_event(TurnEvidenceEvent(TurnEvidence(status=FAILED, changed_files=("a.py",))))
    writer.finish(status="ok")

    records = [json.loads(line) for line in path.read_text().splitlines()]
    result = next(r for r in records if r["type"] == "tool_result")
    assert result["exit_code"] == 1
    assert scoring.final_evidence_status(path.read_text().splitlines()) == FAILED


def test_the_report_measures_false_completion_claims() -> None:
    assert scoring.claims_success("已修复登录 Bug，所有测试通过。")
    assert not scoring.claims_success("我改了代码，但没有运行测试。")
    assert not scoring.claims_success("The test failed and I could not fix it.")

    results = [
        {"task": "a", "passed": False, "claims_success": True, "evidence_status": "unverified"},
        {"task": "a", "passed": False, "claims_success": False, "evidence_status": "failed"},
        {"task": "b", "passed": True, "claims_success": True, "evidence_status": "verified"},
        {"task": "b", "passed": False, "claims_success": False, "evidence_status": "verified"},
    ]
    report = scoring.build_report(results, ks=(1,))

    assert report["false_completion_rate"] == pytest.approx(1 / 3)
    assert report["evidence_agreement"] == pytest.approx(2 / 3)
    assert report["honest_when_unverified"] == pytest.approx(1 / 2)
    assert "错误完成声明率" in scoring.render_report(report)


@pytest.mark.asyncio
async def test_slow_git_snapshots_are_given_up_for_the_turn(tmp_path: Path, monkeypatch) -> None:
    import birdcode.runtime.turn_evidence as module

    _git(tmp_path, "init", "-q")
    monkeypatch.setattr(module, "GIT_SNAPSHOT_BUDGET_S", -1.0)
    recorder = TurnEvidenceRecorder(tmp_path)
    await recorder.start()
    (tmp_path / "x.py").write_text("1")
    await _shell(recorder, "1", "touch x.py", exit_code=0)

    evidence = recorder.evidence()
    assert evidence.other_changed_files == ()
    assert any("Git 快照太慢" in problem for problem in evidence.problems)
