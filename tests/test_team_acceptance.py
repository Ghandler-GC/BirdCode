"""A team plan ends with acceptance, and repeated failures stop the lead.

The goal and acceptance criteria are stored on the task board. When every
task has ended, the lead is told to check the result against them and record
a verdict with TeamReview. A pass closes the plan; the configured number of
failures pauses it until the user replies. A closed or paused plan refuses
new or dispatched work, so the lead cannot keep handing out tasks.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from birdcode.teams.manager import TeamManager
from birdcode.teams.models import TeammateState
from birdcode.teams.shared_task import SharedTaskStore, TaskConflict
from birdcode.tools import ToolRegistry
from birdcode.tools.lead_team_tools import LEAD_TEAM_TOOL_NAMES, build_lead_team_tools

from test_team_lead_dispatch import _add_team, _member


def _tools(manager: TeamManager) -> dict:
    return {tool.name: tool for tool in build_lead_team_tools(manager)}


def _run(tool, **params):
    return asyncio.run(tool.execute(tool.params_model(**params)))


def _team_with_goal(tmp_path: Path, *, max_failures: int = 3) -> tuple[TeamManager, SharedTaskStore]:
    manager = TeamManager()
    store = _add_team(manager, tmp_path, "alpha", [_member("worker")])
    store.set_goal("实现登录功能", "pytest tests/test_login.py 全部通过", max_review_failures=max_failures)
    return manager, store


def _finish(store: SharedTaskStore, title: str = "实现登录接口") -> None:
    task = store.create(title=title)
    store.claim(task.id, "worker")
    store.update(task.id, status="completed")


def _snapshot(manager: TeamManager) -> str:
    manager.on_teammate_turn_completed("worker-id", "done")
    [note] = manager.drain_lead_mailbox()
    return note


def test_lead_has_the_review_tools_and_sub_agents_do_not() -> None:
    from birdcode.agents.parser import AgentDef
    from birdcode.agents.tool_filter import apply_coordinator_filter, resolve_agent_tools

    registry = ToolRegistry()
    for tool in build_lead_team_tools(TeamManager()):
        registry.register(tool)

    assert {"TeamReview", "TeamGoal"} <= set(LEAD_TEAM_TOOL_NAMES)
    assert set(LEAD_TEAM_TOOL_NAMES) <= {t.name for t in apply_coordinator_filter(registry).list_tools()}
    inherited = resolve_agent_tools(registry, AgentDef(agent_type="helper", when_to_use="d"))
    assert {t.name for t in inherited.list_tools()}.isdisjoint(LEAD_TEAM_TOOL_NAMES)


def test_team_create_stores_goal_acceptance_and_the_failure_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    from birdcode.teams.models import BackendType
    from birdcode.tools.team_create import TeamCreateParams, TeamCreateTool

    monkeypatch.setattr("pathlib.Path.home", classmethod(lambda cls: tmp_path))
    manager = TeamManager()
    monkeypatch.setattr(manager, "detect_backend", lambda *a, **k: BackendType.IN_PROCESS)
    tool = TeamCreateTool(manager, SimpleNamespace(agent_id="lead-1"), max_review_failures=2)

    result = asyncio.run(
        tool.execute(TeamCreateParams(team_name="alpha", goal="实现登录功能", acceptance="登录测试全部通过"))
    )

    assert not result.is_error, result.output
    plan = manager.get_task_store("alpha").plan()
    assert (plan.goal, plan.acceptance, plan.max_review_failures) == ("实现登录功能", "登录测试全部通过", 2)
    listed = _run(_tools(manager)["TaskList"]).output
    assert "实现登录功能" in listed and "登录测试全部通过" in listed


def test_all_tasks_ended_asks_the_lead_to_review_against_the_criteria(tmp_path: Path) -> None:
    manager, store = _team_with_goal(tmp_path)
    task = store.create(title="实现登录接口")
    store.claim(task.id, "worker")

    assert "验收" not in _snapshot(manager)

    store.update(task.id, status="completed")
    note = _snapshot(manager)
    assert "进入验收" in note
    assert "pytest tests/test_login.py 全部通过" in note
    assert "TeamReview" in note


def test_review_is_refused_while_tasks_are_unfinished(tmp_path: Path) -> None:
    manager, store = _team_with_goal(tmp_path)
    store.create(title="还没做")

    result = _run(_tools(manager)["TeamReview"], passed=True, findings="看起来没问题")

    assert result.is_error and "[1] 还没做" in result.output
    assert store.plan().status == "working"


def test_passing_review_closes_the_plan_and_stops_dispatch(tmp_path: Path) -> None:
    manager, store = _team_with_goal(tmp_path)
    _finish(store)
    tools = _tools(manager)

    result = _run(tools["TeamReview"], passed=True, findings="测试 12 个全部通过")

    assert not result.is_error
    # The team is kept for the next request rather than shut down.
    assert "shutdown_request" not in result.output and "TeamGoal" in result.output
    assert store.plan().status == "accepted"
    refused = _run(tools["TaskCreate"], title="再优化一下", assignee="worker")
    assert refused.is_error and "验收通过" in refused.output
    with pytest.raises(TaskConflict):
        store.create(title="teammate adds work")
    note = _snapshot(manager)
    assert "不要再派发" in note and "可派发" not in note


def test_failed_review_reopens_work_until_the_limit_then_pauses(tmp_path: Path) -> None:
    manager, store = _team_with_goal(tmp_path)
    tools = _tools(manager)
    _finish(store)

    first = _run(tools["TeamReview"], passed=False, findings="登录失败时返回 500")
    assert not first.is_error and "1/3" in first.output
    assert store.plan().status == "working"
    # The lead can plan the fix and run another round.
    assert not _run(tools["TaskCreate"], title="修复 500", assignee="worker").is_error
    store.claim("2", "worker")
    store.update("2", status="completed")
    _run(tools["TeamReview"], passed=False, findings="缺少密码错误的测试")
    _finish(store, "补测试")

    third = _run(tools["TeamReview"], passed=False, findings="仍有一个测试失败")

    assert store.plan().status == "needs_user"
    assert "3" in third.output and "告诉用户" in third.output
    for reason in ("登录失败时返回 500", "缺少密码错误的测试", "仍有一个测试失败"):
        assert reason in third.output
    refused = _run(tools["TaskCreate"], title="第四轮修复")
    assert refused.is_error and "用户" in refused.output
    with pytest.raises(TaskConflict):
        store.claim("1", "worker")
    note = _snapshot(manager)
    assert "暂停" in note and "可派发" not in note


def test_review_needs_findings_when_it_fails(tmp_path: Path) -> None:
    manager, store = _team_with_goal(tmp_path)
    _finish(store)

    result = _run(_tools(manager)["TeamReview"], passed=False, findings="")

    assert result.is_error
    assert store.plan().review_failures == 0


def test_only_a_user_turn_can_reopen_a_paused_plan(tmp_path: Path) -> None:
    manager, store = _team_with_goal(tmp_path, max_failures=1)
    tools = _tools(manager)
    _finish(store)
    _run(tools["TeamReview"], passed=False, findings="接口没实现")
    assert store.plan().status == "needs_user"

    # A turn started by a team notification cannot reset the counter itself.
    manager.mark_turn_source(user=False)
    refused = _run(tools["TeamGoal"], goal="实现登录功能", acceptance="接口能用")
    assert refused.is_error and store.plan().status == "needs_user"

    manager.mark_turn_source(user=True)
    reopened = _run(tools["TeamGoal"], goal="实现登录功能（只做接口）", acceptance="接口能用")
    assert not reopened.is_error
    plan = store.plan()
    assert (plan.status, plan.review_failures, plan.goal) == ("working", 0, "实现登录功能（只做接口）")
    assert not _run(tools["TaskCreate"], title="继续").is_error


def test_line_terminal_marks_user_and_notification_turns(tmp_path: Path) -> None:
    import io

    from birdcode.conversation import ConversationManager
    from birdcode.line_terminal import LineTerminalRunner, LineTranscript

    from test_session_log_consistency import _Agent

    manager = TeamManager()
    agent = _Agent()
    agent._team_manager = manager
    agent.notification_fn = lambda: ["<team-notification>x</team-notification>"]
    runner = LineTerminalRunner(agent, transcript=LineTranscript(io.StringIO()), input_fn=lambda prompt: "")
    conversation = ConversationManager()

    asyncio.run(runner._run_turn("继续修", conversation))
    assert manager.user_turn_active is True
    asyncio.run(runner._process_pending_notifications(conversation))
    assert manager.user_turn_active is False


def test_project_config_can_lower_but_not_raise_the_failure_limit(tmp_path: Path) -> None:
    from birdcode.config import AppConfig, _merge_config

    user = AppConfig(providers=[], team_max_review_failures=3)
    lower = AppConfig(providers=[], team_max_review_failures=2, team_max_review_failures_explicit=True)
    higher = AppConfig(providers=[], team_max_review_failures=9, team_max_review_failures_explicit=True)

    assert _merge_config(user, lower).team_max_review_failures == 2
    assert _merge_config(AppConfig(providers=[]), higher).team_max_review_failures == 3
    assert AppConfig(providers=[]).team_max_review_failures == 3


def test_idle_teammate_state_is_unaffected(tmp_path: Path) -> None:
    # Guard against the snapshot hiding idle teammates while the plan is open.
    manager, store = _team_with_goal(tmp_path)
    store.create(title="ready")
    manager.get_team("alpha").members[0].set_state(TeammateState.IDLE)
    note = _snapshot(manager)
    assert "可派发：[1] ready" in note and "worker (general-purpose)" in note


@pytest.mark.parametrize("value", [0, -1, "3", True])
def test_failure_limit_must_be_a_positive_integer(value: object) -> None:
    from birdcode.validator import ConfigError, validate_config_structure

    assert validate_config_structure({"team_max_review_failures": 2})["team_max_review_failures"] == 2
    with pytest.raises(ConfigError, match="team_max_review_failures"):
        validate_config_structure({"team_max_review_failures": value})
