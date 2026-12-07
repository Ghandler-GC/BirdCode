"""The lead ends its turn after dispatching and is woken by teammate reports.

Teammate reports reach the lead between turns, so the lead has nothing to
gain from sleeping inside a turn. It is told so wherever it hands out work,
and in ``-p`` mode the entry point keeps waking it for as long as teammates
still have work, instead of giving up after a fixed few minutes.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from birdcode.teams.mailbox import create_message
from birdcode.teams.manager import TeamManager
from birdcode.teams.models import TeammateState

from test_team_lead_dispatch import _add_team, _lead_tools, _member, _run


class _Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.now += seconds


class _Lead:
    def __init__(self) -> None:
        self.prompts: list[str] = []

    async def run_to_completion(self, prompt, conversation, event_callback=None, event_sink=None):
        self.prompts.append(prompt)
        return f"turn {len(self.prompts)}"


class _Conversation:
    def __init__(self) -> None:
        self.reminders: list[str] = []

    def add_system_reminder(self, note: str) -> None:
        self.reminders.append(note)


def _serve(lead, conv, drain, has_work, clock, **kwargs):
    from birdcode.__main__ import _serve_team_notifications

    return asyncio.run(
        _serve_team_notifications(
            lead, conv, drain, has_work, sleep=clock.sleep, clock=clock, **kwargs
        )
    )


def test_prompt_mode_keeps_waking_the_lead_while_teammates_work_past_three_minutes() -> None:
    # A teammate reports after five minutes; the old loop gave up after 180 s.
    clock, lead, conv = _Clock(), _Lead(), _Conversation()
    reported: list[bool] = []

    def drain() -> list[str]:
        if clock.now >= 300 and not reported:
            reported.append(True)
            return ["<team-notification>worker done</team-notification>"]
        return []

    result = _serve(lead, conv, drain, lambda: clock.now < 300, clock)

    assert conv.reminders == ["<team-notification>worker done</team-notification>"]
    assert len(lead.prompts) == 1
    assert result == "turn 1"


def test_prompt_mode_stops_at_the_total_limit_and_says_so(capsys: pytest.CaptureFixture[str]) -> None:
    clock, lead, conv = _Clock(), _Lead(), _Conversation()

    result = _serve(lead, conv, lambda: [], lambda: True, clock, limit_s=600)

    assert result is None and lead.prompts == []
    assert 600 <= clock.now < 610
    assert "600" in capsys.readouterr().err


def test_an_assigned_but_unread_message_counts_as_pending_work(tmp_path: Path) -> None:
    # The lead ends its turn right after assigning; the idle teammate has not
    # picked up the message yet, so prompt mode must not exit there.
    manager = TeamManager()
    _add_team(manager, tmp_path, "alpha", [_member("worker")])
    assert not manager.has_pending_work()

    manager.get_mailbox("alpha").write(
        "worker-id", create_message(from_agent="lead", to_agent="worker-id", content="go")
    )
    assert manager.has_pending_work()

    batch = manager.get_mailbox("alpha").consume("worker-id")
    batch.acknowledge()
    assert not manager.has_pending_work()
    manager.get_team("alpha").members[0].set_state(TeammateState.RUNNING)
    assert manager.has_pending_work()


def test_lead_is_told_to_end_its_turn_instead_of_sleeping_after_dispatch(tmp_path: Path) -> None:
    manager = TeamManager()
    store = _add_team(manager, tmp_path, "alpha", [_member("worker"), _member("helper")])
    tools = _lead_tools(manager)
    store.create(title="first")

    assigned = _run(tools["TaskUpdate"], task_id="1", assignee="worker").output
    created = _run(tools["TaskCreate"], title="second", assignee="helper").output
    unassigned = _run(tools["TaskCreate"], title="third").output

    for output in (assigned, created):
        assert "结束这一轮" in output and "sleep" in output
    assert "结束这一轮" not in unassigned

    store.claim("1", "worker")
    manager.on_teammate_turn_completed("helper-id", "done")
    [note] = manager.drain_lead_mailbox()
    assert "结束这一轮" in note and "sleep" in note


def test_team_instructions_tell_the_lead_not_to_poll() -> None:
    from birdcode.teams.coordinator import get_coordinator_system_prompt
    from birdcode.tools.team_create import TeamCreateTool

    for text in (TeamCreateTool.description, get_coordinator_system_prompt()):
        assert "end your turn" in text and "sleep" in text


def test_deleting_a_team_of_idle_teammates_needs_no_waiting_by_the_lead(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("pathlib.Path.home", classmethod(lambda cls: tmp_path))
    manager = TeamManager()
    store = _add_team(manager, tmp_path / ".birdcode" / "teams", "alpha", [_member("worker")])
    store.set_goal("goal", "tests pass")
    task = store.create(title="work")
    store.claim(task.id, "worker")
    store.update(task.id, status="completed")
    tools = _lead_tools(manager)

    review = _run(tools["TeamReview"], passed=True, findings="tests pass").output

    assert "停下后" not in review and "shutdown_request" not in review
    # TeamDelete stops idle teammates itself; the lead sends nothing first.
    asyncio.run(manager.delete_team("alpha"))
    assert "alpha" not in manager._teams
    assert not (tmp_path / ".birdcode" / "teams" / "alpha").exists()


def test_prompt_mode_has_no_wait_limit_unless_configured(capsys: pytest.CaptureFixture[str]) -> None:
    # Each turn is already bounded by max_iterations and command timeouts;
    # the total wait is only capped when the user asks for it.
    clock, lead, conv = _Clock(), _Lead(), _Conversation()
    ten_hours = 10 * 3600
    reported: list[bool] = []

    def drain() -> list[str]:
        if clock.now >= ten_hours and not reported:
            reported.append(True)
            return ["<team-notification>done</team-notification>"]
        return []

    result = _serve(lead, conv, drain, lambda: clock.now < ten_hours, clock)

    assert result == "turn 1" and len(lead.prompts) == 1
    assert capsys.readouterr().err == ""


def test_wait_timeout_config_defaults_to_unset_and_must_be_positive() -> None:
    from birdcode.config import AppConfig
    from birdcode.validator import ConfigError, validate_config_structure

    assert AppConfig(providers=[]).team_wait_timeout is None
    assert validate_config_structure({})["team_wait_timeout"] is None
    assert validate_config_structure({"team_wait_timeout": None})["team_wait_timeout"] is None
    assert validate_config_structure({"team_wait_timeout": 600})["team_wait_timeout"] == 600
    for value in (0, -1, "600", True, 1.5):
        with pytest.raises(ConfigError, match="team_wait_timeout"):
            validate_config_structure({"team_wait_timeout": value})


def test_project_config_can_shorten_but_not_lift_the_wait_timeout() -> None:
    from birdcode.config import AppConfig, _merge_config

    def layer(value, explicit=True):
        return AppConfig(providers=[], team_wait_timeout=value, team_wait_timeout_explicit=explicit)

    assert _merge_config(AppConfig(providers=[]), layer(600)).team_wait_timeout == 600
    assert _merge_config(layer(600), layer(300)).team_wait_timeout == 300
    assert _merge_config(layer(300), layer(900)).team_wait_timeout == 300
    assert _merge_config(layer(300), layer(None)).team_wait_timeout == 300
    assert _merge_config(layer(300), AppConfig(providers=[])).team_wait_timeout == 300


def test_prompt_entry_passes_the_configured_wait_timeout() -> None:
    import inspect

    import birdcode.__main__ as entrypoint

    assert inspect.signature(entrypoint._serve_team_notifications).parameters["limit_s"].default is None
    source = inspect.getsource(entrypoint)
    assert "limit_s=config.team_wait_timeout" in source
