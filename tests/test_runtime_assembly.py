"""Lock down how the line terminal and ``-p`` entry points assemble the runtime.

Both entry points must build the permission checker, tool registry and Agent
the same way; intentional differences (interactive-only tools) are asserted
explicitly so that any new drift fails here.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest

from birdcode.langgraph_runtime.agent import LangChainRuntimeAgent
from birdcode.permissions import PermissionChecker

# Tools registered only for the interactive line terminal.
# Long-term memory is personal and only read in interactive sessions.
LINE_TERMINAL_ONLY_TOOLS = {
    "AskUserQuestion",
    "ExitPlanMode",
    "SyntheticOutput",
    "MemoryRead",
    "MemoryNote",
}


def _write_config(split_config, home: Path) -> None:
    config = home / ".birdcode" / "config.yaml"
    config.parent.mkdir(parents=True, exist_ok=True)
    split_config(
        config,
        "providers:\n"
        "  - name: test\n"
        "    protocol: openai\n"
        "    base_url: http://localhost\n"
        "    model: test-model\n"
        "    api_key: test-key\n",
    )


def _launch(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    split_config,
    *,
    prompt: str | None,
) -> dict[str, Any]:
    import birdcode.__main__ as entrypoint
    from birdcode.line_terminal import LineTerminalRunner

    home = tmp_path / "home"
    _write_config(split_config, home)
    workspace = tmp_path / "workspace"
    workspace.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    argv = ["birdcode", "-C", str(workspace), "--allow-no-sandbox"]
    if prompt is not None:
        argv += ["-p", prompt]
    monkeypatch.setattr(sys, "argv", argv)
    captured: dict[str, Any] = {"workspace": str(workspace.resolve())}

    def _capture(agent: LangChainRuntimeAgent) -> None:
        captured["agent"] = agent
        captured["tools"] = {tool.name for tool in agent.registry.list_tools()}
        captured["boundary_sync"] = agent.execution_boundary_changed is not None

    async def _fake_run_to_completion(self, task, conversation=None, **_kwargs):
        del task, conversation
        _capture(self)
        return "done"

    async def _fake_line_run(self) -> None:
        captured["runner"] = self
        _capture(self.agent)

    monkeypatch.setattr(
        LangChainRuntimeAgent, "run_to_completion", _fake_run_to_completion
    )
    monkeypatch.setattr(LineTerminalRunner, "run", _fake_line_run)

    entrypoint.main()

    assert "agent" in captured, "entry point never reached the Agent"
    return captured


@pytest.fixture
def line_runtime(monkeypatch, tmp_path, split_config) -> dict[str, Any]:
    return _launch(monkeypatch, tmp_path / "line", split_config, prompt=None)


@pytest.fixture
def prompt_runtime(monkeypatch, tmp_path, split_config) -> dict[str, Any]:
    return _launch(monkeypatch, tmp_path / "prompt", split_config, prompt="hello")


@pytest.mark.parametrize("entry", ["line_runtime", "prompt_runtime"])
def test_entry_builds_root_permission_checker_from_workspace(
    entry: str, request: pytest.FixtureRequest
) -> None:
    runtime = request.getfixturevalue(entry)
    workspace = runtime["workspace"]
    checker = runtime["agent"].permission_checker

    assert isinstance(checker, PermissionChecker)
    assert str(checker.sandbox.project_root) == workspace
    assert {str(root) for root in checker.control_roots} == {workspace}
    assert checker.mode_ceiling is None
    rules = checker.rule_engine
    assert rules._project_path == Path(workspace) / ".birdcode" / "rules.yaml"
    assert rules._local_path == Path(workspace) / ".birdcode" / "rules.local.yaml"


def test_entries_share_tools_except_line_terminal_ones(
    line_runtime: dict[str, Any], prompt_runtime: dict[str, Any]
) -> None:
    line_tools = line_runtime["tools"]
    prompt_tools = prompt_runtime["tools"]

    assert prompt_tools - line_tools == set()
    assert line_tools - prompt_tools == LINE_TERMINAL_ONLY_TOOLS
    assert {"Agent", "TeamCreate", "TeamDelete", "TaskStop", "ToolSearch"} <= prompt_tools
    # The lead plans on the team task board and can message its teammates.
    assert {"TaskCreate", "TaskList", "TaskGet", "TaskUpdate", "SendMessage"} <= prompt_tools
    assert {"TeamReview", "TeamGoal"} <= prompt_tools


@pytest.mark.parametrize("entry", ["line_runtime", "prompt_runtime"])
def test_entry_offers_skills_to_the_model(
    entry: str, request: pytest.FixtureRequest
) -> None:
    runtime = request.getfixturevalue(entry)
    agent = runtime["agent"]

    assert {"LoadSkill", "LoadSkillTools"} <= runtime["tools"]
    assert agent._skill_catalog


@pytest.mark.parametrize("entry", ["line_runtime", "prompt_runtime"])
def test_entry_installs_execution_boundary_sync(
    entry: str, request: pytest.FixtureRequest
) -> None:
    assert request.getfixturevalue(entry)["boundary_sync"] is True


def test_only_line_terminal_enables_auto_memory(
    line_runtime: dict[str, Any], prompt_runtime: dict[str, Any]
) -> None:
    assert line_runtime["agent"].memory_manager is not None
    assert prompt_runtime["agent"].memory_manager is None


def test_line_terminal_shares_one_background_task_supervisor(
    line_runtime: dict[str, Any],
) -> None:
    agent = line_runtime["agent"]
    runner = line_runtime["runner"]
    supervisor = runner.config["task_supervisor"]

    assert agent.task_supervisor is supervisor
    assert agent.registry.get("Agent")._task_manager.task_supervisor is supervisor
