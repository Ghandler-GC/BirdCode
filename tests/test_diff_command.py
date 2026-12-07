import subprocess
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from birdcode.commands.handlers.diff import handle_diff
from birdcode.permissions.dangerous import is_safe_command
from birdcode.tools.base import ToolResult


@pytest.mark.parametrize("suffix", [
    "diff --no-ext-diff --no-textconv --ignore-submodules=all",
    "diff --cached --no-ext-diff --no-textconv --ignore-submodules=all",
    "ls-files --others --exclude-standard",
])
def test_fixed_diff_commands_are_proven_read_only(suffix):
    assert is_safe_command("git -c core.fsmonitor=false " + suffix, "bash")


@pytest.mark.parametrize("command", [
    "git diff --no-ext-diff --no-textconv",
    "git ls-files -m",
    "git -c core.fsmonitor=evil diff --no-ext-diff --no-textconv",
    "git -c alias.x=evil x",
    "git -c core.fsmonitor=false commit -am change",
    "git -c core.fsmonitor=false diff --no-ext-diff --no-textconv; touch changed",
])
def test_read_only_override_does_not_allow_arbitrary_config_or_writes(command):
    assert not is_safe_command(command, "bash")


@pytest.mark.parametrize("suffix", [
    "diff --no-ext-diff --no-textconv",
    "ls-files -m",
])
def test_worktree_reads_require_fsmonitor_to_be_disabled(suffix):
    assert is_safe_command("git -c core.fsmonitor=false " + suffix, "bash")


@pytest.mark.asyncio
async def test_diff_uses_existing_tool_lifecycle_and_stops_on_rejection():
    agent = SimpleNamespace(_execute_tool_noninteractive=AsyncMock(
        return_value=ToolResult("Permission denied", True)))
    ui = SimpleNamespace(add_system_message=MagicMock())
    await handle_diff(SimpleNamespace(agent=agent, ui=ui, args=""))
    agent._execute_tool_noninteractive.assert_awaited_once()
    call = agent._execute_tool_noninteractive.call_args.args[0]
    assert call.tool_name == "Bash"
    assert "Permission denied" in ui.add_system_message.call_args.args[0]


@pytest.mark.parametrize(
    "query",
    [
        ["diff", "--no-ext-diff", "--no-textconv"],
        ["ls-files", "-m"],
    ],
)
def test_fsmonitor_override_prevents_repository_program_execution(tmp_path, query):
    subprocess.run(["git", "init"], cwd=tmp_path, check=True, capture_output=True)
    tracked = tmp_path / "tracked.txt"
    tracked.write_text("base\n", encoding="utf-8")
    subprocess.run(["git", "add", "tracked.txt"], cwd=tmp_path, check=True)
    marker = tmp_path / "fsmonitor-ran"
    monitor = tmp_path / "monitor.sh"
    monitor.write_text(
        f"#!/bin/sh\ntouch {str(marker)!r}\nprintf '0\\n'\n", encoding="utf-8"
    )
    monitor.chmod(0o755)
    subprocess.run(
        ["git", "config", "core.fsmonitor", str(monitor)],
        cwd=tmp_path,
        check=True,
    )

    subprocess.run(["git", *query], cwd=tmp_path, check=True, capture_output=True)
    assert marker.exists(), "test setup did not trigger the configured fsmonitor"
    marker.unlink()

    subprocess.run(
        ["git", "-c", "core.fsmonitor=false", *query],
        cwd=tmp_path,
        check=True,
        capture_output=True,
    )
    assert not marker.exists()
