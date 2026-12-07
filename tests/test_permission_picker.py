"""The permissions command is an explicit, local mode selection surface."""

import asyncio
import io
from types import SimpleNamespace

import pytest
from prompt_toolkit.application import create_app_session
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput

from birdcode.conversation import ConversationManager
from birdcode.line_terminal import LineTerminalRunner, LineTranscript
from birdcode.permissions import PermissionMode
from birdcode.permissions.rules import PermissionRulesChangedError
from birdcode.sandbox import SandboxUnavailableError


class Agent:
    def __init__(self, mode=PermissionMode.DEFAULT):
        self.permission_mode = mode
        self.permission_checker = None
        self.registry = SimpleNamespace(get=lambda name: None)
        self.total_input_tokens = self.total_output_tokens = 0
        self.changes = []

    def set_permission_mode(self, mode):
        self.changes.append(mode)
        self.permission_mode = mode


@pytest.mark.asyncio
async def test_permissions_opens_selector_and_keeps_chat_input_separate():
    with create_pipe_input() as pipe, create_app_session(input=pipe, output=DummyOutput()):
        agent = Agent()
        output = io.StringIO()
        runner = LineTerminalRunner(agent, transcript=LineTranscript(output))
        await runner.input.start()
        try:
            pipe.send_text("queued\r/draft")
            await asyncio.sleep(0.05)
            command = asyncio.create_task(runner._dispatch_command("/permissions", ConversationManager()))
            await asyncio.sleep(0.05)
            assert not command.done()
            assert runner.input._picker is not None
            assert agent.changes == []
            pipe.send_text("\x1b[B\x1b[B\r")
            await asyncio.wait_for(command, 1)
            await runner.drain_output()
            assert agent.permission_mode is PermissionMode.PLAN
            assert runner.input._buffer.text == "/draft"
            assert await runner.input.read("❯") == "queued"
            assert runner.input._picker is None
            assert "权限模式已切换" in output.getvalue()
        finally:
            if 'command' in locals() and not command.done():
                command.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await command
            await runner._stop_output_worker()
            await runner.input.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", list(PermissionMode))
async def test_current_mode_is_selected_and_escape_performs_no_switch(mode):
    with create_pipe_input() as pipe, create_app_session(input=pipe, output=DummyOutput()):
        agent = Agent(mode)
        runner = LineTerminalRunner(agent, transcript=LineTranscript(io.StringIO()))
        await runner.input.start()
        command = asyncio.create_task(runner._dispatch_command("/permissions", ConversationManager()))
        try:
            await asyncio.sleep(0.05)
            from birdcode.terminal_permissions import MODE_OPTIONS

            picker = runner.input._picker
            assert MODE_OPTIONS[picker.cursor][0] is mode
            pipe.send_text("\x1b")
            await asyncio.wait_for(command, 1)
            assert agent.permission_mode is mode
            assert agent.changes == []
            assert runner.input._picker is None
        finally:
            if not command.done():
                command.cancel()
            await runner._stop_output_worker()
            await runner.input.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("number,expected", [
    (1, PermissionMode.DEFAULT), (2, PermissionMode.ACCEPT_EDITS),
    (3, PermissionMode.PLAN), (4, PermissionMode.DONT_ASK),
    (5, PermissionMode.BYPASS), (6, PermissionMode.CUSTOM),
])
async def test_fallback_selector_uses_real_mode_setter(number, expected):
    from birdcode.terminal_permissions import MODE_OPTIONS

    agent = Agent()
    output = io.StringIO()
    runner = LineTerminalRunner(agent, input_fn=lambda prompt: str(number), transcript=LineTranscript(output))
    await runner._dispatch_command("/permissions", ConversationManager())
    assert agent.changes == [expected]
    assert agent.permission_mode is expected
    assert runner.permission_mode == expected.value
    assert f"权限模式已切换为: {MODE_OPTIONS[number - 1][1]}" in output.getvalue()


@pytest.mark.asyncio
@pytest.mark.parametrize("command", ["/permissions", "/permissions mode bypassPermissions"])
@pytest.mark.parametrize("error", [ValueError("parent permission ceiling"), SandboxUnavailableError("backend unavailable"), PermissionRulesChangedError("rules changed")])
async def test_failed_mode_switch_keeps_current_mode_and_reports_reason(command, error):
    class RejectingAgent(Agent):
        def set_permission_mode(self, mode):
            self.changes.append(mode)
            raise error

    agent = RejectingAgent(PermissionMode.ACCEPT_EDITS)
    output = io.StringIO()
    runner = LineTerminalRunner(agent, input_fn=lambda prompt: "5", transcript=LineTranscript(output), permission_mode=agent.permission_mode.value)
    await runner._dispatch_command(command, ConversationManager())
    assert agent.changes == [PermissionMode.BYPASS]
    assert agent.permission_mode is PermissionMode.ACCEPT_EDITS
    assert runner.permission_mode == PermissionMode.ACCEPT_EDITS.value
    assert "权限模式已切换" not in output.getvalue()
    assert str(error) in output.getvalue()
    if isinstance(error, PermissionRulesChangedError):
        assert "--accept-rules" in output.getvalue()


@pytest.mark.asyncio
async def test_picker_plan_and_do_restore_the_previous_mode():
    agent = Agent(PermissionMode.ACCEPT_EDITS)
    runner = LineTerminalRunner(agent, input_fn=lambda prompt: "3", transcript=LineTranscript(io.StringIO()))
    conversation = ConversationManager()
    await runner._dispatch_command("/permissions", conversation)
    assert agent.permission_mode is PermissionMode.PLAN
    await runner._dispatch_command("/do", conversation)
    assert agent.permission_mode is PermissionMode.ACCEPT_EDITS
    await runner._dispatch_command("/permissions mode plan", conversation)
    await runner._dispatch_command("/do", conversation)
    assert agent.permission_mode is PermissionMode.ACCEPT_EDITS


@pytest.mark.asyncio
async def test_cancelled_picker_task_restores_draft():
    with create_pipe_input() as pipe, create_app_session(input=pipe, output=DummyOutput()):
        runner = LineTerminalRunner(Agent(), transcript=LineTranscript(io.StringIO()))
        await runner.input.start()
        pipe.send_text("draft")
        await asyncio.sleep(0.05)
        command = asyncio.create_task(runner.choose_permission_mode())
        await asyncio.sleep(0.05)
        command.cancel()
        with pytest.raises(asyncio.CancelledError):
            await command
        assert runner.input._picker is None
        assert runner.input._buffer.text == "draft"
        assert not runner.input._buffer.read_only()
        await runner._stop_output_worker()
        await runner.input.close()
