"""Approval input must stay separate from queued chat and its draft."""

from pathlib import Path
import asyncio
import io

import pytest
from prompt_toolkit.application import create_app_session
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput

from birdcode.line_terminal import LineTranscript, _LineInput
from birdcode.runtime.events import PermissionAnswer, PermissionRequest, PermissionResponse


@pytest.mark.asyncio
async def test_question_does_not_consume_queued_chat_or_draft():
    with create_pipe_input() as pipe, create_app_session(input=pipe, output=DummyOutput()):
        line = _LineInput(LineTranscript(io.StringIO()))
        await line.start()
        try:
            pipe.send_text("queued chat\rdraft")
            await asyncio.sleep(0.05)
            question = asyncio.create_task(line.read("Answer:"))
            await asyncio.sleep(0.05)
            assert not question.done()
            pipe.send_text("answer\r")
            assert await asyncio.wait_for(question, 1) == "answer"
            assert line._buffer.text == "draft"
            assert await line.read("❯") == "queued chat"
        finally:
            await line.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("keys,expected", [
    ("\r", PermissionResponse.ALLOW),
    ("y", PermissionResponse.ALLOW),
    ("Y", PermissionResponse.ALLOW),
    ("s", PermissionResponse.ALLOW_SESSION),
    ("a", PermissionResponse.ALLOW_ALWAYS),
    ("\x1b[B\r", PermissionResponse.ALLOW_SESSION),
    ("3", PermissionResponse.ALLOW_ALWAYS),
    ("n", PermissionResponse.DENY),
    ("\x1b", PermissionResponse.DENY),
])
async def test_approval_keyboard_preserves_chat(keys, expected):
    with create_pipe_input() as pipe, create_app_session(input=pipe, output=DummyOutput()):
        line = _LineInput(LineTranscript(io.StringIO()))
        await line.start()
        try:
            pipe.send_text("queued\rdraft")
            await asyncio.sleep(0.05)
            approval = asyncio.create_task(line.approve(
                PermissionRequest("one", "Bash", "Search documents", {"command": "find ."}, allow_session=True),
                str(Path.home()),
            ))
            await asyncio.sleep(0.05)
            assert not approval.done()
            pipe.send_text(keys)
            assert await asyncio.wait_for(approval, 1) == expected
            assert line._buffer.text == "draft"
            assert await line.read("❯") == "queued"
            assert line._approval is None
        finally:
            await line.close()


@pytest.mark.asyncio
async def test_restricted_approval_and_consecutive_requests():
    with create_pipe_input() as pipe, create_app_session(input=pipe, output=DummyOutput()):
        line = _LineInput(LineTranscript(io.StringIO()))
        await line.start()
        try:
            for expected, key in [(PermissionResponse.DENY, "n"), (PermissionResponse.ALLOW, "y")]:
                approval = asyncio.create_task(line.approve(
                    PermissionRequest("one", "Bash", "Reason", {"command": "pwd"}, allow_session=False, allow_always=False),
                    "/tmp",
                ))
                await asyncio.sleep(0.05)
                assert len(line._approval.choices) == 3
                pipe.send_text("sa")
                await asyncio.sleep(0.05)
                assert not approval.done()
                pipe.send_text(key)
                assert await asyncio.wait_for(approval, 1) == expected
        finally:
            await line.close()


@pytest.mark.asyncio
async def test_cancel_approval_restores_draft_and_removes_panel():
    with create_pipe_input() as pipe, create_app_session(input=pipe, output=DummyOutput()):
        line = _LineInput(LineTranscript(io.StringIO()))
        await line.start()
        try:
            pipe.send_text("draft")
            await asyncio.sleep(0.05)
            approval = asyncio.create_task(line.approve(PermissionRequest("one", "Bash", "Reason", {}), "/tmp"))
            await asyncio.sleep(0.05)
            approval.cancel()
            with pytest.raises(asyncio.CancelledError):
                await approval
            assert line._approval is None
            assert line._buffer.text == "draft"
        finally:
            await line.close()


def test_approval_renders_complete_arguments_without_terminal_controls_or_duplicates():
    from birdcode.terminal_approval import ApprovalPanel

    command = "find . -name '*.md'"
    panel = ApprovalPanel(PermissionRequest("one", "Bash", command, {"command": command}), "/tmp")
    assert "\n".join(panel.details(80)).count(command) == 1
    panel = ApprovalPanel(PermissionRequest("one", "ReadFile", "\x1b[2Jreason", {"file_path": "项目/文件.md"}), "/tmp")
    assert "\x1b" not in "\n".join(panel.details(20))
    assert "项目/文件.md" in "".join(panel.details(20))


@pytest.mark.asyncio
@pytest.mark.parametrize("key,expected", [("s", PermissionResponse.DENY), ("yes", PermissionResponse.ALLOW), ("a", PermissionResponse.ALLOW_ALWAYS), (None, PermissionResponse.DENY)])
async def test_noninteractive_approval_obeys_request_capabilities(key, expected):
    line = _LineInput(LineTranscript(io.StringIO()), input_fn=lambda prompt: key)
    result = await line.approve(PermissionRequest("one", "Bash", "pwd", {"command": "pwd"}), "/tmp")
    assert result == expected


@pytest.mark.asyncio
async def test_rejection_with_feedback_reads_one_line_and_keeps_chat():
    with create_pipe_input() as pipe, create_app_session(input=pipe, output=DummyOutput()):
        line = _LineInput(LineTranscript(io.StringIO()))
        await line.start()
        try:
            pipe.send_text("queued\rdraft")
            await asyncio.sleep(0.05)
            approval = asyncio.create_task(line.approve(
                PermissionRequest("one", "Bash", "Reason", {"command": "rm -r build"}),
                "/tmp",
            ))
            await asyncio.sleep(0.05)
            pipe.send_text("t")
            await asyncio.sleep(0.05)
            assert not approval.done()
            pipe.send_text("only delete build/tmp\r")
            result = await asyncio.wait_for(approval, 1)
            assert result == PermissionAnswer(PermissionResponse.DENY, "only delete build/tmp")
            assert result.value == "deny"
            assert line._approval is None
            assert await line.read("❯") == "queued"
        finally:
            await line.close()


@pytest.mark.asyncio
async def test_noninteractive_rejection_with_feedback():
    answers = iter(["t", "use the staging config"])
    line = _LineInput(LineTranscript(io.StringIO()), input_fn=lambda prompt: next(answers))
    result = await line.approve(PermissionRequest("one", "Bash", "pwd", {"command": "pwd"}), "/tmp")
    assert result == PermissionAnswer(PermissionResponse.DENY, "use the staging config")
