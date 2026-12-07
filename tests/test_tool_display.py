import asyncio
import io
from types import SimpleNamespace

import pytest

from birdcode.conversation import ConversationManager, ToolResultBlock, ToolUseBlock
from birdcode.line_terminal import LineTerminalRunner, LineTranscript
from birdcode.runtime.events import (
    LoopComplete, PermissionRequest, PermissionResponse, StreamText,
    ToolResultEvent, ToolUseEvent,
)


class ReplayAgent:
    def __init__(self, events):
        self.events = events
        self.calls = 0
        self.responses = []
        self.registry = SimpleNamespace(get=lambda name: None)
        self.permission_mode = SimpleNamespace(value="default")
        self.permission_checker = None
        self.total_input_tokens = self.total_output_tokens = 0

    def submit_interrupt_response(self, request_id, response):
        self.responses.append((request_id, response))

    async def run(self, conversation):
        self.calls += 1
        for event in self.events:
            if isinstance(event, ToolUseEvent):
                conversation.add_assistant_message("", tool_uses=[
                    ToolUseBlock(event.tool_id, event.tool_name, event.arguments),
                ])
            elif isinstance(event, ToolResultEvent):
                conversation.add_tool_results_message([
                    ToolResultBlock(event.tool_id, event.output, event.is_error),
                ])
            yield event
        yield LoopComplete(1)


async def run_events(events, inputs=("hello", "/exit")):
    output = io.StringIO()
    agent = ReplayAgent(events)
    answers = iter(inputs)
    runner = LineTerminalRunner(
        agent, transcript=LineTranscript(output), input_fn=lambda prompt: next(answers),
    )
    await runner.run()
    return runner, agent, output.getvalue()


@pytest.mark.asyncio
async def test_success_is_one_summary_and_keeps_output_for_explicit_details():
    raw = "STDOUT:\n" + "private file list\n" * 200
    runner, agent, rendered = await run_events([
        StreamText("我来看看。"),
        ToolUseEvent("Bash", "one", {"command": "ls -la"}),
        ToolResultEvent("one", "Bash", raw, False, 0.2),
        StreamText("已经看完了。"),
    ])
    assert "  ✓ 命令 · ls -la" in rendered
    assert rendered.count("ls -la") == 1
    assert "[tool]" not in rendered
    assert "{'command'" not in rendered
    assert "private file list" not in rendered
    assert rendered.index("我来看看。") < rendered.index("✓") < rendered.index("已经看完了。")
    assert "/tools" in runner._command_values()
    # The display must not shorten what the model receives.
    assert runner._conversation.history[-1].tool_results[0].content == raw
    # Context compaction must not discard the hidden UI output.
    runner._conversation.history.clear()
    before = runner.transcript.stream.getvalue()
    assert await runner._dispatch_command("/tools 1", runner._conversation)
    details = runner.transcript.stream.getvalue()[len(before):]
    assert raw.rstrip() in details
    assert '"command": "ls -la"' in details
    assert agent.calls == 1


@pytest.mark.asyncio
async def test_failure_shows_brief_reason_and_retains_long_error_details():
    raw = "STDOUT:\n\nSTDERR:\npermission denied\n" + "trace detail\n" * 200
    runner, _, rendered = await run_events([
        ToolUseEvent("Bash", "one", {"command": "make"}),
        ToolResultEvent("one", "Bash", raw, True, 0.2),
    ])
    assert "  × 命令 · make" in rendered
    assert "permission denied" in rendered
    assert "trace detail" not in rendered
    before = runner.transcript.stream.getvalue()
    await runner._dispatch_command("/tools last", runner._conversation)
    assert raw.rstrip() in runner.transcript.stream.getvalue()[len(before):]


@pytest.mark.asyncio
async def test_parallel_results_and_details_match_call_ids():
    runner, _, rendered = await run_events([
        ToolUseEvent("ReadFile", "one", {"file_path": "a.py"}),
        ToolUseEvent("Grep", "two", {"pattern": "target", "path": "."}),
        ToolResultEvent("two", "Grep", "second output", False, 0.1),
        ToolResultEvent("one", "ReadFile", "first output", False, 0.2),
    ])
    assert "✓ 读取文件 · a.py" in rendered
    assert "✓ 搜索内容 · target" in rendered
    for number, expected, absent in [(1, "first output", "second output"), (2, "second output", "first output")]:
        before = runner.transcript.stream.getvalue()
        await runner._dispatch_command(f"/tools {number}", runner._conversation)
        detail = runner.transcript.stream.getvalue()[len(before):]
        assert expected in detail and absent not in detail


@pytest.mark.asyncio
async def test_reused_call_id_in_later_batch_keeps_distinct_records():
    runner, _, rendered = await run_events([
        ToolUseEvent("Bash", "same", {"command": "pwd"}),
        ToolResultEvent("same", "Bash", "first batch", False, 0.1),
        ToolUseEvent("Bash", "same", {"command": "ls"}),
        ToolResultEvent("same", "Bash", "second batch", False, 0.1),
    ])
    assert rendered.count("✓ 命令") == 2
    before = runner.transcript.stream.getvalue()
    await runner._dispatch_command("/tools 2", runner._conversation)
    details = runner.transcript.stream.getvalue()[len(before):]
    assert '"command": "ls"' in details
    assert "second batch" in details and "first batch" not in details


@pytest.mark.asyncio
async def test_approval_prompt_and_denial_remain_visible():
    _, agent, rendered = await run_events([
        ToolUseEvent("WriteFile", "one", {"file_path": "a.txt", "content": "hidden body"}),
        PermissionRequest("approval", "WriteFile", "写入 a.txt，需要批准", {}),
        ToolResultEvent("one", "WriteFile", "用户拒绝了操作", True, 0),
    ], inputs=("hello", "n", "/exit"))
    assert "写入 a.txt，需要批准" in rendered
    assert "用户拒绝了操作" in rendered
    assert "hidden body" not in rendered
    assert agent.responses == [("approval", PermissionResponse.DENY)]


@pytest.mark.asyncio
async def test_details_handle_no_calls_invalid_selection_and_session_switch():
    runner, agent, _ = await run_events([])
    for command in ["/tools", "/tools 0", "/tools nope"]:
        assert await runner._dispatch_command(command, runner._conversation)
    assert agent.calls == 1
    restored = ConversationManager()
    restored.add_assistant_message("", tool_uses=[ToolUseBlock("old", "Bash", {"command": "pwd"})])
    restored.add_tool_results_message([ToolResultBlock("old", "saved output")])
    runner._set_conversation(restored)
    await runner._dispatch_command("/tools 1", restored)
    assert "saved output" in runner.transcript.stream.getvalue()
    for command, expected in [("/tools 0", "工具记录不存在"), ("/tools nope", "用法"), ("/tools 99", "工具记录不存在")]:
        before = runner.transcript.stream.getvalue()
        await runner._dispatch_command(command, restored)
        assert expected in runner.transcript.stream.getvalue()[len(before):]
    runner._set_conversation(ConversationManager())
    before = runner.transcript.stream.getvalue()
    await runner._dispatch_command("/tools", runner._conversation)
    assert "暂无工具执行记录" in runner.transcript.stream.getvalue()[len(before):]


@pytest.mark.asyncio
async def test_cancelled_tool_is_not_presented_as_success():
    class CancellingAgent(ReplayAgent):
        async def run(self, conversation):
            yield ToolUseEvent("Bash", "one", {"command": "sleep 30"})
            raise asyncio.CancelledError

    output = io.StringIO()
    runner = LineTerminalRunner(
        CancellingAgent([]), transcript=LineTranscript(output), input_fn=lambda prompt: "",
    )
    conversation = ConversationManager()
    await runner._run_turn("hello", conversation)
    assert "已取消" in output.getvalue()
    assert "✓" not in output.getvalue()
    runner.show_tool_details("1")
    assert "状态: 已取消" in output.getvalue()
