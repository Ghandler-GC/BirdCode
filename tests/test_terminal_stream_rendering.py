"""Exercise redraws against terminal cells, not just the bytes written."""

from pathlib import Path
import asyncio
from types import SimpleNamespace

import pytest
from prompt_toolkit.application import create_app_session
from prompt_toolkit.data_structures import Size
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput
from prompt_toolkit.utils import get_cwidth

from birdcode.line_terminal import LineTerminalRunner, LineTranscript, _LineInput
from birdcode.conversation import ConversationManager
from birdcode.runtime.events import LoopComplete, PermissionRequest, PermissionResponse, StreamText, ToolResultEvent, ToolUseEvent


class CellOutput(DummyOutput):
    """Small terminal surface implementing the renderer's cursor/erase calls."""

    def __init__(self):
        self.x = 0
        self.y = 0
        self.cells = {}

    def get_size(self):
        return Size(rows=30, columns=60)

    def write(self, text):
        for char in text:
            if char == "\r":
                self.x = 0
            elif char == "\n":
                self.y += 1
                self.x = 0
            else:
                width = get_cwidth(char)
                if self.x + width > self.get_size().columns:
                    self.y += 1
                    self.x = 0
                self.cells[self.y, self.x] = char
                for offset in range(1, width):
                    self.cells[self.y, self.x + offset] = ""
                self.x += width

    def cursor_backward(self, amount):
        self.x = max(0, self.x - amount)

    def cursor_forward(self, amount):
        self.x += amount

    def cursor_up(self, amount):
        self.y = max(0, self.y - amount)

    def cursor_down(self, amount):
        self.y += amount

    def erase_down(self):
        self.cells = {
            pos: value for pos, value in self.cells.items()
            if pos < (self.y, self.x)
        }

    def erase_end_of_line(self):
        self.cells = {
            pos: value for pos, value in self.cells.items()
            if pos[0] != self.y or pos[1] < self.x
        }

    def visible(self):
        last_row = max((pos[0] for pos in self.cells), default=0)
        return "\n".join(
            "".join(self.cells.get((y, x), " ") for x in range(60)).rstrip()
            for y in range(last_row + 1)
        ).rstrip()


@pytest.mark.asyncio
@pytest.mark.parametrize("chunks", [
    ["Hello", " world", "."],
    ["你好", "！我是 BirdCode", "。"],
    ["第一行\n\n第", "二行", "。\n最后", "一行。"],
    ["中文回复" * 8, "，换行之前也应该保留", "。"],
])
async def test_stream_survives_real_application_redraws(chunks):
    surface = CellOutput()
    runner = LineTerminalRunner.__new__(LineTerminalRunner)
    runner.transcript = LineTranscript(surface)
    runner._output_queue = asyncio.Queue()
    runner._output_worker_task = None
    runner._stream_active = False
    with create_pipe_input() as pipe, create_app_session(input=pipe, output=surface):
        runner.input = _LineInput(
            runner.transcript, statusline=lambda: "Ready",
            pre_run=runner._start_output_worker,
        )
        await runner.input.start()
        # Tasks created by the application's pre_run inherit its context.
        await asyncio.sleep(0)
        runner._append_transcript(None, "USER hello")
        await runner.drain_output()
        expected = ""
        try:
            pipe.send_text("next question")
            await asyncio.sleep(0.03)
            for chunk in chunks:
                expected += chunk
                runner._stream_transcript(chunk)
                runner._stream_active = True
                await runner.drain_output()
                runner.input._application.invalidate()
                await asyncio.sleep(0.03)
                # Normalize visual wrapping while retaining logical blank lines.
                visible = surface.visible().replace("\n", "")
                assert expected.replace("\n", "") in visible
                assert "next question" in visible
                assert runner.input._buffer.text == "next question"
            runner._finish_stream()
            runner._append_transcript("tool", "done")
            await runner.drain_output()
            visible = surface.visible().replace("\n", "")
            assert expected.replace("\n", "") in visible
            assert visible.count(expected.replace("\n", "")) == 1
            assert visible.index(expected.replace("\n", "")) < visible.index("[tool] done")
        finally:
            await runner._stop_output_worker()
            await runner.input.close()
        # The response must remain in scrollback after the editor disappears.
        assert expected.replace("\n", "") in surface.visible().replace("\n", "")
        if all(sum(get_cwidth(char) for char in line) <= 60 for line in expected.split("\n")):
            assert expected in surface.visible()


@pytest.mark.asyncio
async def test_compact_tool_record_and_reply_survive_redraw_and_completion():
    started = asyncio.Event()
    release = asyncio.Event()

    class Agent:
        registry = SimpleNamespace(get=lambda name: None)
        permission_mode = SimpleNamespace(value="default")
        permission_checker = None
        total_input_tokens = total_output_tokens = 0

        async def run(self, conversation):
            yield StreamText("我来查看目录。")
            yield ToolUseEvent("Bash", "one", {"command": "ls -la"})
            started.set()
            await release.wait()
            yield ToolResultEvent("one", "Bash", "STDOUT:\nraw file list", False, 0.1)
            yield StreamText("目录包含")
            await asyncio.sleep(0.03)
            yield StreamText("项目和配置文件。")
            yield LoopComplete(1)

    surface = CellOutput()
    with create_pipe_input() as pipe, create_app_session(input=pipe, output=surface):
        runner = LineTerminalRunner(Agent(), transcript=LineTranscript(surface))
        runner.input.statusline = lambda: runner._run_state
        await runner.input.start()
        await asyncio.sleep(0)
        turn = asyncio.create_task(runner._run_turn("查看目录", ConversationManager()))
        try:
            await asyncio.wait_for(started.wait(), timeout=1)
            await runner.drain_output()
            await asyncio.sleep(0.03)
            assert "命令 · ls -la" in surface.visible()
            assert "✓" not in surface.visible()
            release.set()
            await asyncio.wait_for(turn, timeout=1)
            await runner.drain_output()
            visible = surface.visible()
            assert visible.count("✓ 命令 · ls -la") == 1
            assert "raw file list" not in visible and "[tool]" not in visible
            assert "目录包含项目和配置文件。" in visible
            assert visible.index("我来查看目录。") < visible.index("✓") < visible.index("目录包含")
        finally:
            release.set()
            await turn
            await runner._stop_output_worker()
            await runner.input.close()
        assert "目录包含项目和配置文件。" in surface.visible()


@pytest.mark.asyncio
@pytest.mark.parametrize("rows,columns", [(30, 60), (16, 32)])
async def test_working_animation_approval_scroll_and_reply_use_real_cells(rows, columns):
    started = asyncio.Event()
    release = asyncio.Event()
    response = []
    steered = []
    command = f"find {Path.home() / 'projects'} " + " -name 'a-very-long-document-name.md'" * 15 + " END_OF_COMMAND"

    class Surface(CellOutput):
        def get_size(self):
            return Size(rows=rows, columns=columns)

    class Agent:
        registry = SimpleNamespace(get=lambda name: None)
        permission_mode = SimpleNamespace(value="default")
        permission_checker = None
        total_input_tokens = total_output_tokens = 0
        work_dir = str(Path.home())

        async def run(self, conversation):
            started.set()
            await release.wait()
            yield StreamText("查看文档。")
            yield ToolUseEvent("Bash", "one", {"command": command})
            yield PermissionRequest("req", "Bash", "搜索项目文档", {"command": command}, allow_session=True)
            yield ToolResultEvent("one", "Bash", "raw output", False, 0.1)
            yield StreamText("文档搜索完成。")
            yield LoopComplete(1)

        def submit_interrupt_response(self, request_id, answer):
            response.append(answer)

        def steer(self, text):
            steered.append(text)

    surface = Surface()
    with create_pipe_input() as pipe, create_app_session(input=pipe, output=surface):
        runner = LineTerminalRunner(Agent(), transcript=LineTranscript(surface))
        await runner.input.start()
        await asyncio.sleep(0)
        turn = asyncio.create_task(runner._run_turn("查看文档", ConversationManager()))
        try:
            await asyncio.wait_for(started.wait(), 1)
            await asyncio.sleep(0.05)
            first_tick = runner._working_tick
            assert "Working" in surface.visible()
            pipe.send_text("queued\rdraft")
            await asyncio.sleep(0.15)
            assert runner._working_tick > first_tick
            release.set()
            for _ in range(30):
                if runner.input._approval is not None:
                    break
                await asyncio.sleep(0.02)
            assert runner.input._approval is not None
            paused_tick = runner._working_tick
            await asyncio.sleep(0.15)
            assert runner._working_tick == paused_tick
            visible = surface.visible()
            assert "需要批准操作" in visible
            assert "允许这一次" in visible and "拒绝" in visible
            assert "Working" not in visible
            assert "Ask BirdCode" not in visible and "[permission]" not in visible
            pipe.send_text("\x1b[6~" * 25)
            await asyncio.sleep(0.1)
            assert "END_OF_COMMAND" in surface.visible().replace("\n", "")
            assert "允许这一次" in surface.visible()
            pipe.send_text("y")
            await asyncio.wait_for(turn, 1)
            await runner.drain_output()
            assert response == [PermissionResponse.ALLOW]
            # Text sent while the model works is steering for this turn; the
            # unsent draft stays in the editor through the approval.
            assert steered == ["queued"]
            assert runner.input._buffer.text == "draft"
            assert "文档搜索完成。" in surface.visible()
            assert "[permission]" not in surface.visible()
            assert runner._tool_status_task is None
            assert runner._render_working() == ""
        finally:
            release.set()
            if not turn.done():
                turn.cancel()
            await turn
            await runner._stop_output_worker()
            await runner.input.close()


@pytest.mark.asyncio
async def test_escape_settles_parallel_tools_with_one_cancel_message():
    ready = asyncio.Event()

    class Agent:
        registry = SimpleNamespace(get=lambda name: None)
        permission_mode = SimpleNamespace(value="default")
        permission_checker = None
        total_input_tokens = total_output_tokens = 0

        async def run(self, conversation):
            yield ToolUseEvent("Bash", "one", {"command": "sleep 30"})
            yield ToolUseEvent("Bash", "two", {"command": "sleep 60"})
            ready.set()
            await asyncio.Event().wait()

    surface = CellOutput()
    with create_pipe_input() as pipe, create_app_session(input=pipe, output=surface):
        runner = LineTerminalRunner(Agent(), transcript=LineTranscript(surface))
        await runner.input.start()
        turn = asyncio.create_task(runner._run_turn("run", ConversationManager()))
        try:
            await asyncio.wait_for(ready.wait(), 1)
            pipe.send_text("draft\x1b")
            await asyncio.wait_for(turn, 1)
            await runner.drain_output()
            assert surface.visible().count("本回合已取消。") == 1
            assert "已停止等待" not in surface.visible()
            assert "×" not in surface.visible() and "✓" not in surface.visible()
            assert all(record.state == "已取消" for record in runner._tool_records)
            assert runner.input._buffer.text == "draft"
            assert not runner._pending_tools
            assert runner._tool_status_task is None
        finally:
            if not turn.done():
                turn.cancel()
            await turn
            await runner._stop_output_worker()
            await runner.input.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("rows,columns", [(30, 60), (16, 32), (6, 60)])
async def test_mode_selector_repaints_without_changing_mode_before_confirmation(rows, columns):
    from birdcode.permissions import PermissionMode

    class Surface(CellOutput):
        def get_size(self):
            return Size(rows=rows, columns=columns)

    class Agent:
        registry = SimpleNamespace(get=lambda name: None)
        permission_mode = PermissionMode.DEFAULT
        permission_checker = None
        total_input_tokens = total_output_tokens = 0

        def set_permission_mode(self, mode):
            self.permission_mode = mode

    surface = Surface()
    with create_pipe_input() as pipe, create_app_session(input=pipe, output=surface):
        agent = Agent()
        runner = LineTerminalRunner(agent, transcript=LineTranscript(surface))
        await runner.input.start()
        await asyncio.sleep(0)
        pipe.send_text("draft")
        await asyncio.sleep(0.05)
        command = asyncio.create_task(runner._dispatch_command("/permissions", ConversationManager()))
        try:
            await asyncio.sleep(0.1)
            assert "选择权限模式" in surface.visible()
            assert "Default （当前）" in surface.visible()
            assert "draft" not in surface.visible()
            pipe.send_text("\x1b[B" * 4)
            await asyncio.sleep(0.1)
            assert agent.permission_mode is PermissionMode.DEFAULT
            assert "Full Access" in surface.visible()
            assert "沙箱限制" in surface.visible()
            pipe.send_text("\r")
            await asyncio.wait_for(command, 1)
            await runner.drain_output()
            await asyncio.sleep(0.05)
            assert agent.permission_mode is PermissionMode.BYPASS
            assert runner.input._buffer.text == "draft"
            assert "draft" in surface.visible()
            assert "Full Access" in surface.visible()
            assert "选择权限模式" not in surface.visible()
            assert "[permission]" not in surface.visible()
        finally:
            if not command.done():
                command.cancel()
            await runner._stop_output_worker()
            await runner.input.close()


async def _start_live_runner(surface):
    runner = LineTerminalRunner.__new__(LineTerminalRunner)
    runner.transcript = LineTranscript(surface)
    runner._output_queue = asyncio.Queue()
    runner._output_worker_task = None
    runner._stream_active = False
    runner.input = _LineInput(
        runner.transcript, statusline=lambda: "Ready",
        pre_run=runner._start_output_worker,
    )
    await runner.input.start()
    await asyncio.sleep(0)
    return runner


def _count_terminal_suspensions(monkeypatch):
    """Each run_in_terminal erases the whole editor in a separate terminal write."""
    import prompt_toolkit.application as application_module

    calls = []
    original = application_module.run_in_terminal

    def counting(operation, *args, **kwargs):
        calls.append(operation)
        return original(operation, *args, **kwargs)

    monkeypatch.setattr(application_module, "run_in_terminal", counting)
    return calls


def _count_history_writes(monkeypatch, runner):
    """Each history write repaints the editor once."""
    writes = []
    original = runner._run_terminal_operation

    async def counting(operation):
        writes.append(operation)
        return await original(operation)

    monkeypatch.setattr(runner, "_run_terminal_operation", counting)
    return writes


@pytest.mark.asyncio
async def test_partial_line_stream_chunks_do_not_erase_the_editor(monkeypatch):
    surface = CellOutput()
    with create_pipe_input() as pipe, create_app_session(input=pipe, output=surface):
        runner = await _start_live_runner(surface)
        calls = _count_terminal_suspensions(monkeypatch)
        writes = _count_history_writes(monkeypatch, runner)
        try:
            for chunk in ["逐", "字", "输出", "的", "半行", "回复"]:
                runner._stream_transcript(chunk)
                runner._stream_active = True
                await runner.drain_output()
            await asyncio.sleep(0.03)
            assert "逐字输出的半行回复" in surface.visible()
            assert writes == []
            runner._finish_stream()
            await runner.drain_output()
            assert len(writes) == 1
            assert calls == []
        finally:
            await runner._stop_output_worker()
            await runner.input.close()
        assert surface.visible().count("逐字输出的半行回复") == 1


@pytest.mark.asyncio
async def test_completed_stream_lines_reach_scrollback_in_batches(monkeypatch):
    surface = CellOutput()
    lines = [f"第 {index} 行" for index in range(6)]
    with create_pipe_input() as pipe, create_app_session(input=pipe, output=surface):
        runner = await _start_live_runner(surface)
        calls = _count_terminal_suspensions(monkeypatch)
        writes = _count_history_writes(monkeypatch, runner)
        try:
            for line in lines:
                runner._stream_transcript(line + "\n")
                runner._stream_active = True
                await runner.drain_output()
            await asyncio.sleep(0.03)
            visible = surface.visible()
            assert all(line in visible for line in lines)
            assert len(writes) <= 1
            runner._finish_stream()
            runner._append_transcript("tool", "done")
            await runner.drain_output()
            assert len(writes) <= 3
            assert calls == []
            visible = surface.visible()
            assert all(visible.count(line) == 1 for line in lines)
            assert visible.index(lines[-1]) < visible.index("[tool] done")
        finally:
            await runner._stop_output_worker()
            await runner.input.close()


@pytest.mark.asyncio
async def test_pending_stream_lines_are_committed_after_a_quiet_period(monkeypatch):
    surface = CellOutput()
    with create_pipe_input() as pipe, create_app_session(input=pipe, output=surface):
        runner = await _start_live_runner(surface)
        writes = _count_history_writes(monkeypatch, runner)
        try:
            runner._stream_transcript("已完成的一行\n还没写完")
            runner._stream_active = True
            await runner.drain_output()
            for _ in range(50):
                if writes:
                    break
                await asyncio.sleep(0.02)
            assert len(writes) == 1
            assert runner._live_stream_committed == ""
            assert runner.input._streaming_text == "还没写完"
        finally:
            runner._finish_stream()
            await runner._stop_output_worker()
            await runner.input.close()
        visible = surface.visible()
        assert visible.count("已完成的一行") == 1 and visible.count("还没写完") == 1


@pytest.mark.asyncio
async def test_fallback_terminal_suspension_is_wrapped_in_synchronized_output(monkeypatch):
    import io

    import prompt_toolkit.application as application_module
    from prompt_toolkit.output.vt100 import Vt100_Output

    data = io.StringIO()
    output = Vt100_Output(data, lambda: Size(rows=24, columns=80), term="xterm")
    runner = LineTerminalRunner.__new__(LineTerminalRunner)
    runner.transcript = LineTranscript(data)
    runner._output_queue = asyncio.Queue()
    runner._output_worker_task = None
    runner._stream_active = False
    runner.input = SimpleNamespace(
        application_running=True,
        _application=SimpleNamespace(output=output),
        set_streaming_text=lambda text: None,
    )

    async def fake_run_in_terminal(operation):
        output.write_raw("<erase>")
        output.flush()
        operation()
        output.write_raw("<redraw>")
        output.flush()

    monkeypatch.setattr(application_module, "run_in_terminal", fake_run_in_terminal)
    runner._start_output_worker()
    runner._append_transcript("tool", "record")
    await runner.drain_output()
    await runner._stop_output_worker()

    assert data.getvalue() == "\x1b[?2026h<erase>[tool] record\n<redraw>\x1b[?2026l"


@pytest.mark.asyncio
async def test_tall_stream_preview_is_committed_before_it_outgrows_the_screen(monkeypatch):
    surface = CellOutput()  # 30 rows: the preview may hold fewer than 10.
    lines = [f"长回复第 {index} 行" for index in range(12)]
    with create_pipe_input() as pipe, create_app_session(input=pipe, output=surface):
        runner = await _start_live_runner(surface)
        writes = _count_history_writes(monkeypatch, runner)
        try:
            runner._stream_transcript("\n".join(lines) + "\n尾")
            runner._stream_active = True
            await runner.drain_output()
            assert len(writes) == 1
            assert runner._live_stream_committed == ""
            assert runner.input._streaming_text == "尾"
        finally:
            runner._finish_stream()
            await runner._stop_output_worker()
            await runner.input.close()
        visible = surface.visible()
        assert all(visible.count(line) == 1 for line in lines)


class _WriteLog:
    """A non-tty stdout that keeps each terminal write separate."""

    encoding = "utf-8"

    def __init__(self):
        self.writes = []

    def write(self, data):
        self.writes.append(data)
        return len(data)

    def flush(self):
        pass

    def isatty(self):
        return False


@pytest.mark.asyncio
async def test_history_and_editor_repaint_reach_the_terminal_in_one_write(monkeypatch):
    from prompt_toolkit.output.vt100 import Vt100_Output

    stdout = _WriteLog()
    output = Vt100_Output(stdout, lambda: Size(rows=24, columns=80), term="xterm")
    with create_pipe_input() as pipe, create_app_session(input=pipe, output=output):
        runner = LineTerminalRunner.__new__(LineTerminalRunner)
        runner.transcript = LineTranscript(stdout)
        runner._output_queue = asyncio.Queue()
        runner._output_worker_task = None
        runner._stream_active = False
        runner.input = _LineInput(
            runner.transcript, statusline=lambda: "Ready",
            pre_run=runner._start_output_worker,
        )
        await runner.input.start()
        await asyncio.sleep(0.05)
        calls = _count_terminal_suspensions(monkeypatch)
        try:
            stdout.writes.clear()
            runner._append_transcript("tool", "第一条记录")
            await runner.drain_output()
            assert calls == []
            frames = [write for write in stdout.writes if "第一条记录" in write]
            assert len(frames) == 1
            frame = frames[0]
            # Erase, history and the repainted prompt share a single write
            # inside the synchronized update, so no blank frame is shown.
            assert frame.startswith("\x1b[?2026h")
            assert frame.index("\x1b[J") < frame.index("第一条记录") < frame.index("❯")
            assert "\x1b[?2026l" in "".join(stdout.writes[stdout.writes.index(frame):])
        finally:
            await runner._stop_output_worker()
            await runner.input.close()


@pytest.mark.asyncio
async def test_history_insert_falls_back_while_another_program_owns_the_terminal(monkeypatch):
    surface = CellOutput()
    with create_pipe_input() as pipe, create_app_session(input=pipe, output=surface):
        runner = await _start_live_runner(surface)
        calls = _count_terminal_suspensions(monkeypatch)
        try:
            runner.input._application._running_in_terminal = True
            runner._append_transcript("tool", "占用期间的记录")
            await asyncio.sleep(0.05)
            runner.input._application._running_in_terminal = False
            await runner.drain_output()
            assert len(calls) == 1
            assert surface.visible().count("占用期间的记录") == 1
        finally:
            await runner._stop_output_worker()
            await runner.input.close()


def _thinking_agent(*events):
    class Agent:
        registry = SimpleNamespace(get=lambda name: None)
        permission_mode = SimpleNamespace(value="default")
        permission_checker = None
        total_input_tokens = total_output_tokens = 0

        async def run(self, conversation):
            for event in events:
                yield event
                await asyncio.sleep(0)
            yield LoopComplete(1)

    return Agent()


@pytest.mark.asyncio
async def test_user_message_thinking_and_reply_are_visually_separated():
    from birdcode.runtime.events import ThinkingText

    surface = CellOutput()
    agent = _thinking_agent(
        ThinkingText("用户在打招呼。\n简短回答"), ThinkingText("即可。"), StreamText("你好，有什么可以帮你的？"),
    )
    with create_pipe_input() as pipe, create_app_session(input=pipe, output=surface):
        runner = LineTerminalRunner(agent, transcript=LineTranscript(surface))
        await runner.input.start()
        await asyncio.sleep(0)
        try:
            await asyncio.wait_for(runner._run_turn("你好", ConversationManager()), 2)
            await runner.drain_output()
        finally:
            await runner._stop_output_worker()
            await runner.input.close()
    rows = surface.visible().split("\n")
    user = next(index for index, row in enumerate(rows) if row.strip() == "❯ 你好")
    assert rows[user - 1].strip() == "" if user else True
    assert rows[user + 1].strip() == ""
    assert rows[user + 2].strip() == "思考"
    assert rows[user + 3] == "  用户在打招呼。"
    assert rows[user + 4] == "  简短回答即可。"
    assert rows[user + 5].strip() == ""
    assert rows[user + 6] == "你好，有什么可以帮你的？"
    assert "\x1b" not in surface.visible()


class _TtyWriteLog(_WriteLog):
    def isatty(self):
        return True


async def _run_styled_turn(agent, text, background=(0, 0, 0)):
    from prompt_toolkit.output.vt100 import Vt100_Output

    stdout = _TtyWriteLog()
    output = Vt100_Output(stdout, lambda: Size(rows=24, columns=40), term="xterm")
    with create_pipe_input() as pipe, create_app_session(input=pipe, output=output):
        runner = LineTerminalRunner(agent, transcript=LineTranscript(stdout))
        runner.input._terminal_background = background
        await runner.input.start()
        await asyncio.sleep(0.05)
        stdout.writes.clear()
        try:
            await asyncio.wait_for(runner._run_turn(text, ConversationManager()), 2)
            await runner.drain_output()
        finally:
            await runner._stop_output_worker()
            await runner.input.close()
    return "".join(stdout.writes)


def _sgr_before(written, text):
    """The last SGR sequence written before ``text``."""
    import re

    head = written[: written.index(text)]
    codes = re.findall(r"\x1b\[[0-9;]*m", head)
    return codes[-1] if codes else ""


@pytest.mark.asyncio
async def test_history_styles_user_message_and_thinking_on_a_terminal():
    from birdcode.runtime.events import ThinkingText

    written = await _run_styled_turn(
        _thinking_agent(ThinkingText("先想一想\n"), StreamText("回复正文\n")), "你好呀",
    )
    user_style = _sgr_before(written, "❯ 你好呀")
    assert "48;" in user_style and ";1m" in user_style
    # The user row is filled to the terminal width so the tint reads as a block.
    assert " ❯ 你好呀" + " " * (40 - 1 - 2 - 6) + "\x1b[0m" in written
    assert _sgr_before(written, "思考") == "\x1b[0;2m"
    thinking_style = _sgr_before(written, "先想一想")
    assert ";2;3m" in thinking_style or thinking_style.endswith("[0;2;3m")
    assert _sgr_before(written, "回复正文") == "\x1b[0m"


@pytest.mark.asyncio
async def test_user_message_is_bold_without_a_known_background():
    written = await _run_styled_turn(
        _thinking_agent(StreamText("好的\n")), "无底色", background=None,
    )
    user_style = _sgr_before(written, "❯ 无底色")
    assert "48;" not in user_style and user_style.endswith(";1m")
    assert "❯ 无底色\x1b[0m" in written


@pytest.mark.asyncio
async def test_model_escape_sequences_are_still_stripped_when_history_is_styled():
    from birdcode.runtime.events import ThinkingText

    written = await _run_styled_turn(
        _thinking_agent(
            ThinkingText("想\x1b]0;evil\x07法\n"), StreamText("红\x1b[31m色\x1b[2J\n"),
        ),
        "请\x1b[5m求",
    )
    assert "\x1b[31m" not in written and "\x1b]0;evil" not in written
    assert "\x1b[2J" not in written and "\x1b[5m" not in written
    assert "想法" in written and "红色" in written and "请求" in written


@pytest.mark.asyncio
async def test_thinking_preview_uses_the_thinking_style_while_streaming():
    from birdcode.runtime.events import ThinkingText

    surface = CellOutput()
    with create_pipe_input() as pipe, create_app_session(input=pipe, output=surface):
        runner = await _start_live_runner(surface)
        try:
            runner._thinking_active = True
            runner._stream_transcript("还在思考")
            runner._stream_active = True
            await runner.drain_output()
            assert runner.input._streaming_style == "class:transcript.thinking"
            assert runner.input._streaming_text == "  还在思考"
            runner._finish_stream()
            await runner.drain_output()
            runner._thinking_active = False
            runner._stream_transcript("正文")
            await runner.drain_output()
            assert runner.input._streaming_style == ""
            assert runner.input._streaming_text == "正文"
        finally:
            runner._finish_stream()
            await runner._stop_output_worker()
            await runner.input.close()


def test_history_stays_plain_text_without_a_terminal():
    import io

    output = io.StringIO()
    transcript = LineTranscript(output)
    transcript.append(None, "❯ 普通", style="user")
    transcript.stream_text("思考内容\n", style="thinking", indent="  ")
    assert output.getvalue() == "❯ 普通\n  思考内容\n"
