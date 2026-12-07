from __future__ import annotations

from pathlib import Path
import asyncio
import io
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from birdcode.commands import CommandRegistry
from birdcode.commands.handlers import register_all_commands
from birdcode.conversation import ConversationManager
from birdcode.line_terminal import LineTerminalRunner, LineTranscript, render_welcome
from birdcode.runtime.events import (
    LoopComplete,
    StreamText,
    ToolResultEvent,
    ToolUseEvent,
)


def test_transcript_is_append_only_and_strips_terminal_control_codes() -> None:
    output = io.StringIO()
    transcript = LineTranscript(output)

    transcript.append("assistant", "hello\x1b[2J\x1b[?1049h\nworld\r")

    assert output.getvalue() == "[assistant] hello\n[assistant] world\n"
    assert "\x1b[?1049h" not in output.getvalue()
    assert "\x1b[?1049l" not in output.getvalue()


def test_transcript_does_not_create_a_fixed_canvas() -> None:
    output = io.StringIO()
    transcript = LineTranscript(output)

    transcript.append("system", "ready")

    rendered = output.getvalue()
    assert rendered == "[system] ready\n"
    assert "\n" * 24 not in rendered


def test_conversation_text_can_be_written_without_log_field_prefix() -> None:
    output = io.StringIO()
    transcript = LineTranscript(output)

    transcript.append(None, "你好！")

    assert output.getvalue() == "你好！\n"
    assert "[user]" not in output.getvalue()
    assert "[assistant]" not in output.getvalue()


def test_streaming_text_is_written_before_the_turn_finishes() -> None:
    output = io.StringIO()
    transcript = LineTranscript(output)

    transcript.stream_text("正在")
    assert output.getvalue() == "正在"
    transcript.stream_text("处理")
    transcript.end_stream()

    assert output.getvalue() == "正在处理\n"


def test_welcome_card_has_compact_project_and_model_lines() -> None:
    rendered = render_welcome(
        str(Path.home() / "projects" / "birdcode-line-terminal-ui"),
        "deepseek-v4-flash",
        "default",
    )

    assert rendered.startswith("╭─ BirdCode")
    assert "│ ~/projects/birdcode-line-terminal-ui" in rendered
    assert "deepseek-v4-flash · Default permissions" in rendered
    assert rendered.endswith("╯")


def test_command_menu_uses_canonical_names_and_descriptions() -> None:
    from birdcode.commands.registry import Command, CommandRegistry, CommandType
    from birdcode.line_terminal import LineTerminalRunner

    async def handler(_ctx):
        return None

    registry = CommandRegistry()
    registry.register_sync(
        Command(
            name="session",
            description="Manage sessions",
            type=CommandType.LOCAL,
            handler=handler,
            aliases=["s"],
        )
    )

    runner = LineTerminalRunner.__new__(LineTerminalRunner)
    runner.command_registry = registry

    assert runner._command_values() == ["/session", "/quit"]
    assert runner._command_descriptions() == {
        "/session": "Manage sessions",
        "/quit": "退出 BirdCode",
    }


class _FakeAgent:
    def __init__(self) -> None:
        self.registry = type("Registry", (), {"get": lambda self, name: None})()
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.permission_mode = type("Mode", (), {"value": "default"})()
        self.permission_checker = None
        self.session_id = ""
        self.file_history = None

    async def run(self, conversation):
        conversation.add_assistant_message("answer")
        yield StreamText("answer")
        yield LoopComplete(total_turns=1)


@pytest.mark.asyncio
async def test_line_runner_processes_notifications_while_waiting_for_input() -> None:
    output = io.StringIO()
    agent = _FakeAgent()
    agent.notification_fn = MagicMock(return_value=["worker finished task-1"])
    runner = LineTerminalRunner(
        agent,
        transcript=LineTranscript(output),
        input_fn=lambda _prompt: None,
    )
    conversation = ConversationManager()

    processed = await runner._process_pending_notifications(conversation)

    assert processed is True
    assert agent.notification_fn.call_count == 1
    assert conversation.history[0].content == (
        "<system-reminder>\nworker finished task-1\n</system-reminder>"
    )
    assert conversation.history[1].content == "answer"
    assert "收到团队或后台任务通知，正在处理。" in output.getvalue()


@pytest.mark.asyncio
async def test_line_runner_does_not_drain_notifications_during_a_turn() -> None:
    agent = _FakeAgent()
    agent.notification_fn = MagicMock(return_value=["worker finished task-1"])
    runner = LineTerminalRunner(
        agent,
        transcript=LineTranscript(io.StringIO()),
        input_fn=lambda _prompt: None,
    )
    runner._turn_active = True

    processed = await runner._process_pending_notifications(ConversationManager())

    assert processed is False
    agent.notification_fn.assert_not_called()


def test_line_runner_dispatches_registered_command_handler() -> None:
    async def run() -> str:
        output = io.StringIO()
        registry = CommandRegistry()
        register_all_commands(registry)
        runner = LineTerminalRunner(
            _FakeAgent(),
            transcript=LineTranscript(output),
            input_fn=lambda _prompt: next(inputs),
            command_registry=registry,
        )
        await runner.run()
        return output.getvalue()

    inputs = iter(["/help", "/exit"])
    rendered = asyncio.run(run())
    assert "可用命令：" in rendered
    assert "/compact" in rendered
    assert "Goodbye" in rendered
    assert "[system] Goodbye" not in rendered


def test_system_messages_and_input_closed_are_unprefixed() -> None:
    output = io.StringIO()
    runner = LineTerminalRunner.__new__(LineTerminalRunner)
    runner.transcript = LineTranscript(output)
    runner._stream_active = False

    runner.add_system_message("ready")

    assert output.getvalue() == "ready\n"


@pytest.mark.asyncio
async def test_line_runner_reports_input_closed_without_system_prefix() -> None:
    output = io.StringIO()
    runner = LineTerminalRunner(
        _FakeAgent(),
        transcript=LineTranscript(output),
        input_fn=lambda _prompt: None,
    )

    await runner.run()

    assert "Input closed; exiting\n" in output.getvalue()
    assert "[system] Input closed" not in output.getvalue()


def test_line_runner_persists_user_and_agent_messages_once() -> None:
    class Session:
        def __init__(self) -> None:
            self.messages = []
            self.meta = type("Meta", (), {"total_tokens": 0})()

        def append(self, message) -> None:
            self.messages.append(message)

        def update_usage(self, *, input_tokens: int, output_tokens: int) -> None:
            self.meta.total_tokens = input_tokens + output_tokens

    async def run() -> Session:
        session = Session()
        runner = LineTerminalRunner(
            _FakeAgent(),
            transcript=LineTranscript(io.StringIO()),
            input_fn=lambda _prompt: next(inputs),
            session=session,
        )
        await runner.run()
        return session

    inputs = iter(["hello", "/exit"])
    session = asyncio.run(run())
    assert [(m.role, m.content) for m in session.messages] == [
        ("user", "hello"),
        ("assistant", "answer"),
    ]


def test_line_runner_ends_stream_before_tool_and_error_records() -> None:
    class Agent(_FakeAgent):
        async def run(self, conversation):
            conversation.add_assistant_message("partial")
            yield StreamText("partial")
            yield ToolUseEvent("Bash", "id", {"command": "true"})
            yield ToolResultEvent("id", "Bash", "done", False, 0.1)
            yield StreamText("tail")
            yield LoopComplete(total_turns=1)

    async def run() -> str:
        output = io.StringIO()
        runner = LineTerminalRunner(
            Agent(),
            transcript=LineTranscript(output),
            input_fn=lambda _prompt: next(inputs),
        )
        await runner.run()
        return output.getvalue()

    inputs = iter(["hello", "/exit"])
    rendered = asyncio.run(run())
    assert "partial\n  ✓ 命令 · true" in rendered
    assert "[tool]" not in rendered


def test_slash_menu_is_pure_state_with_full_candidates_and_eight_row_viewport() -> None:
    from birdcode.line_terminal import _SlashCommandMenu

    values = [f"/command-{index}" for index in range(10)]
    menu = _SlashCommandMenu(values, {value: f"Description {value}" for value in values})

    assert menu.update("/") is True
    assert menu.candidates == values
    assert len(menu.visible_candidates) == 8
    assert menu.selected_index == 0
    assert menu.move(1) is True
    assert menu.selected_index == 1
    for _ in range(8):
        menu.move(1)
    assert menu.selected_index == 9
    assert menu.visible_candidates[-1] == "/command-9"
    assert menu.complete() == "/command-9"


def test_slash_menu_prefix_changes_reset_selection_and_slash_restores_all() -> None:
    from birdcode.line_terminal import _SlashCommandMenu

    values = ["/status", "/session", "/shell"]
    menu = _SlashCommandMenu(values, {value: value[1:] for value in values})

    menu.update("/")
    menu.move(2)
    assert menu.update("/s") is True
    assert menu.candidates == ["/status", "/session", "/shell"]
    assert menu.selected_index == 0
    assert menu.update("/") is True
    assert menu.candidates == values
    assert menu.selected_index == 0


def test_slash_menu_render_has_two_truncated_columns_without_background_or_reverse() -> None:
    from birdcode.line_terminal import _SlashCommandMenu

    menu = _SlashCommandMenu(
        ["/very-long-command", "/other"],
        {"/very-long-command": "A very long description", "/other": "Other"},
    )
    menu.update("/")

    fragments = menu.render(18)
    rendered = "".join(text for _style, text in fragments)
    styles = [style for style, _text in fragments]

    assert "very-long-command" not in rendered
    assert "  " in rendered
    assert any(style == "bold" for style in styles)
    assert any(style == "dim" for style in styles)
    assert all("bg" not in style and "reverse" not in style for style in styles)
    menu.move(1)
    selected_styles = [style for style, _text in menu.render(18)]
    assert "fg:ansicyan bold" in selected_styles


def test_slash_menu_hides_for_non_slash_arguments_and_no_matches() -> None:
    from birdcode.line_terminal import _SlashCommandMenu

    menu = _SlashCommandMenu(["/help"], {"/help": "Show help"})

    assert menu.update("hello") is False
    assert menu.active is False
    assert menu.update("/help now") is False
    assert menu.active is False
    assert menu.update("/unknown") is False
    assert menu.active is False


def test_prompt_application_layout_has_no_stock_completion_menu() -> None:
    from prompt_toolkit.layout.menus import CompletionsMenu, MultiColumnCompletionsMenu
    from birdcode.line_terminal import _create_prompt_application

    app, _buffer, _menu = _create_prompt_application([], {})

    layout_nodes = list(app.layout.walk())
    assert not any(isinstance(node, (CompletionsMenu, MultiColumnCompletionsMenu)) for node in layout_nodes)
    assert app.full_screen is False


def test_prompt_application_erases_only_the_live_surface_when_done() -> None:
    from birdcode.line_terminal import _create_prompt_application

    app, _buffer, _menu = _create_prompt_application([], {})

    assert app.full_screen is False
    assert app.erase_when_done is True


@pytest.mark.asyncio
async def test_prompt_application_shutdown_invokes_renderer_erase(monkeypatch) -> None:
    from prompt_toolkit.application import create_app_session
    from prompt_toolkit.input.defaults import create_pipe_input
    from prompt_toolkit.output import DummyOutput
    from birdcode.line_terminal import _create_prompt_application

    with create_pipe_input() as pipe:
        with create_app_session(input=pipe, output=DummyOutput()):
            app, _buffer, _menu = _create_prompt_application([], {})
            erase_calls = []
            original_erase = app.renderer.erase

            def record_erase(*args, **kwargs):
                erase_calls.append((args, kwargs))
                return original_erase(*args, **kwargs)

            monkeypatch.setattr(app.renderer, "erase", record_erase)
            task = asyncio.create_task(app.run_async())
            await asyncio.sleep(0)
            pipe.send_text("/quit\r")

            assert await asyncio.wait_for(task, timeout=1) == "/quit"
            assert erase_calls == [((), {})]


def test_prompt_application_has_tinted_multiline_composer_and_transparent_menu() -> None:
    from prompt_toolkit.layout import ConditionalContainer, HSplit, VSplit, Window
    from birdcode.line_terminal import _create_prompt_application

    app, _buffer, menu = _create_prompt_application(
        ["/help"], {"/help": "Show help"}, terminal_background=(0, 0, 0)
    )
    root = app.layout.container
    composer, menu_container = root.children

    assert isinstance(composer, HSplit)
    assert callable(composer.height)
    assert composer.height() == 3
    assert len(composer.children) == 3
    top_padding, content_row, bottom_padding = composer.children
    assert isinstance(top_padding, Window)
    assert isinstance(content_row, VSplit)
    assert isinstance(bottom_padding, Window)
    assert top_padding.height == 1
    assert bottom_padding.height == 1
    assert top_padding.style == "class:composer.surface"
    assert bottom_padding.style == "class:composer.surface"
    assert len(content_row.children) == 4
    assert all(isinstance(window, Window) for window in content_row.children)
    assert all("class:composer.surface" in window.style for window in content_row.children)
    assert "class:composer.prompt" in content_row.children[1].style
    assert content_row.children[0].width == 1
    assert content_row.children[3].width == 1

    surface = app.style.get_attrs_for_style_str("class:composer.surface")
    # 12% white over a black terminal; text keeps the terminal's own colour.
    assert f"#{surface.bgcolor.lstrip('#')}" == "#1e1e1e"
    assert not surface.color
    prompt = app.style.get_attrs_for_style_str("class:composer.prompt")
    assert prompt.bold is True

    assert isinstance(menu_container, ConditionalContainer)
    assert getattr(menu_container, "style", None) in (None, "")
    menu_window = menu_container.content
    assert isinstance(menu_window, Window)
    assert menu_window.style in (None, "")
    menu.update("/")
    assert menu_window.height() == 1


def test_prompt_application_buffer_grows_with_logical_lines() -> None:
    from birdcode.line_terminal import _create_prompt_application

    app, buffer, _menu = _create_prompt_application([], {})

    assert buffer.multiline() is True
    assert app.layout.container.children[0].height() == 3
    buffer.insert_text("one\ntwo")
    assert app.layout.container.children[0].height() == 4
    buffer.insert_text("\nthree")
    assert app.layout.container.children[0].height() == 5


@pytest.mark.asyncio
async def test_prompt_application_empty_composer_shows_the_user_facing_placeholder() -> None:
    from prompt_toolkit.application import create_app_session
    from prompt_toolkit.output import DummyOutput
    from birdcode.line_terminal import _create_prompt_application

    with create_app_session(output=DummyOutput()):
        app, buffer, _menu = _create_prompt_application([], {})
        buffer_control = app.layout.container.children[0].children[1].children[2].content

        assert buffer.text == ""
        line = "".join(text for _style, text in buffer_control.create_content(80, 1).get_line(0))
        assert "Ask BirdCode to do anything" in line
        assert app.layout.container.children[0].height() == 3


def test_prompt_application_grows_for_soft_wraps_and_shrinks_after_deletion() -> None:
    from birdcode.line_terminal import composer_display_rows

    assert composer_display_rows("", terminal_width=4) == 1
    assert composer_display_rows("abcdefgh", terminal_width=4) == 2
    assert composer_display_rows("abcdefgh\nsecond", terminal_width=4) == 4
    assert composer_display_rows("", terminal_width=4) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("text", "expected_rows"),
    [("abcd", 1), ("abcde", 2), ("中文", 1), ("e\u0301e\u0301e\u0301", 1), ("abcd\nxy", 2)],
)
async def test_composer_window_renders_real_ascii_cjk_combining_and_hard_wrap_rows(
    text: str, expected_rows: int
) -> None:
    from prompt_toolkit.application import create_app_session
    from prompt_toolkit.data_structures import Size
    from prompt_toolkit.layout.mouse_handlers import MouseHandlers
    from prompt_toolkit.layout.screen import Screen, WritePosition
    from prompt_toolkit.output import DummyOutput
    from birdcode.line_terminal import _create_prompt_application

    class FixedOutput(DummyOutput):
        def get_size(self):
            return Size(rows=8, columns=8)

    with create_app_session(output=FixedOutput()):
        app, buffer, _menu = _create_prompt_application([], {})
        composer = app.layout.container.children[0]
        input_window = composer.children[1].children[2]
        assert input_window.wrap_lines() is True
        buffer.text = text

        screen = Screen()
        input_window.write_to_screen(
            screen,
            MouseHandlers(),
            WritePosition(xpos=0, ypos=0, width=4, height=8),
            "",
            False,
            None,
        )

        rendered_rows = [
            y for y, row in screen.data_buffer.items()
            if any(cell.char.strip() for cell in row.values())
        ]
        assert len(rendered_rows) == expected_rows


def test_terminal_newline_parser_accepts_csi_u_and_modify_other_keys_sequences() -> None:
    from prompt_toolkit.input.ansi_escape_sequences import ANSI_SEQUENCES
    from prompt_toolkit.keys import Keys
    from birdcode.line_terminal import _register_terminal_newline_sequences

    _register_terminal_newline_sequences()

    assert ANSI_SEQUENCES["\x1b[13;2u"] == Keys.ControlJ
    assert ANSI_SEQUENCES["\x1b[27;2;13~"] == Keys.ControlJ


def test_prompt_application_keeps_prompt_only_on_the_first_composer_row() -> None:
    from birdcode.line_terminal import _create_prompt_application

    app, buffer, _menu = _create_prompt_application([], {}, prompt="❯ ")
    prompt_window = app.layout.container.children[0].children[1].children[1]

    buffer.insert_text("first\nsecond")

    assert prompt_window.content.text() == "❯ "


def test_keyboard_enhancement_uses_only_kitty_and_restores_after_error(
    monkeypatch,
) -> None:
    from prompt_toolkit.input.ansi_escape_sequences import ANSI_SEQUENCES
    from prompt_toolkit.keys import Keys
    from birdcode.line_terminal import _keyboard_enhancement, _register_terminal_newline_sequences

    class FakeTTY:
        def __init__(self) -> None:
            self.writes: list[str] = []

        def isatty(self) -> bool:
            return True

        def write(self, value: str) -> None:
            self.writes.append(value)

        def flush(self) -> None:
            pass

    stream = FakeTTY()
    monkeypatch.setenv("WT_SESSION", "test-session")
    with pytest.raises(RuntimeError):
        with _keyboard_enhancement(stream):
            raise RuntimeError("input failed")

    _register_terminal_newline_sequences()
    assert stream.writes == ["\x1b[>5u", "\x1b[<u"]
    assert ANSI_SEQUENCES["\x1b[13;2u"] == Keys.ControlJ


def test_keyboard_enhancement_attempts_kitty_restore_when_enable_flush_fails() -> None:
    from birdcode.line_terminal import _keyboard_enhancement

    class FlushFailsOnceTTY:
        def __init__(self) -> None:
            self.writes: list[str] = []
            self.flush_calls = 0

        def isatty(self) -> bool:
            return True

        def write(self, value: str) -> None:
            self.writes.append(value)

        def flush(self) -> None:
            self.flush_calls += 1
            if self.flush_calls == 1:
                raise OSError("flush failed after write")

    stream = FlushFailsOnceTTY()
    with _keyboard_enhancement(stream):
        pass

    assert stream.writes == ["\x1b[>5u", "\x1b[<u"]


def test_keyboard_enhancement_does_not_write_to_non_tty() -> None:
    from birdcode.line_terminal import _keyboard_enhancement

    class FakePipe:
        def __init__(self) -> None:
            self.writes: list[str] = []

        def isatty(self) -> bool:
            return False

        def write(self, value: str) -> None:
            self.writes.append(value)

        def flush(self) -> None:
            pass

    stream = FakePipe()
    with _keyboard_enhancement(stream):
        pass

    assert stream.writes == []


def test_prompt_application_hides_slash_menu_after_newline() -> None:
    from birdcode.line_terminal import _create_prompt_application

    _app, buffer, menu = _create_prompt_application(["/help"], {"/help": "Help"})

    buffer.insert_text("/")
    assert menu.active is True
    buffer.insert_text("\n")
    assert menu.active is False


def test_prompt_application_merged_styles_are_transparent_and_keep_base_emphasis() -> None:
    from birdcode.line_terminal import _create_prompt_application

    app, _buffer, _menu = _create_prompt_application(["/help"], {"/help": "Show help"})
    name_attrs = app.style.get_attrs_for_style_str("class:slash-command.name")
    description_attrs = app.style.get_attrs_for_style_str("class:slash-command.description")
    selected_name_attrs = app.style.get_attrs_for_style_str("class:slash-command.selected-name")
    selected_description_attrs = app.style.get_attrs_for_style_str("class:slash-command.selected-description")

    assert name_attrs.bold is True and name_attrs.bgcolor == "" and name_attrs.reverse is False
    assert description_attrs.dim is True and description_attrs.bgcolor == "" and description_attrs.reverse is False
    assert selected_name_attrs.bold is True and selected_name_attrs.color == "ansicyan"
    assert selected_description_attrs.dim is True and selected_description_attrs.color == "ansicyan"


def test_prompt_application_uses_conditional_menu_bindings_and_default_bindings() -> None:
    from prompt_toolkit.filters import Condition
    from birdcode.line_terminal import _create_prompt_application

    app, _buffer, _menu = _create_prompt_application([], {})
    bindings = app.key_bindings.bindings

    assert any(binding.keys == ("up",) and isinstance(binding.filter, Condition) for binding in bindings)
    assert any(binding.keys == ("down",) and isinstance(binding.filter, Condition) for binding in bindings)
    assert any(binding.keys in (("tab",), ("c-i",)) and isinstance(binding.filter, Condition) for binding in bindings)
    assert any(binding.keys in (("enter",), ("c-m",)) and isinstance(binding.filter, Condition) for binding in bindings)
    assert any(binding.keys == ("c-j",) for binding in bindings)
    assert len(bindings) > 4


def test_slash_menu_reserves_composer_and_statusline_rows_on_short_terminals() -> None:
    from birdcode.line_terminal import _SlashCommandMenu

    menu = _SlashCommandMenu([f"/command-{i}" for i in range(8)], {})
    menu.update("/")
    rendered = menu.render(40, available_rows=3)

    assert menu.max_visible == 8
    assert sum(fragment == "\n" for _style, fragment in rendered) <= 2


def test_line_entrypoint_is_reachable_and_prompt_toolkit_is_declared() -> None:
    from pathlib import Path
    import birdcode.__main__ as entrypoint

    project_root = Path(__file__).parents[1]
    pyproject = (project_root / "pyproject.toml").read_text(encoding="utf-8")
    assert hasattr(entrypoint, "_run_line_terminal")
    assert "prompt-toolkit" in pyproject


def test_agent_notifications_are_owned_by_the_lead_agent() -> None:
    from birdcode.runtime.assembly import configure_agent_notifications

    completed = SimpleNamespace(id="task-1", status="completed", result="done")
    task_manager = MagicMock()
    task_manager.poll_completed.return_value = [completed]
    team_manager = MagicMock()
    team_manager.drain_lead_mailbox.return_value = ["team update"]
    lead = SimpleNamespace(notification_fn=None)

    configure_agent_notifications(
        lead,
        task_manager,
        team_manager,
        consume_lead_mailbox=True,
    )

    assert lead.notification_fn() == [
        "<task-notification>\n<task_id>task-1</task_id>\n"
        "<status>completed</status>\n<result>done</result>\n"
        "</task-notification>",
        "team update",
    ]
    team_manager.drain_lead_mailbox.assert_called_once_with()


def test_independent_teammate_does_not_consume_lead_mailbox() -> None:
    from birdcode.runtime.assembly import configure_agent_notifications

    task_manager = MagicMock()
    task_manager.poll_completed.return_value = []
    team_manager = MagicMock()
    child = SimpleNamespace(notification_fn=None)

    configure_agent_notifications(
        child,
        task_manager,
        team_manager,
        consume_lead_mailbox=False,
    )

    assert child.notification_fn() == []
    team_manager.drain_lead_mailbox.assert_not_called()


def test_terminal_newline_compatibility_registers_kitty_sequence_without_overwriting_existing_sequence() -> None:
    from prompt_toolkit.input.ansi_escape_sequences import ANSI_SEQUENCES
    from prompt_toolkit.keys import Keys
    from birdcode.line_terminal import _create_prompt_application

    _create_prompt_application([], {})

    assert ANSI_SEQUENCES["\x1b[13;2u"] == Keys.ControlJ
    assert "\x1b[13;6u" not in ANSI_SEQUENCES
    assert ANSI_SEQUENCES["\x1b[27;6;13~"] == Keys.ControlM


def test_buffer_text_changes_drive_slash_menu_and_backspace_restores_root_list() -> None:
    from birdcode.line_terminal import _create_prompt_application

    app, buffer, menu = _create_prompt_application(
        ["/status", "/session"],
        {"/status": "Status", "/session": "Session"},
    )

    buffer.insert_text("/s")
    assert menu.active is True
    assert menu.candidates == ["/status", "/session"]
    buffer.delete_before_cursor(1)
    assert buffer.text == "/"
    assert menu.active is True
    assert menu.candidates == ["/status", "/session"]


@pytest.mark.asyncio
async def test_application_key_flow_backspaces_prefix_moves_and_submits_selected_command() -> None:
    from prompt_toolkit.application import create_app_session
    from prompt_toolkit.input.defaults import create_pipe_input
    from prompt_toolkit.output import DummyOutput
    from birdcode.line_terminal import _create_prompt_application

    with create_pipe_input() as pipe:
        with create_app_session(input=pipe, output=DummyOutput()):
            app, _buffer, _menu = _create_prompt_application(
                ["/status", "/session", "/shell"],
                {"/status": "Status", "/session": "Session", "/shell": "Shell"},
            )
            task = asyncio.create_task(app.run_async())
            await asyncio.sleep(0)
            pipe.send_text("/s")
            pipe.send_bytes(b"\x7f")
            pipe.send_bytes(b"\x1b[B\r")
            result = await asyncio.wait_for(task, timeout=1)

    assert result == "/session"


@pytest.mark.asyncio
async def test_application_key_flow_submits_plain_text_with_default_enter() -> None:
    from prompt_toolkit.application import create_app_session
    from prompt_toolkit.input.defaults import create_pipe_input
    from prompt_toolkit.output import DummyOutput
    from birdcode.line_terminal import _create_prompt_application

    with create_pipe_input() as pipe:
        with create_app_session(input=pipe, output=DummyOutput()):
            app, _buffer, _menu = _create_prompt_application([], {})
            task = asyncio.create_task(app.run_async())
            await asyncio.sleep(0)
            pipe.send_text("hello\r")
            result = await asyncio.wait_for(task, timeout=1)

    assert result == "hello"


@pytest.mark.asyncio
async def test_application_key_flow_ignores_empty_submit_until_text_is_entered() -> None:
    from prompt_toolkit.application import create_app_session
    from prompt_toolkit.input.defaults import create_pipe_input
    from prompt_toolkit.output import DummyOutput
    from birdcode.line_terminal import _create_prompt_application

    with create_pipe_input() as pipe:
        with create_app_session(input=pipe, output=DummyOutput()):
            app, _buffer, _menu = _create_prompt_application([], {})
            task = asyncio.create_task(app.run_async())
            await asyncio.sleep(0)
            pipe.send_text("\r")
            await asyncio.sleep(0.05)
            assert task.done() is False
            pipe.send_text("hello\r")
            result = await asyncio.wait_for(task, timeout=1)

    assert result == "hello"


@pytest.mark.asyncio
async def test_application_key_flow_supports_kitty_shift_enter_without_submitting() -> None:
    from prompt_toolkit.application import create_app_session
    from prompt_toolkit.input.defaults import create_pipe_input
    from prompt_toolkit.output import DummyOutput
    from birdcode.line_terminal import _create_prompt_application

    with create_pipe_input() as pipe:
        with create_app_session(input=pipe, output=DummyOutput()):
            app, _buffer, _menu = _create_prompt_application([], {})
            task = asyncio.create_task(app.run_async())
            await asyncio.sleep(0)
            pipe.send_text("first")
            pipe.send_bytes(b"\x1b[13;2u")
            await asyncio.sleep(0.05)
            assert task.done() is False
            pipe.send_text("second\r")
            result = await asyncio.wait_for(task, timeout=1)

    assert result == "first\nsecond"


@pytest.mark.asyncio
async def test_application_key_flow_accepts_modify_other_keys_shift_enter_parser_sequence() -> None:
    from prompt_toolkit.application import create_app_session
    from prompt_toolkit.input.defaults import create_pipe_input
    from prompt_toolkit.output import DummyOutput
    from birdcode.line_terminal import _create_prompt_application

    with create_pipe_input() as pipe:
        with create_app_session(input=pipe, output=DummyOutput()):
            app, _buffer, _menu = _create_prompt_application([], {})
            task = asyncio.create_task(app.run_async())
            await asyncio.sleep(0)
            pipe.send_text("first")
            pipe.send_bytes(b"\x1b[27;2;13~")
            await asyncio.sleep(0.05)
            assert task.done() is False
            pipe.send_text("second\r")
            result = await asyncio.wait_for(task, timeout=1)

    assert result == "first\nsecond"


@pytest.mark.asyncio
async def test_line_input_keeps_one_application_alive_across_multiple_input_requests() -> None:
    from prompt_toolkit.application import create_app_session
    from prompt_toolkit.input.defaults import create_pipe_input
    from prompt_toolkit.output import DummyOutput
    from birdcode.line_terminal import LineTranscript, _LineInput

    with create_pipe_input() as pipe:
        with create_app_session(input=pipe, output=DummyOutput()):
            line_input = _LineInput(LineTranscript(io.StringIO()))
            first = asyncio.create_task(line_input.read("❯"))
            await asyncio.sleep(0)
            pipe.send_text("hello\r")
            assert await asyncio.wait_for(first, timeout=1) == "hello"
            application_task = line_input._application_task
            assert line_input.application_running

            second = asyncio.create_task(line_input.read("Allow?"))
            await asyncio.sleep(0)
            pipe.send_text("yes\r")
            assert await asyncio.wait_for(second, timeout=1) == "yes"
            assert line_input._application_task is application_task
            await line_input.close()


@pytest.mark.asyncio
async def test_line_input_picker_escape_result_never_becomes_next_composer_input(tmp_path) -> None:
    from prompt_toolkit.application import create_app_session
    from prompt_toolkit.input.defaults import create_pipe_input
    from prompt_toolkit.output import DummyOutput
    from birdcode.line_terminal import LineTranscript, _LineInput
    from birdcode.statusline import StatusLinePicker

    with create_pipe_input() as pipe:
        with create_app_session(input=pipe, output=DummyOutput()):
            line_input = _LineInput(LineTranscript(io.StringIO()))

            command = asyncio.create_task(line_input.read("❯"))
            await asyncio.sleep(0)
            pipe.send_text("/statusline\r")
            assert await asyncio.wait_for(command, timeout=1) == "/statusline"

            picker = StatusLinePicker(tmp_path / "statusline.yaml")
            picker_result = asyncio.create_task(line_input.run_picker(picker))
            await asyncio.sleep(0)
            pipe.send_text("\x1b")
            assert await asyncio.wait_for(picker_result, timeout=1) is False

            next_input = asyncio.create_task(line_input.read("❯"))
            await asyncio.sleep(0.05)
            assert next_input.done() is False
            pipe.send_text("/quit\r")
            assert await asyncio.wait_for(next_input, timeout=1) == "/quit"
            await line_input.close()


@pytest.mark.asyncio
async def test_line_input_picker_enter_result_never_becomes_next_composer_input(tmp_path) -> None:
    from prompt_toolkit.application import create_app_session
    from prompt_toolkit.input.defaults import create_pipe_input
    from prompt_toolkit.output import DummyOutput
    from birdcode.line_terminal import LineTranscript, _LineInput
    from birdcode.statusline import StatusLinePicker

    path = tmp_path / "statusline.yaml"
    with create_pipe_input() as pipe:
        with create_app_session(input=pipe, output=DummyOutput()):
            line_input = _LineInput(LineTranscript(io.StringIO()))

            command = asyncio.create_task(line_input.read("❯"))
            await asyncio.sleep(0)
            pipe.send_text("/statusline\r")
            assert await asyncio.wait_for(command, timeout=1) == "/statusline"

            picker_result = asyncio.create_task(
                line_input.run_picker(StatusLinePicker(path))
            )
            await asyncio.sleep(0)
            pipe.send_text("\r")
            assert await asyncio.wait_for(picker_result, timeout=1) is True
            assert path.exists()

            next_input = asyncio.create_task(line_input.read("❯"))
            await asyncio.sleep(0.05)
            assert next_input.done() is False
            pipe.send_text("/quit\r")
            assert await asyncio.wait_for(next_input, timeout=1) == "/quit"
            await line_input.close()


@pytest.mark.asyncio
async def test_submit_keeps_composer_editable_and_queues_input_until_next_read() -> None:
    from prompt_toolkit.application import create_app_session
    from prompt_toolkit.input.defaults import create_pipe_input
    from prompt_toolkit.output import DummyOutput
    from birdcode.line_terminal import LineTranscript, _LineInput

    with create_pipe_input() as pipe:
        with create_app_session(input=pipe, output=DummyOutput()):
            line_input = _LineInput(LineTranscript(io.StringIO()))
            first = asyncio.create_task(line_input.read("❯"))
            await asyncio.sleep(0)
            pipe.send_text("hello\r")
            assert await asyncio.wait_for(first, timeout=1) == "hello"
            assert line_input._buffer.text == ""
            assert line_input._buffer.read_only() is False

            pipe.send_text("queued while running\r")
            await asyncio.sleep(0.05)

            second = asyncio.create_task(line_input.read("❯"))
            assert await asyncio.wait_for(second, timeout=1) == "queued while running"
            assert line_input._buffer.read_only() is False
            await line_input.close()


@pytest.mark.asyncio
async def test_escape_cancels_active_turn_while_composer_remains_editable() -> None:
    from prompt_toolkit.application import create_app_session
    from prompt_toolkit.input.defaults import create_pipe_input
    from prompt_toolkit.output import DummyOutput
    from birdcode.line_terminal import LineTranscript, _LineInput

    cancelled = asyncio.Event()
    with create_pipe_input() as pipe:
        with create_app_session(input=pipe, output=DummyOutput()):
            line_input = _LineInput(
                LineTranscript(io.StringIO()),
                on_cancel=cancelled.set,
                cancel_enabled=lambda: True,
            )
            pending = asyncio.create_task(line_input.read("❯"))
            await asyncio.sleep(0)
            assert line_input._buffer.read_only() is False

            pipe.send_text("\x1b")
            await asyncio.wait_for(cancelled.wait(), timeout=1)
            assert pending.done() is False

            pipe.send_text("next\r")
            assert await asyncio.wait_for(pending, timeout=1) == "next"
            await line_input.close()


@pytest.mark.asyncio
async def test_live_output_bridge_preserves_delayed_chunks_end_and_tool_record_fifo() -> None:
    from birdcode.line_terminal import LineTerminalRunner, LineTranscript

    class Agent(_FakeAgent):
        async def run(self, conversation):
            yield StreamText("first")
            await asyncio.sleep(0.01)
            yield StreamText(" second")
            yield ToolUseEvent("Bash", "id", {"command": "true"})
            yield ToolResultEvent("id", "Bash", "done", False, 0.1)
            yield LoopComplete(total_turns=1)

    output = io.StringIO()
    runner = LineTerminalRunner(
        Agent(), transcript=LineTranscript(output), input_fn=lambda _prompt: next(inputs)
    )
    inputs = iter(["hello", "/exit"])
    await runner.run()

    rendered = output.getvalue()
    assert rendered.index("first second\n") < rendered.index("✓ 命令 · true")
    assert rendered.count("✓ 命令 · true") == 1
    assert rendered.count("first") == 1
    await runner.drain_output()


@pytest.mark.asyncio
async def test_live_output_queue_worker_serializes_delayed_records_in_application_context(
    monkeypatch,
) -> None:
    import prompt_toolkit.application as application_module

    output = io.StringIO()
    runner = LineTerminalRunner.__new__(LineTerminalRunner)
    runner.transcript = LineTranscript(output)
    runner._output_queue = asyncio.Queue()
    runner._output_worker_task = None
    runner.input = type("LiveInput", (), {
        "application_running": True,
        "set_streaming_text": lambda self, text: None,
    })()

    async def delayed_run_in_terminal(operation):
        await asyncio.sleep(0.01)
        operation()

    monkeypatch.setattr(application_module, "run_in_terminal", delayed_run_in_terminal)
    runner._start_output_worker()
    runner._stream_active = True
    runner._stream_transcript("chunk")
    runner._finish_stream()
    runner._append_transcript("tool", "record")
    await runner.drain_output()
    await runner._stop_output_worker()

    assert output.getvalue() == "chunk\n[tool] record\n"


def test_picker_allows_toggling_model_and_uses_a_low_height_viewport() -> None:
    from prompt_toolkit.application import create_app_session
    from prompt_toolkit.data_structures import Size
    from prompt_toolkit.output import DummyOutput
    from birdcode.line_terminal import _create_prompt_application
    from birdcode.statusline import DEFAULT_STATUS_ITEMS, StatusLinePicker

    class FixedOutput(DummyOutput):
        def get_size(self):
            return Size(rows=6, columns=60)

    picker = StatusLinePicker(items=list(DEFAULT_STATUS_ITEMS))
    with create_app_session(output=FixedOutput()):
        app, _buffer, _menu = _create_prompt_application(
            ["/help"], {"/help": "Help"},
            statusline=lambda: "status",
            picker_getter=lambda: picker,
            output=FixedOutput(),
        )
        assert picker.handle_key("space") is True
        assert picker.snapshot().rows[0].enabled is False
        assert app.layout.container.children[1].content.height() <= 5


def test_plan_mode_toggle_restores_the_actual_previous_permission_mode() -> None:
    from birdcode.line_terminal import LineTerminalRunner

    agent = _FakeAgent()
    agent.permission_mode.value = "acceptEdits"
    agent.set_permission_mode = lambda mode: setattr(agent.permission_mode, "value", mode.value)
    runner = LineTerminalRunner(agent, input_fn=lambda _prompt: None)

    runner.set_plan_mode(True)
    assert agent.permission_mode.value == "plan"
    runner.set_plan_mode(False)
    assert agent.permission_mode.value == "acceptEdits"


@pytest.mark.asyncio
async def test_picker_is_rendered_inside_the_live_application_with_six_rows_and_preview() -> None:
    from prompt_toolkit.application import create_app_session
    from prompt_toolkit.output import DummyOutput
    from birdcode.line_terminal import _create_prompt_application
    from birdcode.statusline import StatusLinePicker

    picker = StatusLinePicker(items=[
        "model", "current-dir", "context-used", "run-state", "permissions", "approval-mode"
    ])
    with create_app_session(output=DummyOutput()):
        app, _buffer, _menu = _create_prompt_application(
            [], {}, picker_getter=lambda: picker,
            picker_preview=lambda _picker: "gpt-test · ~/project · Context 0% used · Ready",
        )
        picker_window = app.layout.container.children[1].content
        rendered = "".join(text for _style, text in picker_window.content.text())

    for item in picker.snapshot().rows:
        assert item.key in rendered
    assert "Preview: gpt-test · ~/project · Context 0% used · Ready" in rendered


@pytest.mark.asyncio
async def test_picker_dispatches_real_pipe_keys_and_escape_does_not_save(tmp_path) -> None:
    from prompt_toolkit.application import create_app_session
    from prompt_toolkit.input.defaults import create_pipe_input
    from prompt_toolkit.output import DummyOutput
    from birdcode.line_terminal import _create_prompt_application
    from birdcode.statusline import StatusLinePicker

    path = tmp_path / "statusline.yaml"
    picker = StatusLinePicker(path)
    results = []
    with create_pipe_input() as pipe:
        with create_app_session(input=pipe, output=DummyOutput()):
            app, buffer, _menu = _create_prompt_application(
                [], {}, picker_getter=lambda: picker,
                on_picker_result=results.append,
            )
            task = asyncio.create_task(app.run_async())
            await asyncio.sleep(0)
            for key in (b"\x1b[B", b" ", b"\x1b[C", b"\x1b[D", b"\x1b[A"):
                pipe.send_bytes(key)
                await asyncio.sleep(0.03)
            pipe.send_text("\x1b")         # Escape
            await asyncio.sleep(0.7)
            assert task.done() is False
            assert results == [False]
            assert not path.exists()
            assert buffer.text == ""
            app.exit()
            await task


@pytest.mark.asyncio
async def test_picker_enter_dispatches_real_pipe_key_and_saves(tmp_path) -> None:
    from prompt_toolkit.application import create_app_session
    from prompt_toolkit.input.defaults import create_pipe_input
    from prompt_toolkit.output import DummyOutput
    from birdcode.line_terminal import _create_prompt_application
    from birdcode.statusline import StatusLinePicker

    path = tmp_path / "statusline.yaml"
    picker = StatusLinePicker(path)
    results = []
    with create_pipe_input() as pipe:
        with create_app_session(input=pipe, output=DummyOutput()):
            app, _buffer, _menu = _create_prompt_application(
                [], {}, picker_getter=lambda: picker,
                on_picker_result=results.append,
            )
            task = asyncio.create_task(app.run_async())
            await asyncio.sleep(0)
            pipe.send_text("\r")
            await asyncio.sleep(0.15)
            assert results == [True]
            assert path.exists()
            app.exit()
            await task


@pytest.mark.asyncio
async def test_runner_drains_output_before_closing_input() -> None:
    from birdcode.line_terminal import LineTerminalRunner

    order = []

    class Input:
        async def start(self):
            pass

        async def read(self, _label):
            return "/quit"

        async def close(self):
            order.append("input.close")

    runner = LineTerminalRunner.__new__(LineTerminalRunner)
    runner.project_path = "/tmp"
    runner.model = "gpt-test"
    runner.permission_mode = "default"
    runner.transcript = type("Transcript", (), {
        "stream": type("Stream", (), {"write": lambda self, _value: None, "flush": lambda self: None})()
    })()
    runner.input = Input()
    runner.add_system_message = lambda _text: None

    async def stop_worker():
        order.append("output.stop")

    runner._stop_output_worker = stop_worker
    await runner.run()
    assert order == ["output.stop", "input.close"]


def test_statusline_empty_items_do_not_reserve_a_layout_row() -> None:
    from prompt_toolkit.layout import HSplit
    from birdcode.line_terminal import _create_prompt_application

    app, _buffer, _menu = _create_prompt_application([], {}, statusline=lambda: "")
    root = app.layout.container
    assert isinstance(root, HSplit)
    status_window = root.children[-1]
    assert status_window.content.height() == 0


def test_padded_composer_leaves_only_available_rows_for_menu_on_short_terminal() -> None:
    from prompt_toolkit.data_structures import Size
    from prompt_toolkit.output import DummyOutput
    from birdcode.line_terminal import _create_prompt_application

    class FixedOutput(DummyOutput):
        def get_size(self):
            return Size(rows=4, columns=60)

    app, buffer, _menu = _create_prompt_application(
        [f"/command-{index}" for index in range(6)],
        {},
        statusline=lambda: "",
        output=FixedOutput(),
    )
    buffer.text = "/"
    menu_window = app.layout.container.children[1].content
    rendered = menu_window.content.text()

    assert menu_window.height() == 1
    assert sum(text == "\n" for _style, text in rendered) == 0


@pytest.mark.asyncio
async def test_four_row_root_layout_renders_three_composer_rows_and_one_slash_row() -> None:
    from prompt_toolkit.application.current import set_app
    from prompt_toolkit.data_structures import Size
    from prompt_toolkit.layout.mouse_handlers import MouseHandlers
    from prompt_toolkit.layout.screen import Screen, WritePosition
    from prompt_toolkit.output import DummyOutput
    from birdcode.line_terminal import _create_prompt_application

    class FixedOutput(DummyOutput):
        def get_size(self):
            return Size(rows=4, columns=60)

    app, buffer, _menu = _create_prompt_application(
        [f"/command-{index}" for index in range(6)],
        {},
        output=FixedOutput(),
        terminal_background=(0, 0, 0),
    )
    buffer.text = "/"
    screen = Screen()
    with set_app(app):
        app.layout.container.write_to_screen(
            screen,
            MouseHandlers(),
            WritePosition(xpos=0, ypos=0, width=60, height=4),
            "",
            False,
            None,
        )

    rendered_rows = [
        "".join(screen.data_buffer[y][x].char for x in range(60)).rstrip()
        for y in range(4)
    ]
    assert "Window too small" not in "\n".join(rendered_rows)
    assert rendered_rows[0] == ""
    assert rendered_rows[1].strip() == "/"
    assert rendered_rows[2] == ""
    assert "/command-0" in rendered_rows[3]
    assert all(
        "class:composer.surface" in screen.data_buffer[y][0].style
        for y in range(3)
    )
    assert "class:composer.surface" not in screen.data_buffer[3][0].style


def test_empty_statusline_does_not_reduce_short_terminal_picker_rows() -> None:
    from prompt_toolkit.data_structures import Size
    from prompt_toolkit.output import DummyOutput
    from birdcode.line_terminal import _create_prompt_application
    from birdcode.statusline import StatusLinePicker

    class FixedOutput(DummyOutput):
        def get_size(self):
            return Size(rows=6, columns=60)

    picker = StatusLinePicker(items=[])
    app, _buffer, _menu = _create_prompt_application(
        [], {},
        statusline=lambda: "",
        picker_getter=lambda: picker,
        output=FixedOutput(),
    )

    picker_window = app.layout.container.children[1].content
    assert picker_window.height() == 6


@pytest.mark.parametrize("background,expected", [
    ((0, 0, 0), (30, 30, 30)),
    ((255, 255, 255), (244, 244, 244)),
    ((40, 44, 52), (65, 69, 76)),
    ((253, 246, 227), (242, 236, 217)),
])
def test_composer_tint_moves_slightly_away_from_the_terminal_background(background, expected) -> None:
    from birdcode.line_terminal import _composer_background

    assert _composer_background(background) == expected


@pytest.mark.parametrize("reply,expected", [
    (b"\x1b]11;rgb:ffff/ffff/ffff\x1b\\\x1b[?62;22c", (255, 255, 255)),
    (b"\x1b]11;rgb:1e1e/1e1e/2e2e\x07\x1b[?1;2c", (30, 30, 46)),
    (b"\x1b]11;rgb:28/2c/34\x1b\\", (40, 44, 52)),
    (b"\x1b]11;rgba:0000/0000/0000/ffff\x1b\\", (0, 0, 0)),
    (b"\x1b[?62;22c", None),
    (b"", None),
    (b"\x1b]11;rgb:zz/00/00\x1b\\", None),
])
def test_terminal_background_reply_parsing(reply, expected) -> None:
    from birdcode.line_terminal import _parse_terminal_background

    assert _parse_terminal_background(reply) == expected


def test_composer_without_known_background_uses_rules_instead_of_a_dark_block() -> None:
    from prompt_toolkit.layout import HSplit, Window
    from birdcode.line_terminal import _create_prompt_application

    app, _buffer, _menu = _create_prompt_application([], {})
    composer = app.layout.container.children[0]
    assert isinstance(composer, HSplit)
    top_rule, _content, bottom_rule = composer.children
    for rule in (top_rule, bottom_rule):
        assert isinstance(rule, Window)
        assert rule.char == "─"
        assert "class:composer.rule" in rule.style
    surface = app.style.get_attrs_for_style_str("class:composer.surface")
    assert not surface.bgcolor and not surface.color


def _probe_in_pty(respond, timeout=0.25):
    """Run the background probe against a fake terminal on a pseudo-terminal."""
    import os
    import pty
    import select
    import termios
    import time

    pid, fd = pty.fork()
    if pid == 0:
        try:
            from birdcode.line_terminal import _query_terminal_background

            started = time.monotonic()
            result = _query_terminal_background(0, 1, timeout)
            elapsed = time.monotonic() - started
            echo = bool(termios.tcgetattr(0)[3] & termios.ECHO)
            os.write(1, f"\n<<RESULT {result!r} {elapsed:.3f} {echo}>>\n".encode())
        finally:
            os._exit(0)
    data = b""
    answered = False
    try:
        while b">>" not in data.split(b"<<RESULT", 1)[-1] or b"<<RESULT" not in data:
            ready, _, _ = select.select([fd], [], [], 3)
            if not ready:
                break
            try:
                chunk = os.read(fd, 4096)
            except OSError:
                break
            if not chunk:
                break
            data += chunk
            if not answered and b"\x1b[c" in data:
                answered = True
                reply = respond()
                if reply:
                    os.write(fd, reply)
    finally:
        os.waitpid(pid, 0)
        os.close(fd)
    marker = data.split(b"<<RESULT ", 1)[1].split(b">>", 1)[0].decode()
    result, elapsed, echo = marker.rsplit(" ", 2)
    return result, float(elapsed), echo == "True", data.split(b"<<RESULT", 1)[0]


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX pseudo-terminal")
def test_background_probe_reads_a_responsive_terminal() -> None:
    result, elapsed, echo, sent = _probe_in_pty(
        lambda: b"\x1b]11;rgb:fdfd/f6f6/e3e3\x1b\\\x1b[?62;22c"
    )
    assert result == "(253, 246, 227)"
    assert elapsed < 0.2
    assert echo is True
    assert sent.count(b"\x1b]11;?") == 1


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX pseudo-terminal")
def test_background_probe_stops_at_device_attributes_without_colour_support() -> None:
    result, elapsed, echo, _sent = _probe_in_pty(lambda: b"\x1b[?1;2c")
    assert result == "None"
    assert elapsed < 0.2
    assert echo is True


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX pseudo-terminal")
def test_background_probe_gives_up_on_a_silent_terminal() -> None:
    result, elapsed, echo, _sent = _probe_in_pty(lambda: b"", timeout=0.25)
    assert result == "None"
    assert 0.2 <= elapsed < 0.5
    assert echo is True


def test_background_probe_is_skipped_without_a_real_terminal() -> None:
    from prompt_toolkit.application import create_app_session
    from prompt_toolkit.input import create_pipe_input
    from prompt_toolkit.output import DummyOutput
    from birdcode.line_terminal import _probe_terminal_background

    with create_pipe_input() as pipe, create_app_session(input=pipe, output=DummyOutput()):
        assert _probe_terminal_background() is None
