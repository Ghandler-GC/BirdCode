"""Append-only terminal frontend for the interactive Agent.

This module deliberately has no Textual dependency.  It is a small transport
layer around ``Agent.run``: events remain the source of truth and all output is
written as complete lines so the terminal's normal scrollback is usable.
"""

from __future__ import annotations

import asyncio
import io
import json
import logging
import os
import re
import sys
import time
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Callable, Iterator, TextIO, cast

from birdcode.commands import CommandContext, CommandRegistry, parse_command
from birdcode.commands.handlers import register_all_commands
from birdcode.conversation import ConversationManager
from birdcode.memory.session_recorder import SessionLogRecorder
from birdcode.memory.session_recorder import session_log_keys as _session_log_keys
from birdcode.permissions import PermissionMode
from birdcode.permissions.modes import permission_mode_label
from birdcode.runtime.agent_protocol import RuntimeAgent
from birdcode.runtime.turn_evidence import turn_evidence_notice
from birdcode.runtime.events import (
    AskUserEvent,
    GoalEvent,
    ThinkingText,
    CompactNotification,
    ErrorEvent,
    HookEvent,
    LoopComplete,
    TurnEvidenceEvent,
    PermissionRequest,
    PermissionResponse,
    LoopGuardWarning,
    PlanApprovalRequest,
    RetryEvent,
    StreamText,
    ToolActivityEvent,
    ToolResultEvent,
    ToolUseEvent,
    loop_guard_notice,
    PermissionAnswer,
)
from birdcode.tools.base import ToolExecutionContext
from birdcode.terminal_approval import FEEDBACK_PROMPT, ApprovalPanel
from birdcode.terminal_permissions import MODE_OPTIONS, PermissionModePicker

# Synchronized output (DEC private mode 2026): the terminal holds the screen
# until the closing sequence, so an erase followed by a redraw is shown as one
# frame. Terminals without support ignore both sequences.
_BEGIN_SYNCHRONIZED_UPDATE = "\x1b[?2026h"
_END_SYNCHRONIZED_UPDATE = "\x1b[?2026l"
# Completed reply lines stay in the live preview at most this long before they
# move into scrollback. Moving them erases and redraws the editor once.
_STREAM_COMMIT_DELAY = 0.25
_ANSI_RE = re.compile(r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07]*(?:\x07|\x1b\\))")
log = logging.getLogger(__name__)


def composer_display_rows(text: str, terminal_width: int) -> int:
    """Return the number of visual composer rows at a fixed terminal width."""
    from prompt_toolkit.utils import get_cwidth

    width = max(1, terminal_width)
    rows = 0
    for logical_line in text.split("\n"):
        display_width = sum(max(0, get_cwidth(char)) for char in logical_line)
        rows += max(1, (display_width + width - 1) // width)
    return max(1, rows)


def _write_terminal_sequence(stream, sequence: str) -> None:
    writer = getattr(stream, "write_raw", None) or stream.write
    try:
        writer(sequence)
    except TypeError:
        writer(sequence.encode())
    stream.flush()


@contextmanager
def _keyboard_enhancement(stream) -> Iterator[None]:
    """Temporarily enable Kitty keyboard reporting on a real terminal."""
    tty_stream = getattr(stream, "stdout", stream)
    isatty = getattr(tty_stream, "isatty", None)
    if not callable(isatty) or not isatty():
        yield
        return

    kitty_enabled = False
    try:
        writer = getattr(stream, "write_raw", None) or stream.write
        try:
            writer("\x1b[>5u")
        except TypeError:
            writer(b"\x1b[>5u")
        kitty_enabled = True
        stream.flush()
    except (AttributeError, OSError, TypeError, ValueError):
        # The parser mappings and Ctrl+J fallback remain available when the
        # terminal rejects Kitty reporting or flushing fails.
        pass
    try:
        yield
    finally:
        if kitty_enabled:
            try:
                _write_terminal_sequence(stream, "\x1b[<u")
            except (AttributeError, OSError, TypeError, ValueError):
                pass


# Ask for the terminal's default background (OSC 11), then for its device
# attributes (DA1). Nearly every terminal answers DA1, and replies arrive in
# order, so the DA1 reply ends the wait without a timeout.
_BACKGROUND_QUERY = b"\x1b]11;?\x1b\\\x1b[c"
_BACKGROUND_REPLY_RE = re.compile(
    rb"\x1b\]11;rgba?:([0-9a-fA-F]{1,4})/([0-9a-fA-F]{1,4})/([0-9a-fA-F]{1,4})"
    rb"(?:/[0-9a-fA-F]{1,4})?(?:\x07|\x1b\\)"
)
_DEVICE_ATTRIBUTES_REPLY_RE = re.compile(rb"\x1b\[\?[0-9;]*c")
_BACKGROUND_PROBE_TIMEOUT = 0.25


def _parse_terminal_background(reply: bytes) -> tuple[int, int, int] | None:
    match = _BACKGROUND_REPLY_RE.search(reply)
    if match is None:
        return None
    channels = []
    for value in match.groups():
        maximum = 16 ** len(value) - 1
        channels.append(round(int(value, 16) * 255 / maximum))
    return channels[0], channels[1], channels[2]


def _query_terminal_background(
    input_fd: int, output_fd: int, timeout: float = _BACKGROUND_PROBE_TIMEOUT
) -> tuple[int, int, int] | None:
    """Ask the terminal for its background colour; None when it does not say.

    Runs before the editor reads input. Bytes read here are not replayed, so
    keys typed during the few milliseconds of the probe are dropped.
    """
    import select
    import termios

    try:
        saved = termios.tcgetattr(input_fd)
    except (termios.error, OSError):
        return None
    reply = b""
    answered = False
    try:
        attributes = termios.tcgetattr(input_fd)
        attributes[3] &= ~(termios.ICANON | termios.ECHO)
        attributes[6][termios.VMIN] = 0
        attributes[6][termios.VTIME] = 0
        termios.tcsetattr(input_fd, termios.TCSANOW, attributes)
        os.write(output_fd, _BACKGROUND_QUERY)
        deadline = time.monotonic() + timeout
        while True:
            answered = _DEVICE_ATTRIBUTES_REPLY_RE.search(reply) is not None
            remaining = deadline - time.monotonic()
            if answered or remaining <= 0:
                break
            ready, _, _ = select.select([input_fd], [], [], remaining)
            if not ready:
                break
            chunk = os.read(input_fd, 1024)
            if not chunk:
                break
            reply += chunk
    except (termios.error, OSError, ValueError):
        return None
    finally:
        try:
            if not answered:
                # Drop a partial reply; one arriving after this point still
                # reaches the editor as typed text.
                termios.tcflush(input_fd, termios.TCIFLUSH)
            termios.tcsetattr(input_fd, termios.TCSANOW, saved)
        except (termios.error, OSError):
            pass
    return _parse_terminal_background(reply)


def _probe_terminal_background() -> tuple[int, int, int] | None:
    """Probe only the real terminal the editor is about to use."""
    if sys.platform == "win32" or os.environ.get("TERM", "dumb") == "dumb":
        return None
    try:
        from prompt_toolkit.application.current import get_app_session
        from prompt_toolkit.output.vt100 import Vt100_Output

        output = get_app_session().output
        if not isinstance(output, Vt100_Output) or output.stdout is not sys.stdout:
            return None
        input_fd = sys.stdin.fileno()
        output_fd = sys.stdout.fileno()
        if not (os.isatty(input_fd) and os.isatty(output_fd)):
            return None
        sys.stdout.flush()
    except (AttributeError, OSError, ValueError, io.UnsupportedOperation):
        return None
    return _query_terminal_background(input_fd, output_fd)


def _composer_background(terminal_background: tuple[int, int, int]) -> tuple[int, int, int]:
    """Shift the terminal background slightly toward contrast, keeping its hue."""
    red, green, blue = terminal_background
    light = 0.299 * red + 0.587 * green + 0.114 * blue > 128
    top, alpha = (0, 0.04) if light else (255, 0.12)
    return cast(
        tuple[int, int, int],
        tuple(int(top * alpha + channel * (1 - alpha)) for channel in terminal_background),
    )


def _truncate_display(text: str, width: int) -> str:
    from prompt_toolkit.utils import get_cwidth

    if width <= 0:
        return ""
    if get_cwidth(text) <= width:
        return text
    if width == 1:
        return "…"
    result = ""
    for character in text:
        candidate = result + character
        if get_cwidth(candidate + "…") > width:
            break
        result = candidate
    return result + "…"



def _choice_answer(answer: str, options: list[str], multiple: bool) -> str:
    """Map "2" or "1, 3" to option text; anything else is the user's own answer."""
    text = answer.strip()
    if not options:
        return text
    parts = [part.strip() for part in text.replace("，", ",").split(",")] if multiple else [text]
    if parts and all(part.isdigit() and 1 <= int(part) <= len(options) for part in parts):
        return ", ".join(options[int(part) - 1] for part in parts)
    return text

class _SlashCommandMenu:
    """Pure state and rendering for the inline slash-command menu."""

    def __init__(
        self,
        values: list[str] | tuple[str, ...],
        descriptions: dict[str, str],
        max_visible: int = 8,
    ) -> None:
        self._all_values = tuple(values)
        self._descriptions = descriptions
        self.max_visible = max_visible
        self.candidates: list[str] = []
        self.selected_index = 0
        self.scroll_offset = 0
        self.active = False
        self._query: str | None = None

    @property
    def visible_candidates(self) -> list[str]:
        return self.candidates[self.scroll_offset : self.scroll_offset + self.max_visible]

    def update(self, text: str) -> bool:
        if not text.startswith("/") or " " in text or "\n" in text:
            self.active = False
            self.candidates = []
            self._query = text
            return False
        if text == self._query:
            return self.active
        candidates = [value for value in self._all_values if value.startswith(text)]
        if not candidates:
            self.active = False
            self.candidates = []
            self._query = text
            return False
        self.candidates = candidates
        self.selected_index = 0
        self.scroll_offset = 0
        self.active = True
        self._query = text
        return True

    def move(self, delta: int) -> bool:
        if not self.active or not self.candidates:
            return False
        self.selected_index = max(0, min(self.selected_index + delta, len(self.candidates) - 1))
        if self.selected_index < self.scroll_offset:
            self.scroll_offset = self.selected_index
        elif self.selected_index >= self.scroll_offset + self.max_visible:
            self.scroll_offset = self.selected_index - self.max_visible + 1
        return True

    def complete(self) -> str | None:
        if not self.active or not self.candidates:
            return None
        return self.candidates[self.selected_index]

    def render(self, width: int, available_rows: int | None = None) -> list[tuple[str, str]]:
        if not self.active:
            return []
        from prompt_toolkit.utils import get_cwidth

        row_limit = (
            self.max_visible
            if available_rows is None
            else min(self.max_visible, max(0, available_rows))
        )
        if row_limit == 0:
            return []
        visible_candidates = self.candidates[
            self.scroll_offset : self.scroll_offset + row_limit
        ]
        names_width = max((get_cwidth(value) for value in visible_candidates), default=1)
        names_width = min(names_width, max(1, width // 2))
        description_width = max(0, width - names_width - 2)
        fragments: list[tuple[str, str]] = []
        for row, value in enumerate(visible_candidates):
            index = self.scroll_offset + row
            selected = index == self.selected_index
            style = "fg:ansicyan bold" if selected else "bold"
            description_style = "fg:ansicyan dim" if selected else "dim"
            name = _truncate_display(value, names_width)
            name += " " * max(0, names_width - get_cwidth(name))
            description = _truncate_display(self._descriptions.get(value, ""), description_width)
            fragments.extend(((style, name), ("", "  "), (description_style, description)))
            if row != len(visible_candidates) - 1:
                fragments.append(("", "\n"))
        return fragments


def _create_prompt_application(
    command_values: list[str] | tuple[str, ...],
    command_descriptions: dict[str, str],
    *,
    history: Any = None,
    prompt: str | Callable[[], str] = "",
    input: Any = None,
    output: Any = None,
    statusline: Callable[[], str] | None = None,
    picker_getter: Callable[[], Any | None] | None = None,
    picker_preview: Callable[[Any], str] | None = None,
    pre_run: Callable[[], None] | None = None,
    input_enabled: Callable[[], bool] | None = None,
    on_submit: Callable[[str], None] | None = None,
    on_picker_result: Callable[[object], None] | None = None,
    on_cancel: Callable[[], None] | None = None,
    cancel_enabled: Callable[[], bool] | None = None,
    streaming_text: Callable[[], str] | None = None,
    streaming_style: Callable[[], str] | None = None,
    working_text: Callable[[], str] | None = None,
    approval_getter: Callable[[], ApprovalPanel | None] | None = None,
    on_approval: Callable[[PermissionResponse], None] | None = None,
    on_internal_error: Callable[[BaseException, str], None] | None = None,
    terminal_background: tuple[int, int, int] | None = None,
) -> tuple[Any, Any, Any]:
    """Construct the line editor with only the custom composer and menu layout.

    Key handlers and render callbacks are guarded: an exception escaping them
    reaches prompt_toolkit, which stops the interface at "Press ENTER to
    continue", and a failing render callback fails again on every redraw.
    """
    _register_terminal_newline_sequences()

    def report(error: BaseException, where: str) -> None:
        if on_internal_error is None:
            log.error("Terminal %s failed", where, exc_info=error)
            return
        try:
            on_internal_error(error, where)
        except Exception:
            log.exception("Reporting a terminal error failed")

    def guarded(function: Any, fallback: Any, where: str) -> Any:
        if not callable(function):
            return function

        def call(*args: Any, **kwargs: Any) -> Any:
            try:
                return function(*args, **kwargs)
            except Exception as error:
                report(error, where)
                return fallback

        return call

    statusline = guarded(statusline, "", "status line")
    working_text = guarded(working_text, "", "working indicator")
    streaming_text = guarded(streaming_text, "", "streaming text")
    streaming_style = guarded(streaming_style or (lambda: ""), "", "streaming style")
    picker_preview = guarded(picker_preview, "", "picker preview")
    prompt = guarded(prompt, "❯ ", "prompt")
    from prompt_toolkit.application import Application, get_app
    from prompt_toolkit.application.current import get_app_session
    from prompt_toolkit.buffer import Buffer
    from prompt_toolkit.cursor_shapes import CursorShape
    from prompt_toolkit.filters import Condition
    from prompt_toolkit.history import InMemoryHistory
    from prompt_toolkit.key_binding import KeyBindings, merge_key_bindings
    from prompt_toolkit.layout import BufferControl, HSplit, Layout, VSplit, Window
    from prompt_toolkit.layout.containers import ConditionalContainer
    from prompt_toolkit.layout.controls import FormattedTextControl
    from prompt_toolkit.layout.processors import Processor, Transformation
    from prompt_toolkit.data_structures import Point
    from prompt_toolkit.styles import Style

    menu = _SlashCommandMenu(command_values, command_descriptions)
    history = history or InMemoryHistory()

    def on_text_changed(buffer) -> None:
        menu.update(buffer.document.text)
        get_app().invalidate()

    on_text_changed = guarded(on_text_changed, None, "slash command menu")

    def accept(buffer: Any) -> bool:
        if buffer.text.strip():
            if on_submit is not None:
                on_submit(buffer.text)
            else:
                get_app().exit(result=buffer.text)
        return False

    buffer = Buffer(
        history=history,
        multiline=True,
        read_only=Condition(lambda: input_enabled is not None and not input_enabled()),
        on_text_changed=on_text_changed,
        accept_handler=accept,
    )

    class PlaceholderProcessor(Processor):
        def apply_transformation(self, transformation_input: Any):
            if transformation_input.document.text:
                return Transformation(transformation_input.fragments)
            label = prompt() if callable(prompt) else prompt
            placeholder = "Ask BirdCode to do anything" if label.strip() in {"", "❯"} else "输入回答…"
            return Transformation([("class:composer.placeholder", placeholder)])

    buffer_control = BufferControl(buffer=buffer, input_processors=[PlaceholderProcessor()])
    prompt_control = FormattedTextControl(
        lambda: prompt() if callable(prompt) else prompt,
        focusable=False,
    )

    def statusline_visible() -> bool:
        return statusline is not None and bool(statusline())

    def available_menu_rows() -> int:
        size = (output or get_app().output).get_size()
        reserved = composer_height() + (1 if statusline_visible() else 0)
        if picker_getter is not None and picker_getter() is not None:
            reserved += 7
        return max(0, size.rows - reserved)

    def render_menu() -> Any:
        size = (output or get_app().output).get_size()
        return menu.render(size.columns, available_rows=available_menu_rows())

    def menu_height() -> int:
        return min(len(menu.visible_candidates), available_menu_rows())

    render_menu = guarded(render_menu, [], "slash command menu")
    menu_control = FormattedTextControl(render_menu, focusable=False)
    menu_window = ConditionalContainer(
        Window(menu_control, height=menu_height, wrap_lines=False),
        Condition(lambda: menu.active),
    )

    def render_picker() -> Any:
        picker = picker_getter() if picker_getter is not None else None
        if picker is None:
            return []
        size = (output or get_app().output).get_size()
        list_limit = max(1, size.rows - 1 - (1 if statusline_visible() else 0))
        if isinstance(picker, PermissionModePicker):
            return picker.render(size.columns, list_limit)
        snapshot = picker.snapshot()
        start = max(0, min(picker.cursor - list_limit // 2, len(snapshot.rows) - list_limit))
        visible_rows = snapshot.rows[start : start + list_limit]
        fragments: list[tuple[str, str]] = []
        for index, row in enumerate(visible_rows):
            marker = "❯ " if row.key == snapshot.selected_key else "  "
            checked = "[x]" if row.enabled else "[ ]"
            fragments.append(
                ("bold" if row.key == snapshot.selected_key else "", f"{marker}{checked} {row.key}")
            )
            fragments.append(("", "\n" if index < len(visible_rows) - 1 else "\n"))
        preview = picker_preview(picker) if picker_preview is not None else snapshot.preview
        fragments.append(("dim", "Preview: " + preview))
        return fragments

    render_picker = guarded(render_picker, [], "picker")

    picker_active = Condition(
        lambda: picker_getter is not None
        and picker_getter() is not None
        and getattr(picker_getter(), "open", False)
    )
    approval_active = Condition(lambda: approval_getter is not None and approval_getter() is not None)

    def approval_details() -> list[str]:
        panel = approval_getter() if approval_getter else None
        return panel.details(get_app().output.get_size().columns) if panel else []

    approval_details = guarded(approval_details, [], "approval panel")

    def approval_height() -> int:
        panel = approval_getter() if approval_getter else None
        reserved = (len(panel.choices) if panel else 0) + 4 + (1 if statusline_visible() else 0)
        return max(1, min(len(approval_details()), get_app().output.get_size().rows - reserved))

    def approval_cursor() -> Point:
        panel = approval_getter() if approval_getter else None
        return Point(x=0, y=panel.scroll if panel else 0)

    def approval_options() -> Any:
        panel = approval_getter() if approval_getter else None
        return panel.options() if panel else []

    approval_options = guarded(approval_options, [], "approval panel")

    def approval_options_height() -> int:
        panel = approval_getter() if approval_getter else None
        return len(panel.choices) + 2 if panel else 0

    approval_control = FormattedTextControl(
        lambda: [("", "\n".join(approval_details()))], focusable=True,
        get_cursor_position=approval_cursor,
    )
    approval_window = ConditionalContainer(HSplit((
        Window(FormattedTextControl("需要批准操作"), height=1, style="class:approval.title"),
        Window(approval_control, height=approval_height, wrap_lines=False),
        Window(FormattedTextControl(approval_options),
               height=approval_options_height,
               wrap_lines=True),
    )), approval_active)

    def picker_height() -> int:
        size = (output or get_app().output).get_size()
        return max(1, size.rows - (1 if statusline_visible() else 0))

    picker_window = ConditionalContainer(
        Window(FormattedTextControl(render_picker), height=picker_height, wrap_lines=False),
        picker_active,
    )
    def composer_content_height() -> int:
        width = get_app().output.get_size().columns
        return composer_display_rows(buffer.text, max(1, width - 4))

    def composer_height() -> int:
        return composer_content_height() + 2

    composer_content = VSplit(
        (
            Window(width=1, style="class:composer.surface"),
            Window(
                prompt_control,
                height=1,
                dont_extend_width=True,
                style="class:composer.surface class:composer.prompt",
            ),
            Window(buffer_control, wrap_lines=True, style="class:composer.surface"),
            Window(width=1, style="class:composer.surface"),
        ),
        height=composer_content_height,
    )
    def composer_edge() -> Any:
        # Without a known background a tint could be a dark block on a light
        # theme, so the composer is outlined with rules instead.
        if terminal_background is None:
            return Window(height=1, char="─", style="class:composer.rule")
        return Window(height=1, style="class:composer.surface")

    composer = HSplit(
        (composer_edge(), composer_content, composer_edge()),
        height=composer_height,
    )
    if picker_getter is not None:
        composer_container = ConditionalContainer(composer, ~picker_active)
        menu_container = ConditionalContainer(menu_window, ~picker_active)
    else:
        composer_container = composer
        menu_container = menu_window
    if approval_getter is not None:
        composer_container = ConditionalContainer(composer_container, ~approval_active)
        menu_container = ConditionalContainer(menu_container, ~approval_active)
    layout_children = [composer_container, menu_container]
    if picker_getter is not None:
        layout_children.insert(1, picker_window)
    if approval_getter is not None:
        layout_children.append(approval_window)
    if working_text is not None:
        layout_children.insert(0, ConditionalContainer(
            Window(FormattedTextControl(working_text), height=1, wrap_lines=False),
            Condition(lambda: bool(working_text()) and not approval_active()),
        ))
    if statusline is not None:
        layout_children.append(
            ConditionalContainer(
                Window(FormattedTextControl(statusline), height=lambda: 1 if statusline_visible() else 0, style="class:statusline"),
                Condition(statusline_visible),
            )
        )
    if streaming_text is not None:
        layout_children.insert(
            0,
            ConditionalContainer(
                Window(
                    FormattedTextControl(lambda: [(streaming_style(), streaming_text())]),
                    wrap_lines=True,
                    dont_extend_height=True,
                ),
                Condition(lambda: bool(streaming_text())),
            ),
        )
    layout = Layout(HSplit(tuple(layout_children)), focused_element=buffer_control)

    menu_active = Condition(lambda: menu.active)
    menu_bindings = KeyBindings()

    def bind(*keys: Any, **kwargs: Any) -> Callable[[Any], Any]:
        def register(handler: Any) -> Any:
            def guarded_handler(event: Any) -> None:
                try:
                    handler(event)
                except Exception as error:
                    report(error, f"key {keys[0]}")

            return menu_bindings.add(*keys, **kwargs)(guarded_handler)

        return register
    if approval_getter is not None:
        for approval_key in ("up", "down", "enter", "escape", "y", "s", "a", "n", "t", "Y", "S", "A", "N", "T", "1", "2", "3", "4", "5", "pageup", "pagedown", "c-c", "c-d"):
            @bind(approval_key, filter=approval_active, eager=True)
            def _approval_key(event, key=approval_key) -> None:
                panel = approval_getter()
                if panel is None:
                    return
                if key in {"pageup", "pagedown"}:
                    delta = approval_height() * (1 if key == "pagedown" else -1)
                    panel.scroll = max(0, min(panel.scroll + delta, len(approval_details()) - 1))
                else:
                    response = panel.answer("escape" if key in {"c-c", "c-d"} else key.lower())
                    if response is not None and on_approval is not None:
                        on_approval(response)
                event.app.invalidate()

    def dispatch_picker_key(key: str, event) -> None:
        picker = picker_getter() if picker_getter is not None else None
        if picker is None:
            return
        result = picker.handle_key(key)
        event.app.invalidate()
        if key == "escape" or (key == "enter" and not getattr(picker, "open", True)):
            if on_picker_result is not None:
                on_picker_result(result)
            else:
                event.app.exit(result=result)

    for key_name, picker_key in (("up", "up"), ("down", "down"), ("left", "left"), ("right", "right"), ("space", "space"), ("escape", "escape"), ("enter", "enter")):
        @bind(key_name, filter=picker_active, eager=True)
        def _picker_binding(event, bound_key=picker_key) -> None:
            dispatch_picker_key(bound_key, event)

    @bind("c-m", filter=picker_active, eager=True)
    def _picker_return(event) -> None:
        dispatch_picker_key("enter", event)

    # Keep c-j/LF as a terminal newline compatibility fallback. Kitty keyboard
    # protocol Shift+Enter is mapped to the same handler when emitted.
    @bind("c-j", filter=~approval_active & ~picker_active, eager=True)
    def _insert_newline(event) -> None:
        event.current_buffer.insert_text("\n")

    @bind(
        "escape",
        filter=Condition(
            lambda: cancel_enabled is not None and cancel_enabled()
        ) & ~approval_active & ~picker_active,
        eager=True,
    )
    def _cancel_active_turn(event) -> None:
        if on_cancel is not None:
            on_cancel()
        event.app.invalidate()

    @bind("enter", filter=~menu_active & ~picker_active & ~approval_active, eager=True)
    def _submit_composer(event) -> None:
        event.current_buffer.validate_and_handle()

    @bind("up", filter=menu_active & ~approval_active & ~picker_active, eager=True)
    def _menu_up(event) -> None:
        menu.move(-1)
        event.app.invalidate()

    @bind("down", filter=menu_active & ~approval_active & ~picker_active, eager=True)
    def _menu_down(event) -> None:
        menu.move(1)
        event.app.invalidate()

    @bind("tab", filter=menu_active & ~approval_active & ~picker_active, eager=True)
    def _menu_complete(event) -> None:
        value = menu.complete()
        if value is not None:
            event.current_buffer.text = value
            event.current_buffer.cursor_position = len(value)

    @bind("enter", filter=menu_active & ~picker_active & ~approval_active, eager=True)
    def _menu_accept(event) -> None:
        value = menu.complete()
        if value is not None:
            event.current_buffer.text = value
        event.current_buffer.validate_and_handle()

    from prompt_toolkit.key_binding.defaults import load_key_bindings

    key_bindings = merge_key_bindings([load_key_bindings(), menu_bindings])
    app_session = get_app_session()
    if terminal_background is None:
        composer_surface = ""
    else:
        composer_surface = "bg:#{:02x}{:02x}{:02x}".format(*_composer_background(terminal_background))
    style = Style.from_dict(
        {
            "composer.surface": composer_surface,
            "composer.prompt": "bold",
            "composer.rule": "fg:ansibrightblack",
            "transcript.thinking": _TRANSCRIPT_STYLE_DEFINITIONS["thinking"],
            "approval.title": "fg:ansiyellow bold",
            "approval.selected": "fg:ansicyan bold",
            "slash-command.name": "bold",
            "slash-command.description": "dim",
            "slash-command.selected-name": "fg:ansicyan bold",
            "slash-command.selected-description": "fg:ansicyan dim",
        }
    )
    application = Application(
        layout=layout,
        style=style,
        key_bindings=key_bindings,
        full_screen=False,
        erase_when_done=True,
        cursor=CursorShape.BEAM,
        input=input or app_session.input,
        output=output or app_session.output,
    )
    setattr(application, "approval_control", approval_control)
    return application, buffer, menu


def _register_terminal_newline_sequences() -> None:
    """Register unclaimed modified-Enter sequences before input parsing starts."""
    from prompt_toolkit.input.ansi_escape_sequences import ANSI_SEQUENCES
    from prompt_toolkit.keys import Keys

    for sequence in ("\x1b[13;2u", "\x1b[27;2;13~", "\x1b[27;6;13~"):
        # Do not replace prompt_toolkit's existing mapping. In terminals that
        # emit no distinct sequence, ordinary Enter cannot be distinguished.
        if sequence == "\x1b[27;2;13~":
            ANSI_SEQUENCES[sequence] = Keys.ControlJ
        else:
            ANSI_SEQUENCES.setdefault(
                sequence, Keys.ControlJ if sequence != "\x1b[27;6;13~" else Keys.ControlM
            )


# History styles. "fill" pads each row to the terminal width so a background
# reads as a block. Preview styles use the same look inside the editor layout.
_TRANSCRIPT_STYLE_DEFINITIONS = {
    "thinking-title": "dim",
    "thinking": "dim italic",
}
_PREVIEW_STYLE_CLASSES = {"thinking": "class:transcript.thinking"}


@dataclass(frozen=True)
class _TranscriptStyle:
    sgr: str
    fill: bool = False


@dataclass
class LineTranscript:
    """Write terminal-safe, append-only records to a stream.

    Text from the model or the user is always stripped of escape sequences.
    With ``styles`` set (only for a real terminal), the transcript wraps rows
    in its own SGR sequences; otherwise style names are ignored.
    """

    stream: TextIO = sys.stdout
    styles: dict[str, _TranscriptStyle] = field(default_factory=dict)
    width: Callable[[], int] | None = None
    _tail: str = field(default="\n\n", repr=False)

    def _write(self, text: str) -> None:
        self.stream.write(text)
        if text:
            self._tail = (self._tail + text)[-2:]

    def _styled_row(self, row: str, style: str | None) -> str:
        definition = self.styles.get(style) if style else None
        if definition is None:
            return row
        if definition.fill and self.width is not None:
            from prompt_toolkit.utils import get_cwidth

            row = f" {row}"
            columns = max(1, self.width())
            used = get_cwidth(row)
            row += " " * (-used % columns if used else columns)
        elif not row:
            return row
        return f"{definition.sgr}{row}\x1b[0m"

    def append(self, kind: str | None, text: str = "", style: str | None = None) -> None:
        clean = _ANSI_RE.sub("", str(text)).replace("\r", "")
        lines = clean.splitlines() or [""]
        for line in lines:
            prefix = f"[{kind}] " if kind else ""
            self._write(f"{self._styled_row(prefix + line, style)}\n")
        self.stream.flush()

    def blank_line(self) -> None:
        """Separate records with one empty row, never two."""
        if self._tail != "\n\n":
            self._write("\n")
            self.stream.flush()

    def mark_blank(self) -> None:
        """Record that text written around the transcript ended in an empty row."""
        self._tail = "\n\n"

    def stream_text(self, text: str, style: str | None = None, indent: str = "") -> None:
        """Write an in-progress model response without adding a log prefix.

        With ``indent`` the text must start at the beginning of a row.
        """
        clean = _ANSI_RE.sub("", str(text)).replace("\r", "")
        if indent or (style and style in self.styles):
            clean = "\n".join(
                self._styled_row(indent + row, style) if row else row
                for row in clean.split("\n")
            )
        self._write(clean)
        self.stream.flush()

    def end_stream(self) -> None:
        self._write("\n")
        self.stream.flush()


def _transcript_styles(
    output: Any, terminal_background: tuple[int, int, int] | None
) -> dict[str, _TranscriptStyle]:
    """SGR sequences for history rows, rendered by prompt_toolkit for this output."""
    from prompt_toolkit.data_structures import Size
    from prompt_toolkit.output.vt100 import Vt100_Output
    from prompt_toolkit.styles import Style

    definitions = dict(_TRANSCRIPT_STYLE_DEFINITIONS)
    if terminal_background is None:
        definitions["user"] = "bold"
    else:
        definitions["user"] = "bold bg:#{:02x}{:02x}{:02x}".format(
            *_composer_background(terminal_background)
        )
    style = Style.from_dict(definitions)
    depth = output.get_default_color_depth()
    styles = {}
    for name in definitions:
        buffer = io.StringIO()
        renderer = Vt100_Output(buffer, lambda: Size(rows=1, columns=1), term=getattr(output, "term", None))
        renderer.set_attributes(style.get_attrs_for_style_str(f"class:{name}"), depth)
        renderer.flush()
        styles[name] = _TranscriptStyle(
            buffer.getvalue(), fill=name == "user" and terminal_background is not None
        )
    return styles


@dataclass(frozen=True)
class _LiveStreamChunk:
    """Streamed reply text; it updates the preview without leaving the editor."""

    text: str
    style: str | None = None


@dataclass
class _ToolDisplayRecord:
    tool_id: str
    tool_name: str
    arguments: dict[str, Any]
    state: str = "运行中"
    output: str = ""
    elapsed: float | None = None


class _LineInput:
    def __init__(
        self,
        transcript: LineTranscript,
        input_fn=input,
        command_values: list[str] | None = None,
        command_descriptions: dict[str, str] | None = None,
        statusline: Callable[[], str] | None = None,
        picker_preview: Callable[[object], str] | None = None,
        pre_run: Callable[[], None] | None = None,
        on_cancel: Callable[[], None] | None = None,
        cancel_enabled: Callable[[], bool] | None = None,
        working_text: Callable[[], str] | None = None,
    ) -> None:
        self.transcript = transcript
        self.input_fn = input_fn
        self.command_values = command_values or []
        self.command_descriptions = command_descriptions or {}
        self.statusline = statusline
        self.picker_preview = picker_preview
        self.pre_run = pre_run
        self.on_cancel = on_cancel
        self.cancel_enabled = cancel_enabled
        self.working_text = working_text
        self._readline_configured = False
        self._application: Any = None
        self._application_task: Any = None
        self._buffer: Any = None
        self._picker: Any = None
        self._input_future: Any = None
        self._picker_future: Any = None
        self._approval: ApprovalPanel | None = None
        self._approval_future: Any = None
        self._input_enabled = True
        self._streaming_text = ""
        self._streaming_style = ""
        self._terminal_background: tuple[int, int, int] | None = None
        self._pending_submissions: deque[str] = deque()
        self.on_background_submit: Callable[[str], bool] | None = None
        # Shows a one-line notice for an internal error; the details go to the log.
        self.on_internal_error: Callable[[str], None] | None = None
        self._reported_errors: set[tuple[str, str]] = set()
        from prompt_toolkit.history import InMemoryHistory

        self._history = InMemoryHistory()

    def _configure_completion(self) -> None:
        if self._readline_configured or self.input_fn is not input:
            return
        try:
            import readline
        except ImportError:
            return

        values = tuple(self.command_values)

        def completer(text: str, state: int) -> str | None:
            buffer = readline.get_line_buffer()
            if not buffer.startswith("/") or " " in buffer:
                return None
            matches = [value for value in values if value.startswith(text)]
            return matches[state] if state < len(matches) else None

        readline.set_completer(completer)
        readline.parse_and_bind("tab: complete")
        self._readline_configured = True

    async def read(self, label: str) -> str | None:
        prompt = f"{label} "
        saved_document = None
        try:
            if self.input_fn is input:
                application, buffer = self._get_application(prompt)
                self._input_enabled = True
                self._current_label = label
                if label == "❯" and self._pending_submissions:
                    application.invalidate()
                    return self._pending_submissions.popleft()
                if label != "❯":
                    saved_document = buffer.document
                    buffer.text = ""
                loop = asyncio.get_running_loop()
                future = loop.create_future()
                self._input_future = future
                application.invalidate()
                try:
                    return await future
                finally:
                    if self._input_future is future:
                        self._input_future = None
                    if saved_document is not None:
                        buffer.document = saved_document
                        self._current_label = "❯"
                        application.invalidate()
            self._configure_completion()
            return await asyncio.to_thread(self.input_fn, prompt)
        except (EOFError, KeyboardInterrupt):
            return None

    def _get_application(self, prompt: str):
        if self._application is None:
            self._application, self._buffer, _menu = _create_prompt_application(
                self.command_values,
                self.command_descriptions,
                history=self._history,
                prompt=lambda: f"{self._current_label} ",
                statusline=self.statusline,
                picker_getter=lambda: self._picker,
                picker_preview=self.picker_preview,
                on_submit=self._resolve_input,
                on_picker_result=self._resolve_picker,
                input_enabled=lambda: self._input_enabled,
                on_cancel=self.on_cancel,
                cancel_enabled=self.cancel_enabled,
                streaming_text=lambda: self._streaming_text,
                streaming_style=lambda: self._streaming_style,
                working_text=self.working_text,
                approval_getter=lambda: self._approval,
                on_approval=self._resolve_approval,
                on_internal_error=self._report_internal_error,
                terminal_background=self._terminal_background,
            )
        self._current_label = prompt.rstrip()
        if self._application_task is None:
            self._application_task = asyncio.create_task(self._run_application())
        return self._application, self._buffer

    async def _run_application(self) -> None:
        # prompt_toolkit's handler would catch every unhandled exception of the
        # shared event loop (background tasks, callbacks) and stop the
        # interface at "Press ENTER to continue"; report them instead.
        loop = asyncio.get_running_loop()
        previous = loop.get_exception_handler()
        loop.set_exception_handler(self._handle_loop_exception)
        try:
            with _keyboard_enhancement(self._application.output):
                await self._application.run_async(
                    pre_run=self.pre_run, set_exception_handler=False
                )
        finally:
            if loop.get_exception_handler() == self._handle_loop_exception:
                loop.set_exception_handler(previous)

    def _handle_loop_exception(
        self, loop: asyncio.AbstractEventLoop, context: dict[str, Any]
    ) -> None:
        del loop
        error = context.get("exception")
        if isinstance(error, BaseException):
            self._report_internal_error(error, str(context.get("message") or "event loop"))
        else:
            log.error("Terminal event loop error: %s", context.get("message"))

    def _report_internal_error(self, error: BaseException, where: str) -> None:
        """Log ``error`` with its traceback; show the same error only once."""
        log.error("Terminal %s failed", where, exc_info=error)
        key = (type(error).__name__, str(error))
        if key in self._reported_errors:
            return
        self._reported_errors.add(key)
        if self.on_internal_error is None:
            return
        try:
            self.on_internal_error(
                f"内部错误（{where}）：{type(error).__name__}: {error}。界面可以继续使用，详情已写入日志。"
            )
        except Exception:
            log.exception("Showing a terminal error failed")

    def _resolve_input(self, value: str) -> None:
        self._buffer.text = ""
        if self._application is not None:
            self._application.invalidate()
        if self.on_background_submit is not None and self.on_background_submit(value):
            return
        if self._input_future is not None and not self._input_future.done():
            self._input_future.set_result(value)
        else:
            self._pending_submissions.append(value)

    def restore_draft(self, text: str) -> None:
        """Put ``text`` back into the editor, e.g. after it could not be sent."""
        self._buffer.text = text
        if hasattr(self._buffer, "cursor_position"):
            self._buffer.cursor_position = len(text)
        if self._application is not None:
            self._application.invalidate()

    def _resolve_picker(self, value: object) -> None:
        if self._picker_future is not None and not self._picker_future.done():
            self._picker_future.set_result(value)

    def _resolve_approval(self, response: PermissionResponse) -> None:
        if self._approval_future is not None and not self._approval_future.done():
            self._approval_future.set_result(response)

    async def approve(
        self, request: PermissionRequest, directory: str
    ) -> PermissionResponse | PermissionAnswer:
        panel = ApprovalPanel(request, directory)
        if self.input_fn is not input:
            self.transcript.append(None, "需要批准操作\n" + "\n".join(panel.details(80)))
            shortcuts = "/".join(shortcut for _, shortcut, _ in panel.choices)
            answer = await self.read(f"允许？[{shortcuts}]")
            normalized = answer.strip().lower() if answer is not None else "n"
            normalized = {"yes": "y", "session": "s", "always": "a", "no": "n"}.get(normalized, normalized)
            response = panel.answer(normalized) or PermissionResponse.DENY
            return await self._with_feedback(panel, response)
        application, _buffer = self._get_application("❯")
        self._approval = panel
        future = asyncio.get_running_loop().create_future()
        self._approval_future = future
        application.layout.focus(getattr(application, "approval_control"))
        application.invalidate()
        try:
            response = await future
        finally:
            self._approval_future = None
            self._approval = None
            application.layout.focus(self._buffer)
            application.invalidate()
        return await self._with_feedback(panel, response)

    async def _with_feedback(
        self, panel: ApprovalPanel, response: PermissionResponse
    ) -> PermissionResponse | PermissionAnswer:
        if not panel.wants_feedback:
            return response
        text = await self.read(FEEDBACK_PROMPT)
        feedback = (text or "").strip()
        return PermissionAnswer(response, feedback) if feedback else response

    async def start(self) -> None:
        if self.input_fn is input:
            if self._application is None and self._terminal_background is None:
                self._terminal_background = _probe_terminal_background()
            self._get_application("❯")

    @property
    def application_running(self) -> bool:
        return self._application_task is not None and not self._application_task.done()

    def set_streaming_text(self, text: str, style: str = "") -> None:
        self._streaming_text = text
        self._streaming_style = style
        if self._application is not None:
            self._application.invalidate()

    async def run_picker(self, picker: Any) -> object:
        if self.input_fn is not input:
            if isinstance(picker, PermissionModePicker):
                self.transcript.append(None, "选择权限模式\n" + "\n".join(
                    f"{index}. {label}：{description}" for index, (_, label, description) in enumerate(MODE_OPTIONS, 1)
                ))
                answer = await self.read("请选择 [1-6，留空取消]")
                if answer is not None and answer.strip() in {str(i) for i in range(1, 7)}:
                    picker.cursor = int(answer.strip()) - 1
                    return picker.handle_key("enter")
                return None
            return picker.handle_key("enter")
        application, buffer = self._get_application("statusline")
        self._picker = picker
        saved_document = buffer.document
        self._input_enabled = False
        loop = asyncio.get_running_loop()
        future = loop.create_future()
        self._picker_future = future
        application.invalidate()
        try:
            return await future
        finally:
            if self._picker_future is future:
                self._picker_future = None
            self._picker = None
            self._input_enabled = True
            buffer.document = saved_document
            self._current_label = "❯"
            application.invalidate()

    async def close(self) -> None:
        if self._application is not None and self._application_task is not None:
            self._application.exit()
            await self._application_task
            self._application_task = None


def _compact_path(path: str) -> str:
    home = str(Path.home())
    if path == home:
        return "~"
    if path.startswith(home + "/"):
        return "~" + path[len(home):]
    return path


def render_welcome(project_path: str, model: str, permission_mode: str) -> str:
    """Render the compact, stable welcome card shown once at startup."""
    width = 58
    inner = width - 3
    title = "╭─ BirdCode " + "─" * (width - len("╭─ BirdCode ") - 1) + "╮"
    path_line = f"│ {_compact_path(project_path):<{inner}}│"
    mode_line = f"│ {model} · {permission_mode_label(permission_mode)} permissions"[: width - 1]
    mode_line = mode_line + " " * (width - 1 - len(mode_line)) + "│"
    bottom = "╰" + "─" * (width - 2) + "╯"
    return "\n".join((title, path_line, mode_line, bottom))


class LineTerminalRunner:
    """Run an already-configured Agent without taking over the terminal."""

    def __init__(
        self,
        agent: RuntimeAgent,
        *,
        transcript: LineTranscript | None = None,
        input_fn=input,
        session=None,
        project_path: str = "",
        model: str = "",
        permission_mode: str = "default",
        command_values: list[str] | None = None,
        command_registry: CommandRegistry | None = None,
        session_manager=None,
        memory_manager=None,
        config=None,
        mcp_manager=None,
        file_worker=None,
        hook_engine=None,
    ) -> None:
        self.agent = agent
        self.transcript = transcript or LineTranscript()
        self.command_registry = command_registry or CommandRegistry()
        if command_registry is None:
            register_all_commands(self.command_registry)
        if self.command_registry.find("statusline") is None:
            from birdcode.commands.handlers.statusline import STATUSLINE_COMMAND
            self.command_registry.register_sync(STATUSLINE_COMMAND)
        values = command_values or self._command_values()
        self.input = _LineInput(
            self.transcript,
            input_fn,
            command_values=values,
            command_descriptions=self._command_descriptions(),
            statusline=self._render_statusline,
            picker_preview=self._render_picker_preview,
            pre_run=self._start_output_worker,
            working_text=self._render_working,
            on_cancel=self._cancel_active_turn,
            cancel_enabled=lambda: (
                self._turn_task is not None and not self._turn_task.done()
            ),
        )
        self.session = session
        self._session_log = SessionLogRecorder(
            lambda: self.session, notify=lambda text: self.add_system_message(text)
        )
        self.session_manager = session_manager
        self.memory_manager = memory_manager
        self.mcp_manager = mcp_manager
        self.file_worker = file_worker
        self.hook_engine = hook_engine
        self.config = config or {}
        self.process_task_manager = self.config.get("process_task_manager")
        from birdcode.statusline import load_statusline_config
        self._statusline_config = load_statusline_config(self.config.get("statusline_path"))
        self.project_path = project_path
        self.model = model
        self.permission_mode = permission_mode
        self._pending_user_message: str | None = None
        self._turn_active = False
        self._stream_active = False
        self._thinking_active = False
        self._live_stream_text = ""
        self._live_stream_committed = ""
        self._live_stream_committed_since: float | None = None
        self._cancel_turn_requested = False
        self._run_state = "Ready"
        self._output_queue: asyncio.Queue[
            Callable[[], object] | _LiveStreamChunk | None
        ] = asyncio.Queue()
        self._output_worker_task: asyncio.Task | None = None
        self._notification_task: asyncio.Task[None] | None = None
        self._turn_task: asyncio.Task[None] | None = None
        self._running_command: str | None = None
        self.input.on_background_submit = self._accept_running_input_safely
        self.input.on_internal_error = self.add_system_message
        self._tool_status_task: asyncio.Task[None] | None = None
        self._active_tool_name = ""
        self._active_tool_started = 0.0
        self._active_tool_activity = 0.0
        self._working_tick = 0
        self._turn_started = 0.0
        self._working_paused_at: float | None = None
        self._tool_records: list[_ToolDisplayRecord] = []
        self._pending_tools: dict[str, _ToolDisplayRecord] = {}
        self._turn_lock = asyncio.Lock()
        self._permission_mode_before_plan: str | None = None
        self._statusline_warning_shown = bool(self._statusline_config.warnings)
        if self._statusline_config.warnings:
            self.transcript.append(None, "状态栏配置提示: " + "; ".join(self._statusline_config.warnings))

    @property
    def _live_surface_active(self) -> bool:
        return getattr(self, "input", None) is not None and self.input.application_running

    def _append_transcript(self, kind: str | None, text: str = "", style: str | None = None) -> None:
        if not self._live_surface_active:
            self.transcript.append(kind, text, style=style)
            return
        self._enqueue_output(lambda: self.transcript.append(kind, text, style=style))

    def _stream_transcript(self, text: str) -> None:
        if not self._live_surface_active:
            self.transcript.stream_text(text)
            return
        style = "thinking" if getattr(self, "_thinking_active", False) else None
        self._output_queue.put_nowait(_LiveStreamChunk(text, style))

    def _blank_transcript_line(self) -> None:
        if not self._live_surface_active:
            self.transcript.blank_line()
            return
        self._enqueue_output(self.transcript.blank_line)

    def _append_user_message(self, text: str) -> None:
        self._blank_transcript_line()
        if not self._live_surface_active:
            self.transcript.append(None, f"❯ {text}", style="user")
        else:
            self._enqueue_output(lambda: self.transcript.append(None, f"❯ {text}", style="user"))
        self._blank_transcript_line()

    @property
    def _live_stream_indent(self) -> str:
        return "  " if getattr(self, "_live_stream_style", None) == "thinking" else ""

    def _configure_transcript_styles(self) -> None:
        """Style history only when it goes to the terminal the editor draws on."""
        application = getattr(self.input, "_application", None)
        output = getattr(application, "output", None)
        try:
            from prompt_toolkit.output.vt100 import Vt100_Output

            if not isinstance(output, Vt100_Output) or self.transcript.stream is not output.stdout:
                return
            self.transcript.styles = _transcript_styles(
                output, getattr(self.input, "_terminal_background", None)
            )
            self.transcript.width = lambda: output.get_size().columns
        except Exception:
            log.exception("Could not prepare history styles; history stays plain")
            self.transcript.styles = {}

    def _apply_live_stream_chunk(self, text: str, style: str | None = None) -> bool:
        """Show a streamed chunk in the preview; True when the preview must be committed.

        Completed lines wait in the preview and reach scrollback in batches.
        Writing to scrollback erases and redraws the whole editor, so doing it
        per chunk makes the editor flicker while the model streams.
        """
        clean = _ANSI_RE.sub("", str(text)).replace("\r", "")
        if style != getattr(self, "_live_stream_style", None):
            # A new stream starts after _end_live_stream emptied the preview.
            self._live_stream_style = style
        content = getattr(self, "_live_stream_text", "") + clean
        completed, separator, tail = content.rpartition("\n")
        if separator:
            if not getattr(self, "_live_stream_committed", ""):
                self._live_stream_committed_since = time.monotonic()
            self._live_stream_committed = getattr(self, "_live_stream_committed", "") + completed + "\n"
        self._live_stream_text = tail
        self._show_live_stream_preview()
        return bool(separator) and self._live_stream_preview_too_tall()

    def _show_live_stream_preview(self) -> None:
        committed = getattr(self, "_live_stream_committed", "")
        tail = getattr(self, "_live_stream_text", "")
        if committed and not tail:
            committed = committed[:-1]
        text = committed + tail
        indent = self._live_stream_indent
        if indent:
            text = "\n".join(indent + row if row else row for row in text.split("\n"))
        style = getattr(self, "_live_stream_style", None)
        self.input.set_streaming_text(text, _PREVIEW_STYLE_CLASSES.get(style or "", ""))

    def _live_stream_preview_too_tall(self) -> bool:
        application = getattr(self.input, "_application", None)
        try:
            size = application.output.get_size()
        except Exception:
            return False
        committed = getattr(self, "_live_stream_committed", "")
        rows = composer_display_rows(committed[:-1], size.columns) if committed else 0
        # Keep the composer and status rows on screen; the preview cannot
        # scroll inside the non-fullscreen layout.
        return rows >= max(3, size.rows // 3)

    def _commit_live_stream(self) -> None:
        """Move completed preview lines into scrollback; runs inside run_in_terminal."""
        committed = getattr(self, "_live_stream_committed", "")
        self._live_stream_committed = ""
        self._live_stream_committed_since = None
        if not committed:
            return
        self.transcript.stream_text(
            committed, style=getattr(self, "_live_stream_style", None), indent=self._live_stream_indent
        )
        self._show_live_stream_preview()

    def _live_stream_commit_timeout(self) -> float | None:
        since = getattr(self, "_live_stream_committed_since", None)
        if since is None or not getattr(self, "_live_stream_committed", ""):
            return None
        return max(0.0, since + _STREAM_COMMIT_DELAY - time.monotonic())

    def _end_live_stream(self) -> None:
        self._commit_live_stream()
        tail = getattr(self, "_live_stream_text", "")
        style = getattr(self, "_live_stream_style", None)
        indent = self._live_stream_indent
        self._live_stream_text = ""
        self._live_stream_style = None
        self.input.set_streaming_text("")
        self.transcript.stream_text(tail, style=style, indent=indent)
        self.transcript.end_stream()

    def _enqueue_output(self, operation: Callable[[], object]) -> None:
        self._output_queue.put_nowait(operation)

    def _start_output_worker(self) -> None:
        if self._output_worker_task is None:
            self._configure_transcript_styles()
            self._output_worker_task = asyncio.create_task(self._output_worker())

    def _synchronized_output(self) -> Any:
        application = getattr(self.input, "_application", None)
        output = getattr(application, "output", None)
        from prompt_toolkit.output.vt100 import Vt100_Output

        # Only VT100 outputs understand the sequence; the legacy Windows
        # console would print it as text.
        return output if isinstance(output, Vt100_Output) else None

    async def _run_terminal_operation(self, operation: Callable[[], object]) -> None:
        if await self._insert_above_editor(operation):
            return
        from prompt_toolkit.application import run_in_terminal

        output = self._synchronized_output()
        if output is not None:
            # Buffered: it reaches the terminal together with the erase.
            output.write_raw(_BEGIN_SYNCHRONIZED_UPDATE)
        try:
            await asyncio.wait_for(run_in_terminal(operation), timeout=5.0)
        except Exception:
            log.exception("Terminal output operation failed")
        finally:
            if output is not None:
                try:
                    output.write_raw(_END_SYNCHRONIZED_UPDATE)
                    output.flush()
                except Exception:
                    log.exception("Could not end the synchronized terminal update")

    def _editor_insert_target(self) -> Any:
        """The running editor when history can be written above it in place."""
        if sys.platform == "win32":
            # Console cursor movement is not verified on native Windows.
            return None
        application = getattr(self.input, "_application", None)
        renderer = getattr(application, "renderer", None)
        output = getattr(application, "output", None)
        if renderer is None or output is None:
            return None
        if not all(hasattr(renderer, name) for name in ("_cursor_pos", "_min_available_height", "reset")):
            return None
        if not hasattr(application, "_redraw") or getattr(renderer, "_in_alternate_screen", False):
            return None
        stream = getattr(self.transcript, "stream", None)
        if stream is not output and stream is not getattr(output, "stdout", None):
            # History goes somewhere other than this terminal.
            return None
        if not getattr(application, "_is_running", False) or application.is_done:
            return None
        pending = getattr(application, "_running_in_terminal_f", None)
        if getattr(application, "_running_in_terminal", False) or (
            pending is not None and not pending.done()
        ):
            return None
        return application

    async def _insert_above_editor(self, operation: Callable[[], object]) -> bool:
        """Write history above the editor and repaint it in one terminal write.

        run_in_terminal erases the editor, writes and redraws in separate
        writes, so the terminal can show the editor missing. Here the erase,
        the history text and the repaint are flushed together. False means the
        caller must fall back to run_in_terminal.
        """
        application = self._editor_insert_target()
        if application is None:
            return False
        renderer = application.renderer
        output = application.output
        if output.responds_to_cpr:
            # A cursor report that arrives after the move would describe the
            # old layout position.
            await renderer.wait_for_cpr_responses()
            application = self._editor_insert_target()
            if application is None:
                return False
        captured = io.StringIO()
        stream = self.transcript.stream
        self.transcript.stream = captured
        try:
            operation()
        except Exception:
            log.exception("Terminal output operation failed")
        finally:
            self.transcript.stream = stream
        text = captured.getvalue()
        synchronized = self._synchronized_output() is not None
        try:
            cursor = renderer._cursor_pos
            available = renderer._min_available_height
            # reset() flushes by itself (bracketed paste, cursor shape), so it
            # runs before anything visible is buffered.
            renderer.reset(leave_alternate_screen=False)
            if synchronized:
                output.write_raw(_BEGIN_SYNCHRONIZED_UPDATE)
            output.cursor_backward(cursor.x)
            output.cursor_up(cursor.y)
            output.erase_down()
            output.reset_attributes()
            output.enable_autowrap()
            if text:
                text = text.replace("\r\n", "\n").replace("\n", "\r\n")
                if self.transcript.styles:
                    # Content was stripped of escapes by the transcript; the
                    # only sequences left are its own styles.
                    output.write_raw(text)
                else:
                    output.write(text)
            if available > 0:
                # The layout now starts below the inserted rows. Asking the
                # terminal again would need a separate flush before repainting.
                lines = _ANSI_RE.sub("", text).replace("\r", "").split("\n")
                if lines and lines[-1] == "":
                    lines.pop()
                inserted = (
                    composer_display_rows("\n".join(lines), output.get_size().columns)
                    if lines
                    else 0
                )
                renderer._min_available_height = max(0, available - inserted)
            application._redraw()
        except Exception:
            log.exception("Could not write history above the editor")
        finally:
            try:
                if synchronized:
                    output.write_raw(_END_SYNCHRONIZED_UPDATE)
                output.flush()
            except Exception:
                log.exception("Could not end the synchronized terminal update")
        return True

    async def _output_worker(self) -> None:
        while True:
            timeout = self._live_stream_commit_timeout()
            try:
                if timeout is None:
                    operation = await self._output_queue.get()
                else:
                    operation = await asyncio.wait_for(self._output_queue.get(), timeout)
            except TimeoutError:
                await self._run_terminal_operation(self._commit_live_stream)
                continue
            try:
                if operation is None:
                    if getattr(self, "_live_stream_committed", ""):
                        await self._run_terminal_operation(self._commit_live_stream)
                    return
                if isinstance(operation, _LiveStreamChunk):
                    try:
                        too_tall = self._apply_live_stream_chunk(operation.text, operation.style)
                    except Exception:
                        log.exception("Streamed text could not be shown")
                        continue
                    if too_tall:
                        await self._run_terminal_operation(self._commit_live_stream)
                    continue

                def commit_then_run(operation=operation) -> None:
                    # Earlier reply lines must reach scrollback before this record.
                    self._commit_live_stream()
                    operation()

                await self._run_terminal_operation(commit_then_run)
            finally:
                self._output_queue.task_done()

    async def drain_output(self) -> None:
        await asyncio.wait_for(self._output_queue.join(), timeout=10.0)

    async def _stop_output_worker(self) -> None:
        if self._output_worker_task is None:
            return
        await self.drain_output()
        self._output_queue.put_nowait(None)
        await asyncio.wait_for(self._output_worker_task, timeout=5.0)
        self._output_worker_task = None

    def _set_run_state(self, state: str) -> None:
        if self._turn_active:
            if self._run_state == "Working" and state in {"Approval required", "Input required"}:
                self._working_paused_at = time.monotonic()
            elif state == "Working" and self._working_paused_at is not None:
                self._turn_started += time.monotonic() - self._working_paused_at
                self._working_paused_at = None
        self._run_state = state
        if self.input._application is not None:
            self.input._application.invalidate()

    def _cancel_active_turn(self) -> None:
        # Cancel first: pausing the goal writes a file and may fail, and Esc
        # must stop the turn regardless. Nothing runs between the two steps.
        task = self._turn_task
        if task is not None and not task.done():
            self._cancel_turn_requested = True
            task.cancel()
            self._stop_tool_status()
            self._set_run_state("Ready")
        goal = getattr(self.agent, "goal_store", None)
        if goal is not None:
            try:
                goal.pause("用户取消当前一轮")
            except Exception as error:
                log.exception("Could not pause the goal after cancelling the turn")
                self.add_system_message(
                    f"当前一轮已取消，但目标没能暂停：{error}。可以用 /goal pause 再试。"
                )

    def _accept_running_input_safely(self, text: str) -> bool:
        """Route input typed during a turn without letting a failure escape.

        This runs inside a key binding; an exception there stops the whole
        interface at prompt_toolkit's "Press ENTER to continue".
        """
        try:
            return self._accept_running_input(text)
        except Exception as error:
            log.exception("Input typed during a turn could not be handled")
            self.input.restore_draft(text)
            self.add_system_message(f"这条输入没有送达：{error}。内容已放回输入框。")
            return True

    def _accept_running_input(self, text: str) -> bool:
        """The application keeps its editor active while the model is working.

        Tool questions and approval feedback still own their input future.
        No second reader competes with those prompts.
        """
        if self._run_state in {"Approval required", "Input required"}:
            return False
        if self._running_command is not None:
            command, self._running_command = self._running_command, None
            if text.strip().lower() in {"y", "yes", "是"}:
                self._cancel_active_turn()
                future = self.input._input_future
                if future is not None and not future.done():
                    future.set_result(command)
                else:
                    self.input._pending_submissions.appendleft(command)
            self.input._current_label = "❯"
            return True
        if not self._turn_active:
            return False
        text = text.strip()
        if not text:
            return True
        goal = getattr(self.agent, "goal_store", None)
        if text in {"/goal pause", "/goal status"} and goal is not None:
            if text.endswith("pause"):
                goal.pause()
            self.add_system_message(goal.describe())
        elif text.startswith("/"):
            self._running_command = text
            self.input._current_label = "取消本轮并执行命令？[y/N]"
            self.add_system_message(f"取消当前一轮并执行 {text}？输入 y 确认，其他输入表示继续当前一轮。")
        else:
            self.agent.steer(text)
            self._append_user_message(text)
            self.add_system_message("已收到补充要求，将在下一次模型调用前送入。")
        return True

    def _start_tool_status(self, tool_name: str) -> None:
        now = time.monotonic()
        self._active_tool_name = tool_name
        self._active_tool_started = now
        self._active_tool_activity = now

    def _start_working(self) -> None:
        self._stop_tool_status()
        self._turn_started = time.monotonic()
        self._working_tick = 0
        self._working_paused_at = None

        async def refresh() -> None:
            while True:
                if self._run_state == "Working":
                    self._working_tick += 1
                    if self.input._application is not None:
                        self.input._application.invalidate()
                await asyncio.sleep(0.12)

        self._tool_status_task = asyncio.create_task(refresh())

    def _render_working(self) -> str:
        if not self._turn_active or self._run_state != "Working":
            return ""
        frames = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
        elapsed = int(time.monotonic() - self._turn_started)
        stage = self._active_tool_name or ("正在回复" if self._stream_active else "等待模型回复")
        from prompt_toolkit.application import get_app

        width = get_app().output.get_size().columns
        prefix = f"{frames[self._working_tick % len(frames)]} Working · {elapsed}s · Esc 取消"
        return _truncate_display(f"{prefix} · {stage}", width)

    def _stop_tool_status(self) -> None:
        if self._tool_status_task is not None:
            self._tool_status_task.cancel()
            self._tool_status_task = None
        self._active_tool_name = ""

    def _render_statusline(self) -> str:
        from birdcode.statusline import StatusLine

        checker = getattr(self.agent, "permission_checker", None)
        manager = getattr(checker, "sandbox_manager", None)
        enforced = False
        if manager is not None:
            try:
                enforced = bool(manager.status.enforced)
            except (AttributeError, RuntimeError):
                enforced = False
        conversation = getattr(self, "_conversation", None)
        config = self._statusline_config
        picker = self.input._picker
        items = picker.enabled_items() if picker is not None and not isinstance(picker, PermissionModePicker) else config.items
        from prompt_toolkit.application import get_app
        width = get_app().output.get_size().columns
        return StatusLine(
            model=self.model,
            current_dir=getattr(self.agent, "work_dir", self.project_path),
            conversation=conversation,
            context_window=getattr(self.agent, "context_window", 0),
            permissions="Workspace" if enforced else "",
            approval_mode="Ask for approval",
            run_state=self._run_state,
            items=items,
            agent=self.agent,
        ).render(width=width)

    def _render_picker_preview(self, picker: Any) -> str:
        from prompt_toolkit.application import get_app

        from birdcode.statusline import StatusLine
        width = get_app().output.get_size().columns
        return StatusLine(
            model=self.model,
            current_dir=getattr(self.agent, "work_dir", self.project_path),
            conversation=getattr(self, "_conversation", None),
            context_window=getattr(self.agent, "context_window", 0),
            run_state=self._run_state,
            agent=self.agent,
            items=picker.enabled_items(),
        ).render(width=width)

    def _command_values(self) -> list[str]:
        values = [
            "/" + name
            for command in self.command_registry.list_commands()
            for name in [command.name]
        ]
        if "/quit" not in values:
            values.append("/quit")
        return values

    def _command_descriptions(self) -> dict[str, str]:
        descriptions = {
            "/" + command.name: command.description
            for command in self.command_registry.list_commands()
        }
        descriptions.setdefault("/quit", "退出 BirdCode")
        return descriptions

    # Minimal UIController adapter used by the existing command handlers.
    def add_system_message(self, text: str) -> None:
        self._finish_stream()
        self._append_transcript(None, text)

    def send_user_message(self, text: str) -> None:
        self._pending_user_message = text

    def set_plan_mode(self, enabled: bool) -> None:
        current = getattr(getattr(self.agent, "permission_mode", None), "value", self.permission_mode)
        if enabled:
            if current != PermissionMode.PLAN.value:
                self._permission_mode_before_plan = current
            target = PermissionMode.PLAN
        else:
            target = PermissionMode(
                self._permission_mode_before_plan or PermissionMode.DEFAULT.value
            )
            self._permission_mode_before_plan = None
        if hasattr(self.agent, "set_permission_mode"):
            try:
                self.agent.set_permission_mode(target)
            except ValueError as exc:
                self.add_system_message(f"权限模式未切换：{exc}")
                return
        self.permission_mode = target.value

    def get_token_count(self) -> tuple[int, int]:
        return self.agent.total_input_tokens, self.agent.total_output_tokens

    def permission_mode_changed(self, previous: PermissionMode, current: PermissionMode) -> None:
        if current is PermissionMode.PLAN and previous is not PermissionMode.PLAN:
            self._permission_mode_before_plan = previous.value
        elif current is not PermissionMode.PLAN:
            self._permission_mode_before_plan = None
        self.permission_mode = current.value

    def refresh_status(self) -> None:
        if self.input._application is not None:
            self.input._application.invalidate()

    async def choose_permission_mode(self) -> PermissionMode | None:
        picker = PermissionModePicker(self.agent.permission_mode)
        result = await self.input.run_picker(picker)
        return result if isinstance(result, PermissionMode) else None

    async def configure_statusline(self) -> None:
        from birdcode.statusline import StatusLinePicker

        picker = StatusLinePicker(self.config.get("statusline_path"))
        result = await self.input.run_picker(picker)
        if picker.error:
            self.add_system_message(f"状态栏配置保存失败: {picker.error}")
        elif result is False:
            self.add_system_message("状态栏配置已取消")
        else:
            from birdcode.statusline import load_statusline_config
            self._statusline_config = load_statusline_config(self.config.get("statusline_path"))
            self.add_system_message("状态栏配置已保存")

    @property
    def _mcp_server_info(self) -> str:
        return "connected" if self.mcp_manager is not None else ""

    def _command_context(self, args: str, conversation: ConversationManager) -> CommandContext:
        async def _render_restored(_messages) -> None:
            return None

        config = {
            **self.config,
            "registry": self.command_registry,
            "set_session": self._set_session,
            "set_conversation": self._set_conversation,
            "clear_chat": lambda: None,
            "render_restored": _render_restored,
            "resume_interrupted": self._resume_interrupted_session,
            "skill_loader": self.config.get("skill_loader"),
            "skill_executor": self.config.get("skill_executor"),
        }
        return CommandContext(
            args=args,
            agent=self.agent,
            conversation=conversation,
            session=self.session,
            session_manager=self.session_manager,
            memory_manager=self.memory_manager,
            ui=self,
            config=config,
        )

    def _set_session(self, session) -> None:
        from birdcode.filehistory import rebind_session_file_runtime

        self.session = session
        self._session_log.reset()
        runtime = rebind_session_file_runtime(
            agent=self.agent,
            registry=self.agent.registry,
            workspace_root=self.agent.work_dir,
            session_id=session.session_id,
            file_worker=self.file_worker,
            context_provider=(
                lambda: ToolExecutionContext(
                    working_directory=self.agent.work_dir,
                    sandbox_policy=self.agent.permission_checker.sandbox_manager.policy_for(
                        self.agent.permission_mode,
                        workspace_root=self.agent.work_dir,
                    ),
                )
            )
            if self.file_worker is not None
            else None,
        )
        self.file_history = runtime.root_history

    def _set_conversation(self, conversation: ConversationManager) -> None:
        self._conversation = conversation
        self._log_checkpoint_tail(conversation)
        self._tool_records.clear()
        self._pending_tools.clear()
        for message in conversation.history:
            for call in message.tool_uses:
                self._record_tool_use(call.tool_name, call.tool_use_id, call.arguments)
            for result in message.tool_results:
                record = self._pending_tools.pop(result.tool_use_id, None)
                if record is not None:
                    record.state = "失败" if result.is_error else "成功"
                    record.output = result.content
        for record in self._pending_tools.values():
            record.state = "未完成"
        self._pending_tools.clear()

    def _log_checkpoint_tail(self, conversation: ConversationManager) -> None:
        """Log what a restored checkpoint has after the session log ends.

        The log is written at the end of each turn, so a process that died
        mid-turn left that turn's model calls, and the results recovery later
        filled in, only in the checkpoint. Messages after the last one the log
        already has are appended in checkpoint order. A log that matches no
        message (older logs without ids) is left alone rather than duplicated.
        """
        if self.session is None or not conversation.history:
            return
        read_records = getattr(self.session, "read_records", None)
        if not callable(read_records):
            return
        logged: set[str] = set()
        records = cast(list[Any], read_records())
        for record in records:
            if record.tool_use_id and record.type.value == "tool_result":
                logged.add(f"tool-result:{record.tool_use_id}")
            elif record.message_id:
                logged.add(f"message:{record.message_id}")
        anchor = None
        for position, message in enumerate(conversation.history):
            if _session_log_keys(message) & logged:
                anchor = position
        if anchor is None:
            return
        persisted_ids: set[str] = set(logged)
        for message in conversation.history[: anchor + 1]:
            persisted_ids |= _session_log_keys(message)
        self._persist_new_messages(conversation, persisted_ids)

    async def _resume_interrupted_session(
        self, conversation: ConversationManager
    ) -> None:
        self._conversation = conversation
        await self._run_turn("", conversation)

    def _finish_stream(self) -> None:
        if self._stream_active:
            if not self._live_surface_active:
                self.transcript.end_stream()
            else:
                self._enqueue_output(self._end_live_stream)
            self._stream_active = False

    async def _dispatch_command(self, text: str, conversation: ConversationManager) -> bool:
        name, args, is_command = parse_command(text)
        if not is_command:
            return False
        if not name:
            name = "help"
        command = self.command_registry.find(name)
        if command is None:
            self.add_system_message(f"未知命令：/{name}，输入 /help 查看可用命令")
            return True
        self._pending_user_message = None
        try:
            await command.handler(self._command_context(args, conversation))
        except Exception as exc:
            self.add_system_message(f"命令执行失败: {exc}")
        if self._pending_user_message:
            prompt = self._pending_user_message
            self._pending_user_message = None
            await self._run_turn(prompt, conversation)
        return True

    async def run(self) -> None:
        self.transcript.stream.write(
            render_welcome(self.project_path, self.model, self.permission_mode)
            + "\n\n"
        )
        self.transcript.stream.flush()
        mark_blank = getattr(self.transcript, "mark_blank", None)
        if callable(mark_blank):
            mark_blank()
        conversation = ConversationManager()
        self._conversation = conversation
        await self.input.start()
        self._notification_task = asyncio.create_task(
            self._notification_loop(conversation),
            name="birdcode:line-notifications",
        )
        try:
            while True:
                text = await self.input.read("❯")
                if text is None:
                    if not await self._confirm_managed_process_exit():
                        continue
                    self.add_system_message("Input closed; exiting")
                    return
                text = text.strip()
                if not text:
                    continue
                if text in {"/exit", "/quit", "/q"}:
                    if not await self._confirm_managed_process_exit():
                        continue
                    self.add_system_message("Goodbye")
                    return
                if await self._dispatch_command(text, conversation):
                    conversation = getattr(self, "_conversation", conversation)
                    continue
                await self._run_turn(text, conversation)
        finally:
            try:
                if self._notification_task is not None:
                    self._notification_task.cancel()
                    try:
                        await self._notification_task
                    except asyncio.CancelledError:
                        pass
                    self._notification_task = None
                await self._stop_output_worker()
            finally:
                await self.input.close()

    async def _confirm_managed_process_exit(self) -> bool:
        manager = getattr(self, "process_task_manager", None)
        active = list(manager.active_tasks) if manager is not None else []
        if not active:
            return True
        lines = [f"仍有 {len(active)} 个托管后台任务正在运行："]
        now = datetime.now(UTC)
        for index, task in enumerate(active, start=1):
            elapsed = max(0, int((now - task.started_at).total_seconds()))
            lines.append(f"{index}. {task.name} 已运行 {elapsed} 秒")
        lines.append("退出将终止这些任务及其子进程。")
        self.add_system_message("\n".join(lines))
        answer = await self.input.read("终止任务并退出？[y/N]")
        return answer is not None and answer.strip().lower() in {"y", "yes"}

    async def _run_turn(self, text: str, conversation: ConversationManager) -> None:
        async with self._turn_lock:
            await self._run_turn_locked(text, conversation)

    async def _run_turn_locked(
        self, text: str, conversation: ConversationManager
    ) -> None:
        from birdcode.conversation import Message

        # Turns run for team notifications have no text; only a user turn may
        # reopen a team plan that paused after repeated failed reviews.
        team_manager = getattr(self.agent, "_team_manager", None)
        mark_turn_source = getattr(team_manager, "mark_turn_source", None)
        if callable(mark_turn_source):
            mark_turn_source(user=bool(text))

        # Results for calls a dead process left unanswered go into the history
        # (and the log) before this request, matching the checkpoint order.
        reconcile = getattr(self.agent, "reconcile_interrupted_tool_calls", None)
        if callable(reconcile):
            try:
                recovered = await cast(Any, reconcile)(conversation)
            except Exception:  # noqa: BLE001 - the run below reports checkpoint errors
                log.warning("Recovering interrupted tool calls failed", exc_info=True)
                recovered = []
            self._session_log.unlogged_keys |= {f"tool-result:{call_id}" for call_id in recovered}
        persisted_ids: set[str] = set()
        for message in conversation.history:
            persisted_ids |= _session_log_keys(message)
        persisted_ids -= self._session_log.unlogged_keys
        # Earlier messages that failed to log go first, keeping the log in order.
        self._persist_new_messages(conversation, persisted_ids)
        if text:
            self._append_user_message(text)
            user_message = Message(role="user", content=text)
            # One id for the conversation, the checkpoint and the session log,
            # so a /rewind marker can name this request exactly.
            conversation.add_user_message(text, message_id=user_message.message_id)
            self._append_to_session_log(user_message, persisted_ids)

        self._turn_active = True
        self._turn_task = asyncio.current_task()
        self._set_run_state("Working")
        self._start_working()
        try:
            self._cancel_turn_requested = False
            async for event in self.agent.run(conversation):
                if isinstance(event, ThinkingText):
                    if not self._thinking_active:
                        self._finish_stream()
                        self._append_transcript(None, "思考", style="thinking-title")
                        self._thinking_active = True
                    self._stream_transcript(event.text)
                    self._stream_active = True
                elif isinstance(event, StreamText):
                    if self._thinking_active:
                        self._finish_stream()
                        self._blank_transcript_line()
                        self._thinking_active = False
                    self._stream_transcript(event.text)
                    self._stream_active = True
                elif isinstance(event, ToolUseEvent):
                    self._finish_stream()
                    record = self._record_tool_use(event.tool_name, event.tool_id, event.arguments)
                    self._start_tool_status(self._tool_summary(record))
                elif isinstance(event, ToolActivityEvent):
                    self._active_tool_activity = time.monotonic()
                elif isinstance(event, PermissionRequest):
                    self.agent.submit_interrupt_response(
                        event.request_id, await self._permission(event)
                    )
                    if self._cancel_turn_requested:
                        raise asyncio.CancelledError
                elif isinstance(event, AskUserEvent):
                    await self._ask_user(event)
                elif isinstance(event, PlanApprovalRequest):
                    await self._approve_plan(event)
                elif isinstance(event, ToolResultEvent):
                    self._finish_stream()
                    self._record_tool_result(event)
                    if event.tool_name == "TodoWrite" and not event.is_error:
                        self._append_transcript(None, event.output)
                    if self._pending_tools:
                        self._active_tool_name = self._tool_summary(next(iter(self._pending_tools.values())))
                    else:
                        self._active_tool_name = ""
                        self._set_run_state("Working")
                elif isinstance(event, HookEvent):
                    self._finish_stream()
                    status = "ok" if event.success else "error"
                    self._append_transcript("hook", f"{event.hook_id} [{status}] {event.output}")
                elif isinstance(event, RetryEvent):
                    self._finish_stream()
                    self._append_transcript(None, f"retry: {event.reason}")
                elif isinstance(event, LoopGuardWarning):
                    self._finish_stream()
                    self._append_transcript(None, loop_guard_notice(event))
                elif isinstance(event, ErrorEvent):
                    self._finish_stream()
                    self._append_transcript("error", event.message)
                elif isinstance(event, GoalEvent):
                    if event.status != "active":
                        self._finish_stream()
                        self._append_transcript(None, event.message)
                elif isinstance(event, CompactNotification):
                    self._finish_stream()
                    self._record_compaction(conversation, persisted_ids, event)
                elif isinstance(event, TurnEvidenceEvent):
                    self._finish_stream()
                    notice = turn_evidence_notice(event)
                    if notice:
                        self._append_transcript(None, notice)
                elif isinstance(event, LoopComplete):
                    self._finish_stream()
                    self._persist_new_messages(conversation, persisted_ids)
        except asyncio.CancelledError:
            self._finish_stream()
            self._settle_pending_tools("已取消", display=False)
            self._append_transcript(None, "本回合已取消。")
            take_notifications: Any = getattr(
                self.agent, "take_cancellation_notifications", None
            )
            if callable(take_notifications):
                notifications: Any = take_notifications()
                for tool_name, outcome in notifications:
                    self._append_transcript(None, outcome.user_text(tool_name))
        except Exception as exc:
            self._finish_stream()
            self._append_transcript("error", str(exc))
        finally:
            self._settle_pending_tools("未完成")
            self._stop_tool_status()
            self._persist_new_messages(conversation, persisted_ids)
            if self.session is not None:
                self.session.update_usage(
                    input_tokens=self.agent.total_input_tokens,
                    output_tokens=self.agent.total_output_tokens,
                )
            self._turn_active = False
            self._turn_task = None
            self._set_run_state("Ready")

    async def _notification_loop(
        self, conversation: ConversationManager
    ) -> None:
        while True:
            await asyncio.sleep(2)
            await self._process_pending_notifications(conversation)

    async def _process_pending_notifications(
        self, conversation: ConversationManager
    ) -> bool:
        notification_fn: Any = getattr(self.agent, "notification_fn", None)
        if not callable(notification_fn) or self._turn_active or self._turn_lock.locked():
            return False
        async with self._turn_lock:
            if self._turn_active:
                return False
            notes: Any = notification_fn()
            if not notes:
                return False
            for note in notes:
                conversation.add_system_reminder(note)
            self.add_system_message("收到团队或后台任务通知，正在处理。")
            await self._run_turn_locked("", conversation)
            return True

    def _persist_new_messages(self, conversation, persisted_ids: set[str]) -> None:
        """Append messages not yet in the session log (see SessionLogRecorder)."""
        self._session_log.persist_new(conversation, persisted_ids)

    def _append_to_session_log(self, message, persisted_ids: set[str]) -> bool:
        return self._session_log.append(message, persisted_ids)

    def _record_compaction(
        self,
        conversation,
        persisted_ids: set[str],
        event: CompactNotification,
    ) -> None:
        self._session_log.record_compaction(conversation, persisted_ids, event)

    @staticmethod
    def _tool_summary(record: _ToolDisplayRecord) -> str:
        label, key = {
            "Bash": ("命令", "command"),
            "ReadFile": ("读取文件", "file_path"),
            "WriteFile": ("写入文件", "file_path"),
            "EditFile": ("修改文件", "file_path"),
            "Glob": ("查找文件", "pattern"),
            "Grep": ("搜索内容", "pattern"),
            "Agent": ("子任务", "description"),
        }.get(record.tool_name, (record.tool_name, ""))
        detail = record.arguments.get(key)
        text = f"{label} · {detail}" if isinstance(detail, str) and detail else label
        clean = " ".join(_ANSI_RE.sub("", text).split())
        return _truncate_display(clean, 80)

    def _record_tool_use(
        self, name: str, tool_id: str, arguments: dict[str, Any],
    ) -> _ToolDisplayRecord:
        record = self._pending_tools.get(tool_id)
        if record is None:
            record = _ToolDisplayRecord(tool_id, name, dict(arguments))
            self._tool_records.append(record)
            self._pending_tools[tool_id] = record
        return record

    def _record_tool_result(self, event: ToolResultEvent) -> None:
        record = self._pending_tools.pop(event.tool_id, None)
        if record is None:
            record = _ToolDisplayRecord(event.tool_id, event.tool_name, {})
            self._tool_records.append(record)
        record.state = "失败" if event.is_error else "成功"
        record.output = event.output
        record.elapsed = event.elapsed
        marker = "×" if event.is_error else "✓"
        self._append_transcript(None, f"  {marker} {self._tool_summary(record)}")
        if event.is_error:
            # Prefer stderr's first useful line, not the STDOUT/STDERR headings.
            error = event.output.split("STDERR:", 1)[-1]
            lines = [line.strip() for line in _ANSI_RE.sub("", error).splitlines()]
            reason = next((line for line in lines if line and line not in {"STDOUT:", "STDERR:"}), "工具执行失败")
            self._append_transcript(None, "    " + _truncate_display(reason, 100))

    def _settle_pending_tools(self, state: str, *, display: bool = True) -> None:
        for record in self._pending_tools.values():
            record.state = state
            if display:
                self._append_transcript(None, f"  × {self._tool_summary(record)} · {state}")
        self._pending_tools.clear()

    def show_tool_details(self, args: str) -> None:
        selection = args.strip()
        if not self._tool_records:
            self.add_system_message("暂无工具执行记录")
            return
        if not selection:
            start = max(0, len(self._tool_records) - 10)
            lines = ["工具执行记录（/tools <序号> 查看详情）："]
            lines.extend(
                f"  {index + 1}. {self._tool_summary(record)} · {record.state}"
                for index, record in enumerate(self._tool_records[start:], start)
            )
            self.add_system_message("\n".join(lines))
            return
        if selection == "last":
            index = len(self._tool_records) - 1
        elif selection.isascii() and selection.isdigit() and len(selection) <= 10:
            index = int(selection) - 1
        else:
            self.add_system_message("用法：/tools [序号|last]")
            return
        if not 0 <= index < len(self._tool_records):
            self.add_system_message("工具记录不存在，输入 /tools 查看序号")
            return
        record = self._tool_records[index]
        duration = f" · {record.elapsed:.2f}s" if record.elapsed is not None else ""
        self.add_system_message(
            f"工具 #{index + 1} · {self._tool_summary(record)}\n"
            f"状态: {record.state}{duration}\n"
            f"参数:\n{json.dumps(record.arguments, ensure_ascii=False, indent=2)}\n"
            f"输出:\n{record.output or '(无输出)'}"
        )

    async def _permission(
        self, request: PermissionRequest
    ) -> PermissionResponse | PermissionAnswer:
        self._finish_stream()
        if self._live_surface_active:
            await self.drain_output()
        self._set_run_state("Approval required")
        try:
            return await self.input.approve(request, str(getattr(self.agent, "work_dir", self.project_path)))
        finally:
            self._set_run_state("Working")

    async def _ask_user(self, event: AskUserEvent) -> None:
        self._set_run_state("Input required")
        answers: dict[str, str] = {}
        for question in event.questions:
            message = str(question.get("message") or question.get("name") or "")
            options = [str(option) for option in question.get("options") or []]
            multiple = question.get("type") == "checkbox"
            if options:
                lines = [message, *(f"  {number}. {option}" for number, option in enumerate(options, 1))]
                lines.append(
                    "输入编号（多选用逗号分隔），或直接输入你的回答"
                    if multiple
                    else "输入编号，或直接输入你的回答"
                )
                self.add_system_message("\n".join(lines))
                answer = await self.input.read("回答:")
            else:
                answer = await self.input.read(message or "Answer:")
            if answer is None:
                self.agent.submit_interrupt_response(event.request_id, answers)
                self._set_run_state("Working")
                return
            answers[question.get("name", "answer")] = _choice_answer(answer, options, multiple)
        self.agent.submit_interrupt_response(event.request_id, answers)
        self._set_run_state("Working")

    async def _approve_plan(self, event: PlanApprovalRequest) -> None:
        self._set_run_state("Approval required")
        if event.plan_content:
            self._append_transcript("plan", event.plan_content)
        before = self._permission_mode_before_plan
        previous = (
            PermissionMode(before)
            if before and before != PermissionMode.PLAN.value
            else PermissionMode.DEFAULT
        )
        answer = await self.input.read(
            "Execute plan with [1] acceptEdits (edits without asking; commands run "
            f"in the sandbox) / [2] back to {previous.value} (the mode before plan "
            "mode) / [3] bypassPermissions (full access; bypasses permission rules "
            "and sandbox restrictions) / [4] keep planning (stay in plan mode)"
        )
        normalized = answer.strip().lower() if answer is not None else "cancel"
        # dontAsk is still accepted by name, but it rejects commands that are
        # not provably read-only (tests, builds), so it is no longer offered.
        permission_mode = {
            "1": PermissionMode.ACCEPT_EDITS,
            "acceptedits": PermissionMode.ACCEPT_EDITS,
            "2": previous,
            "3": PermissionMode.BYPASS,
            "bypasspermissions": PermissionMode.BYPASS,
            "dontask": PermissionMode.DONT_ASK,
        }.get(normalized)
        feedback = ""
        if permission_mode is None and normalized in {"4", "keep", "keep planning"}:
            feedback = await self.input.read("Feedback for the plan (Enter to skip):") or ""
        self.agent.submit_plan_approval(event.request_id, permission_mode, feedback=feedback)
        if permission_mode is not None:
            self.permission_mode_changed(PermissionMode.PLAN, permission_mode)
        self._set_run_state("Working")
