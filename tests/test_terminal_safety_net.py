"""An exception inside the terminal never stops the interface.

prompt_toolkit's own handler prints the traceback and waits at "Press ENTER to
continue"; a render callback that fails does so on every redraw.
"""

from __future__ import annotations

import asyncio
import io
import logging

import pytest
from prompt_toolkit.application import create_app_session
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput

from birdcode.line_terminal import LineTranscript, _LineInput


async def _settle() -> None:
    await asyncio.sleep(0.15)


async def _run(line: _LineInput, pipe, keys: str) -> str | None:
    pipe.send_text(keys)
    return await asyncio.wait_for(line.read("❯"), 2)


@pytest.mark.asyncio
async def test_a_failing_render_callback_does_not_stop_the_interface(caplog) -> None:
    calls = {"count": 0}

    def working() -> str:
        calls["count"] += 1
        raise RuntimeError("render broke")

    reports: list[str] = []
    with create_pipe_input() as pipe, create_app_session(input=pipe, output=DummyOutput()):
        line = _LineInput(LineTranscript(io.StringIO()), working_text=working)
        line.on_internal_error = reports.append
        await line.start()
        try:
            with caplog.at_level(logging.ERROR, logger="birdcode.line_terminal"):
                for _ in range(3):
                    line._application.invalidate()
                    await _settle()
                assert await _run(line, pipe, "hello\r") == "hello"
        finally:
            await asyncio.wait_for(line.close(), 2)
    assert calls["count"] > 1
    assert len(reports) == 1 and "render broke" in reports[0]
    assert any("render broke" in record.getMessage() or record.exc_info for record in caplog.records)


@pytest.mark.asyncio
async def test_a_failing_key_handler_does_not_stop_the_interface() -> None:
    def cancel() -> None:
        raise RuntimeError("cancel broke")

    reports: list[str] = []
    with create_pipe_input() as pipe, create_app_session(input=pipe, output=DummyOutput()):
        line = _LineInput(
            LineTranscript(io.StringIO()), on_cancel=cancel, cancel_enabled=lambda: True
        )
        line.on_internal_error = reports.append
        await line.start()
        try:
            pipe.send_text("\x1b")
            await _settle()
            pipe.send_text("\x1b")
            await _settle()
            assert await _run(line, pipe, "next\r") == "next"
        finally:
            await asyncio.wait_for(line.close(), 2)
    assert reports == [reports[0]] and "cancel broke" in reports[0]


@pytest.mark.asyncio
async def test_an_error_elsewhere_in_the_event_loop_is_reported_once() -> None:
    reports: list[str] = []
    with create_pipe_input() as pipe, create_app_session(input=pipe, output=DummyOutput()):
        line = _LineInput(LineTranscript(io.StringIO()))
        line.on_internal_error = reports.append
        await line.start()
        try:
            loop = asyncio.get_running_loop()
            for _ in range(2):
                loop.call_soon(lambda: 1 / 0)
                await _settle()
            assert await _run(line, pipe, "still here\r") == "still here"
        finally:
            await asyncio.wait_for(line.close(), 2)
    assert len(reports) == 1 and "ZeroDivisionError" in reports[0]


@pytest.mark.asyncio
async def test_the_previous_loop_handler_is_restored_after_the_interface_closes() -> None:
    loop = asyncio.get_running_loop()

    def previous(loop, context) -> None:
        return None

    loop.set_exception_handler(previous)
    try:
        with create_pipe_input() as pipe, create_app_session(input=pipe, output=DummyOutput()):
            line = _LineInput(LineTranscript(io.StringIO()))
            await line.start()
            await _settle()
            assert loop.get_exception_handler() is not previous
            await asyncio.wait_for(line.close(), 2)
        assert loop.get_exception_handler() is previous
    finally:
        loop.set_exception_handler(None)
