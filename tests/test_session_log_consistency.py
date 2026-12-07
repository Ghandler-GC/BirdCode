"""The observational session JSONL must stay consistent with the checkpoint.

Long-term memory reads only the JSONL, so a failed write must not silently
lose messages, a rewind marker must name the exact request, and deleting a
session must also remove what was derived from it.
"""

from __future__ import annotations

import io
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from birdcode.commands.handlers.rewind import _record_rewind
from birdcode.commands.handlers.session import handle_session
from birdcode.commands.registry import CommandContext
from birdcode.conversation import ConversationManager, Message
from birdcode.line_terminal import LineTerminalRunner, LineTranscript
from birdcode.memory.session import RecordType, SessionManager, SessionRecord, cleanup_expired_sessions
from birdcode.memory.store import MemoryStore
from birdcode.runtime.events import LoopComplete


class _Agent:
    def __init__(self) -> None:
        self.registry = SimpleNamespace(get=lambda name: None)
        self.permission_mode = SimpleNamespace(value="default")
        self.permission_checker = None
        self.total_input_tokens = self.total_output_tokens = 0
        self.turns = 0

    def submit_interrupt_response(self, request_id, response) -> None:
        del request_id, response

    async def run(self, conversation: ConversationManager):
        self.turns += 1
        conversation.add_assistant_message(f"ANSWER_{self.turns}")
        yield LoopComplete(1)


def _records(project: Path) -> list[SessionRecord]:
    path = next(project.glob(".birdcode/sessions/*.jsonl"))
    records = [SessionRecord.from_jsonl(line) for line in path.read_text(encoding="utf-8").splitlines()]
    return [record for record in records if record is not None]


def _runner(project: Path) -> tuple[LineTerminalRunner, io.StringIO, object]:
    session = SessionManager(str(project)).create()
    output = io.StringIO()
    runner = LineTerminalRunner(
        _Agent(), transcript=LineTranscript(output), input_fn=lambda prompt: "", session=session
    )
    return runner, output, session


def _fail_once(session, predicate) -> None:
    real_append = session.append
    state = {"failed": False}

    def append(message: Message) -> None:
        if not state["failed"] and predicate(message):
            state["failed"] = True
            raise OSError(28, "No space left on device")
        real_append(message)

    session.append = append


@pytest.mark.asyncio
async def test_logged_user_message_has_the_conversation_message_id(tmp_path: Path) -> None:
    runner, _output, session = _runner(tmp_path)
    conversation = ConversationManager()

    await runner._run_turn("Q1", conversation)
    session.close()

    logged = next(record for record in _records(tmp_path) if record.type == RecordType.USER)
    assert logged.message_id == conversation.history[0].message_id


@pytest.mark.asyncio
async def test_answer_that_failed_to_log_is_written_before_the_next_request(tmp_path: Path) -> None:
    runner, output, session = _runner(tmp_path)
    _fail_once(session, lambda message: message.role == "assistant")
    conversation = ConversationManager()

    await runner._run_turn("Q1", conversation)
    assert "会话记录写入失败" in output.getvalue()
    await runner._run_turn("Q2", conversation)
    session.close()

    assert [record.content for record in _records(tmp_path)] == ["Q1", "ANSWER_1", "Q2", "ANSWER_2"]


@pytest.mark.asyncio
async def test_user_message_that_failed_to_log_does_not_end_the_terminal(tmp_path: Path) -> None:
    runner, output, session = _runner(tmp_path)
    _fail_once(session, lambda message: message.content == "Q1")
    conversation = ConversationManager()

    await runner._run_turn("Q1", conversation)
    await runner._run_turn("Q2", conversation)
    session.close()

    assert runner.agent.turns == 2
    assert "会话记录写入失败" in output.getvalue()
    assert [record.content for record in _records(tmp_path)] == ["Q1", "ANSWER_1", "Q2", "ANSWER_2"]


def test_rewind_marker_names_the_rewound_message(tmp_path: Path) -> None:
    session = SessionManager(str(tmp_path)).create()
    request = Message(role="user", content="继续")
    ctx = SimpleNamespace(session=session, ui=SimpleNamespace(add_system_message=lambda text: None))

    _record_rewind(ctx, request)
    session.close()

    marker = next(record for record in _records(tmp_path) if record.type == RecordType.REWIND)
    assert marker.content == {"user_text": "继续", "message_id": request.message_id}


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "home"
    path.mkdir()
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: path))
    return path


def _finished_session(project: Path, *, days_old: int = 0) -> tuple[SessionManager, str]:
    manager = SessionManager(str(project))
    session = manager.create()
    session.append(Message(role="user", content="hi"))
    if days_old:
        session.meta.last_active = datetime.now(timezone.utc) - timedelta(days=days_old)
        session.meta.save(manager._sessions_dir / f"{session.session_id}.meta")
    session_id = session.session_id
    session.close()
    backups = project / ".birdcode" / "file-history" / session_id
    backups.mkdir(parents=True)
    (backups / "backup-1").write_text("copy of a project file", encoding="utf-8")
    return manager, session_id


def _memory_with_recap(project: Path, session_id: str) -> MemoryStore:
    store = MemoryStore(project)
    store.append_session_summary(session_id, "## 2026-11-16\n- 端口改用 5433")
    state = store.load_state()
    state.setdefault("sessions", {})[session_id] = {"lines": 1, "fingerprint": "x"}
    store.save_state(state)
    return store


def test_deleting_a_session_removes_its_file_history(tmp_path: Path, home: Path) -> None:
    del home
    manager, session_id = _finished_session(tmp_path)

    assert manager.delete(session_id)

    assert not (tmp_path / ".birdcode" / "file-history" / session_id).exists()


@pytest.mark.asyncio
async def test_session_delete_command_forgets_the_memory_recap(tmp_path: Path, home: Path) -> None:
    del home
    manager, session_id = _finished_session(tmp_path)
    store = _memory_with_recap(tmp_path, session_id)

    async def delete_session(_session_id: str) -> bool:
        return True

    messages: list[str] = []
    ctx = CommandContext(
        args=f"delete {session_id}",
        agent=SimpleNamespace(delete_session=delete_session),
        conversation=ConversationManager(),
        session=None,
        session_manager=manager,
        memory_manager=store,
        ui=SimpleNamespace(add_system_message=messages.append),
        config={},
    )

    await handle_session(ctx)

    assert messages[-1] == f"会话已删除: {session_id}"
    assert store.read_session_summary(session_id) == ""
    assert session_id not in json.loads(store.state_path.read_text(encoding="utf-8"))["sessions"]
    assert not (tmp_path / ".birdcode" / "file-history" / session_id).exists()


@pytest.mark.asyncio
async def test_expired_session_cleanup_forgets_the_memory_recap(tmp_path: Path, home: Path) -> None:
    del home
    manager, session_id = _finished_session(tmp_path, days_old=40)
    store = _memory_with_recap(tmp_path, session_id)

    class _Runtime:
        async def delete_session(self, _session_id: str) -> bool:
            return True

    removed = await cleanup_expired_sessions(manager, _Runtime(), max_age_days=30, memory_store=store)

    assert removed == 1
    assert store.read_session_summary(session_id) == ""
    assert not (tmp_path / ".birdcode" / "file-history" / session_id).exists()


@pytest.mark.asyncio
async def test_failed_write_keeps_order_when_requests_repeat(tmp_path: Path) -> None:
    # Messages compare equal without their ids; the retry must still keep order.
    runner, _output, session = _runner(tmp_path)
    conversation = ConversationManager()
    await runner._run_turn("继续", conversation)
    real_append = session.append
    calls = {"n": 0}

    def append(message: Message) -> None:
        calls["n"] += 1
        if calls["n"] <= 2:
            raise OSError(28, "No space left on device")
        real_append(message)

    session.append = append
    await runner._run_turn("继续", conversation)
    await runner._run_turn("好", conversation)
    session.close()

    contents = [record.content for record in _records(tmp_path)]
    assert contents == ["继续", "ANSWER_1", "继续", "ANSWER_2", "好", "ANSWER_3"]
