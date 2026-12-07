"""Regressions for ownership, immutable publication and shared append protocols."""
from __future__ import annotations

import json
import multiprocessing
import os
import stat
import time
import asyncio
from pathlib import Path
from unittest.mock import patch

import pytest


@pytest.fixture(autouse=True)
def private_home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    return home


@pytest.mark.parametrize("kind", ["yaml", "prefix"])
def test_damaged_local_rules_never_fall_back_to_shared_allow(tmp_path, kind):
    from birdcode.permissions.rules import Rule, RuleEngine, PrefixRule

    local = tmp_path / ".birdcode" / "permissions.local.yaml"
    local.parent.mkdir()
    shared = local.with_name("permissions.yaml")
    shared.write_text('- rule: WriteFile(*)\n  effect: allow\n')
    target = local if kind == "yaml" else local.parent / "rules" / "auto.rules"
    target.parent.mkdir(exist_ok=True)
    damaged = '- rule: [\n' if kind == "yaml" else 'prefix_rule(pattern=['
    target.write_text(damaged)
    engine = RuleEngine(project_rules_path=shared, local_rules_path=local)
    assert engine.evaluate("WriteFile", "target.py") == "deny"
    appended = (engine.append_local_rule(Rule("ReadFile", "*", "allow"))
                if kind == "yaml" else
                engine.append_local_prefix_rule(PrefixRule(("echo",), "allow")))
    assert appended is False
    assert target.read_text() == damaged


def test_partially_invalid_yaml_does_not_discard_deny_rules(tmp_path):
    from birdcode.permissions.rules import RuleEngine

    path = tmp_path / "permissions.local.yaml"
    path.write_text('- rule: WriteFile(*)\n  effect: allow\n- rule: 42\n  effect: deny\n')
    assert RuleEngine(local_rules_path=path).evaluate("WriteFile", "x") == "deny"


@pytest.mark.asyncio
async def test_permission_command_reports_failed_persistence(tmp_path):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from birdcode.commands.handlers.permission import handle_permission
    from birdcode.permissions.rules import RuleEngine

    path = tmp_path / "permissions.local.yaml"
    path.write_text("- rule: [\n")
    ui = Mock()
    context = SimpleNamespace(
        args="add ReadFile(*) allow",
        agent=SimpleNamespace(permission_checker=SimpleNamespace(
            rule_engine=RuleEngine(local_rules_path=path))),
        ui=ui,
    )
    await handle_permission(context)
    assert "规则保存失败" in ui.add_system_message.call_args.args[0]
    assert path.read_text() == "- rule: [\n"


def test_session_has_one_owner_until_close(tmp_path):
    from birdcode.memory.session import SessionManager

    manager = SessionManager(str(tmp_path))
    session = manager.create()
    try:
        with pytest.raises(TimeoutError):
            manager.resume(session.session_id, timeout=0.02)
        with pytest.raises(TimeoutError):
            manager.delete(session.session_id, timeout=0.02)
    finally:
        session.close()
    resumed = manager.resume(session.session_id, timeout=0.02)
    assert resumed is not None
    resumed.session.close()
    with pytest.raises(RuntimeError, match="closed"):
        session.update_usage(input_tokens=1, output_tokens=1)
    assert manager.delete(session.session_id, timeout=0.02)


def _session_owner(project, home, connection):
    from birdcode.memory.session import SessionManager

    with patch.object(Path, "home", classmethod(lambda cls: Path(home))):
        session = SessionManager(project).create()
        connection.send(session.session_id)
        connection.recv()


def test_process_exit_releases_session_ownership(tmp_path, private_home):
    from birdcode.memory.session import SessionManager

    context = multiprocessing.get_context("spawn")
    parent, child = context.Pipe()
    process = context.Process(target=_session_owner, args=(str(tmp_path), str(private_home), child))
    process.start()
    try:
        assert parent.poll(10)
        session_id = parent.recv()
        manager = SessionManager(str(tmp_path))
        with pytest.raises(TimeoutError):
            manager.resume(session_id, timeout=0.02)
        process.terminate()
        process.join(10)
        resumed = manager.resume(session_id, timeout=0.2)
        assert resumed is not None
        resumed.session.close()
    finally:
        if process.is_alive():
            process.terminate()
        process.join(10)
        parent.close()
        child.close()


def test_team_owner_and_read_only_child(private_home, monkeypatch):
    from birdcode.teams.manager import TeamManager, TeamError

    monkeypatch.setattr("birdcode.teams.manager.DEFAULT_LOCK_TIMEOUT", 0.02)
    owner = TeamManager()
    other = TeamManager()
    try:
        team = owner.create_team("alpha", "lead", teammate_mode="in-process")
        with pytest.raises(TeamError, match="owned|ownership|busy"):
            other.get_team(team.name)
        child = other.get_team(team.name, recover_orphans=False)
        assert child is not None
        with pytest.raises(PermissionError):
            child.save()
        owner.close()
        replacement = TeamManager()
        try:
            assert replacement.get_team(team.name) is not None
        finally:
            replacement.close()
    finally:
        owner.close()
        other.close()


@pytest.mark.asyncio
async def test_read_only_team_manager_cannot_delete_live_team(private_home):
    from birdcode.teams.manager import TeamManager, TeamError

    owner, child = TeamManager(), TeamManager()
    try:
        team = owner.create_team("alpha", "lead", teammate_mode="in-process")
        child.get_team(team.name, recover_orphans=False)
        with pytest.raises(TeamError, match="Read-only"):
            await child.delete_team(team.name)
        assert Path(team.config_path).is_file()
        assert child.drain_lead_mailbox() == []
    finally:
        owner.close()
        child.close()


def test_mailbox_duplicate_publication_never_overwrites(tmp_path):
    from birdcode.teams.mailbox import Mailbox, create_message

    mailbox = Mailbox(tmp_path / "mailbox")
    message = create_message("a", "b", "original")
    mailbox.write("b", message)
    message.content = "replacement"
    with pytest.raises(FileExistsError):
        mailbox.write("b", message)
    assert [m.content for m in mailbox.read("b")] == ["original"]


def test_mailbox_ignores_directories_with_message_suffix(tmp_path):
    from birdcode.teams.mailbox import Mailbox, create_message, consume_messages

    mailbox = Mailbox(tmp_path / "mailbox")
    mailbox.write("b", create_message("a", "b", "work"))
    directory = tmp_path / "mailbox" / "b" / "bad.json"
    directory.mkdir()
    with consume_messages(mailbox, "b") as batch:
        assert [message.content for message in batch] == ["work"]
    assert directory.is_dir()


def test_mailbox_claim_is_exclusive_and_failed_processing_requeues(tmp_path):
    from birdcode.teams.mailbox import Mailbox, create_message, consume_messages

    first = Mailbox(tmp_path / "mailbox")
    second = Mailbox(tmp_path / "mailbox")
    first.write("b", create_message("a", "b", "work"))
    with pytest.raises(RuntimeError, match="handler"):
        with consume_messages(first, "b") as batch:
            assert len(batch) == 1
            with consume_messages(second, "b") as competing:
                assert competing == []
            raise RuntimeError("handler failed")
    assert len(second.read("b")) == 1
    with consume_messages(second, "b") as batch:
        assert len(batch) == 1
    assert first.read("b") == []
    assert list((tmp_path / "mailbox" / "b").rglob("*.json")) == []


def test_failed_mailbox_claim_returns_previously_claimed_messages(tmp_path, monkeypatch):
    from birdcode.teams import mailbox as module

    mailbox = module.Mailbox(tmp_path / "mailbox")
    for timestamp, content in [(1.0, "first"), (2.0, "second")]:
        message = module.create_message("a", "b", content)
        message.timestamp = timestamp
        mailbox.write("b", message)
    original = module.secure_move

    def fail_second(source, destination, **kwargs):
        if Path(source).name.startswith("2.000000_"):
            raise PermissionError("claim failed")
        return original(source, destination, **kwargs)

    monkeypatch.setattr(module, "secure_move", fail_second)
    with pytest.raises(PermissionError, match="claim failed"):
        mailbox.consume("b")
    assert [message.content for message in mailbox.read("b")] == ["first", "second"]


def test_existing_content_addressed_result_is_verified(tmp_path):
    from birdcode.context.manager import persist_tool_result

    path = persist_tool_result("id", "correct", tmp_path / "results")
    original = path.stat().st_ino
    assert persist_tool_result("id", "correct", tmp_path / "results") == path
    assert path.stat().st_ino == original
    path.write_text("corrupt")
    with pytest.raises(ValueError, match="content|integrity"):
        persist_tool_result("id", "correct", tmp_path / "results")
    assert path.read_text() == "corrupt"


def test_jsonl_reader_ignores_only_incomplete_tail(tmp_path):
    from birdcode.context.manager import load_replacement_records, REPLACEMENT_RECORDS_FILENAME

    line = json.dumps({"kind": "tool-result", "tool_use_id": "id", "replacement": "saved"})
    path = tmp_path / REPLACEMENT_RECORDS_FILENAME
    path.write_text(line + '\n{"kind":')
    assert len(load_replacement_records(tmp_path)) == 1
    path.write_text('{broken}\n' + line + '\n')
    with pytest.raises(ValueError):
        load_replacement_records(tmp_path)


def test_statusline_picker_refuses_external_edit(tmp_path):
    from birdcode.statusline import StatusLinePicker

    path = tmp_path / "statusline.yaml"
    path.write_text("items: [model]\n")
    picker = StatusLinePicker(path)
    external = "items: [run-state]\n"
    path.write_text(external)
    assert picker.handle_key("enter") is False
    assert picker.open is True
    assert picker.error
    assert path.read_text() == external


@pytest.mark.skipif(os.name == "nt", reason="POSIX rename and mode bits")
def test_path_lock_survives_target_replacement(tmp_path):
    from birdcode.file_access import locked_file

    path = tmp_path / "code.py"
    path.write_text("first")
    with locked_file(path, exclusive=True):
        replacement = tmp_path / "replacement"
        replacement.write_text("second")
        replacement.replace(path)
        with pytest.raises(TimeoutError):
            with locked_file(path, exclusive=True, timeout=0.02):
                pytest.fail("new inode bypassed the path lock")


@pytest.mark.skipif(os.name == "nt", reason="POSIX mode bits")
@pytest.mark.parametrize("kind", ["mcp", "tasks"])
def test_existing_sidecar_permissions_are_repaired(tmp_path, kind):
    if kind == "mcp":
        from birdcode.permissions.mcp_policy import MCPStateStore
        store = MCPStateStore(path=tmp_path / "state.yaml")
        path = store.path.with_name(store.path.name + ".lock")
        path.touch()
        path.chmod(0o644)
        with store._exclusive_lock():
            assert stat.S_IMODE(path.stat().st_mode) == 0o600
    else:
        from birdcode.teams.shared_task import SharedTaskStore
        store = SharedTaskStore(tmp_path / "tasks.json")
        store._lock_path.chmod(0o644)
        store.list_tasks()
        assert stat.S_IMODE(store._lock_path.stat().st_mode) == 0o600


def _append_writer(path, home, value, start):
    from birdcode.path_security import secure_append_text

    original_write = os.write
    def short_write(fd, data):
        time.sleep(0.001)
        return original_write(fd, data[:128])

    assert start.wait(10)
    with patch.object(Path, "home", classmethod(lambda cls: Path(home))):
        with patch("birdcode.path_security.os.write", short_write):
            secure_append_text(path, json.dumps({"id": value, "data": value * 8192}) + "\n",
                               root=Path(path).parent)


def test_multiple_jsonl_writers_keep_complete_records(tmp_path, private_home):
    context = multiprocessing.get_context("spawn")
    start = context.Event()
    path = tmp_path / "shared.jsonl"
    processes = [context.Process(target=_append_writer,
                                 args=(str(path), str(private_home), value, start))
                 for value in ("a", "b")]
    try:
        for process in processes:
            process.start()
        start.set()
        for process in processes:
            process.join(15)
            assert process.exitcode == 0
        records = [json.loads(line) for line in path.read_text().splitlines()]
        assert {r["id"] for r in records} == {"a", "b"}
        assert all(r["data"] == r["id"] * 8192 for r in records)
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
            process.join(10)


@pytest.mark.asyncio
async def test_cancelled_lock_wait_does_not_leak_ownership(tmp_path):
    from birdcode.locking import state_file_lock, async_state_file_lock

    path = tmp_path / "code.py"
    async def wait_for_lock():
        async with async_state_file_lock(path):
            pytest.fail("cancelled waiter entered its critical section")

    with state_file_lock(path):
        task = asyncio.create_task(wait_for_lock())
        await asyncio.sleep(0.05)
        task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    with state_file_lock(path, timeout=0.1):
        pass


@pytest.mark.asyncio
async def test_expired_live_session_is_not_deleted(tmp_path):
    from datetime import datetime, timezone, timedelta
    from birdcode.memory.session import SessionManager, cleanup_expired_sessions

    manager = SessionManager(str(tmp_path))
    session = manager.create()
    session.meta.last_active = datetime.now(timezone.utc) - timedelta(days=31)
    session._save_meta()
    class Runtime:
        async def delete_session(self, session_id):
            pytest.fail("deleted the checkpoint of a live owner")
    try:
        assert await cleanup_expired_sessions(manager, Runtime(), max_age_days=30) == 0
        assert manager.list()[0].id == session.session_id
    finally:
        session.close()
