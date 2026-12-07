from __future__ import annotations

import json
import os
import stat
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from birdcode.conversation import (
    ConversationManager,
    Message,
    ToolResultBlock,
    ToolUseBlock,
)
import birdcode.memory.instructions as instructions_module
from birdcode.memory.instructions import (
    MAX_INCLUDE_DEPTH,
    load_instructions,
    process_includes,
)
from birdcode.memory.session import (
    RecordType,
    Session,
    SessionManager,
    SessionMeta,
    SessionRecord,
    build_time_gap_message,
    make_compact_boundary,
    parse_compact_boundary,
    records_to_messages,
    validate_message_chain,
)

# =========================================================================
# A. 指令文件（BIRDCODE.md）
# =========================================================================

class TestProcessIncludes:
    def test_no_includes(self, tmp_path: Path) -> None:
        content = "line1\nline2\nline3"
        result = process_includes(content, tmp_path, tmp_path)
        assert result == content

    def test_basic_include(self, tmp_path: Path) -> None:
        child = tmp_path / "child.md"
        child.write_text("included content", encoding="utf-8")
        content = "before\n@include ./child.md\nafter"
        result = process_includes(content, tmp_path, tmp_path)
        assert "included content" in result
        assert "before" in result
        assert "after" in result

    def test_recursive_include(self, tmp_path: Path) -> None:
        grandchild = tmp_path / "grandchild.md"
        grandchild.write_text("deep content", encoding="utf-8")
        child = tmp_path / "child.md"
        child.write_text("@include ./grandchild.md", encoding="utf-8")
        content = "@include ./child.md"
        result = process_includes(content, tmp_path, tmp_path)
        assert "deep content" in result

    def test_depth_limit(self, tmp_path: Path) -> None:
        content = "should stop"
        result = process_includes(content, tmp_path, tmp_path, depth=MAX_INCLUDE_DEPTH)
        assert result == content

    def test_path_outside_project_blocked(self, tmp_path: Path) -> None:
        content = "@include ../../etc/passwd"
        result = process_includes(content, tmp_path, tmp_path)
        assert "blocked: path outside project" in result

    def test_file_not_found(self, tmp_path: Path) -> None:
        content = "@include ./nonexistent.md"
        result = process_includes(content, tmp_path, tmp_path)
        assert "skipped: file not found" in result

class TestLoadInstructions:
    def test_single_layer(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        birdcode_md = tmp_path / "BIRDCODE.md"
        birdcode_md.write_text("project instructions", encoding="utf-8")
        result = load_instructions(str(tmp_path))
        assert "project instructions" in result

    def test_multi_layer_priority(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        root_md = tmp_path / "BIRDCODE.md"
        root_md.write_text("root level", encoding="utf-8")
        dotdir = tmp_path / ".birdcode"
        dotdir.mkdir()
        dot_md = dotdir / "BIRDCODE.md"
        dot_md.write_text("dotdir level", encoding="utf-8")
        result = load_instructions(str(tmp_path))
        assert result.index("root level") < result.index("dotdir level")
        assert "\n---\n" in result

    def test_no_files_returns_empty(self, tmp_path: Path) -> None:
        result = load_instructions(str(tmp_path))
        assert result == ""

    def test_missing_worktree_local_instructions_fall_back_to_source(
        self, tmp_path: Path
    ) -> None:
        workspace = tmp_path / "worktree"
        source = tmp_path / "source"
        workspace.mkdir()
        local_dir = source / ".birdcode"
        local_dir.mkdir(parents=True)
        (local_dir / "BIRDCODE.md").write_text(
            "source-only instructions", encoding="utf-8"
        )

        result = load_instructions(str(workspace), fallback_root=str(source))

        assert "source-only instructions" in result


class TestAgentsMdInstructions:
    """AGENTS.md is the instruction file other coding agents read too."""

    @pytest.fixture(autouse=True)
    def _isolated_home(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
        home = tmp_path / "home"
        home.mkdir()
        monkeypatch.setenv("HOME", str(home))
        return home

    @staticmethod
    def _repo(tmp_path: Path) -> Path:
        repo = tmp_path / "repo"
        (repo / ".git").mkdir(parents=True)
        return repo

    def test_agents_md_in_the_project_root_is_loaded(self, tmp_path: Path) -> None:
        repo = self._repo(tmp_path)
        (repo / "AGENTS.md").write_text("agents rules", encoding="utf-8")

        assert "agents rules" in load_instructions(str(repo))

    def test_chain_runs_from_repository_root_to_working_directory(
        self, tmp_path: Path
    ) -> None:
        repo = self._repo(tmp_path)
        package = repo / "pkg" / "sub"
        package.mkdir(parents=True)
        (repo / "AGENTS.md").write_text("root rules", encoding="utf-8")
        (repo / "pkg" / "AGENTS.md").write_text("pkg rules", encoding="utf-8")
        (package / "AGENTS.md").write_text("sub rules", encoding="utf-8")
        (package / "BIRDCODE.md").write_text("birdcode rules", encoding="utf-8")

        result = load_instructions(str(package))

        assert (
            result.index("root rules")
            < result.index("pkg rules")
            < result.index("sub rules")
            < result.index("birdcode rules")
        )

    def test_override_replaces_agents_md_in_the_same_directory(
        self, tmp_path: Path
    ) -> None:
        repo = self._repo(tmp_path)
        package = repo / "pkg"
        package.mkdir()
        (repo / "AGENTS.md").write_text("root rules", encoding="utf-8")
        (package / "AGENTS.md").write_text("shared pkg rules", encoding="utf-8")
        (package / "AGENTS.override.md").write_text("local pkg rules", encoding="utf-8")

        result = load_instructions(str(package))

        assert "root rules" in result
        assert "local pkg rules" in result
        assert "shared pkg rules" not in result

    def test_without_a_repository_only_the_working_directory_is_read(
        self, tmp_path: Path
    ) -> None:
        parent = tmp_path / "plain"
        child = parent / "child"
        child.mkdir(parents=True)
        (parent / "AGENTS.md").write_text("parent rules", encoding="utf-8")
        (child / "AGENTS.md").write_text("child rules", encoding="utf-8")

        result = load_instructions(str(child))

        assert "child rules" in result
        assert "parent rules" not in result

    def test_chain_never_reads_above_the_home_directory(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        outer = tmp_path / "outer"
        (outer / ".git").mkdir(parents=True)
        home = outer / "home"
        project = home / "project"
        project.mkdir(parents=True)
        monkeypatch.setenv("HOME", str(home))
        (outer / "AGENTS.md").write_text("outside home", encoding="utf-8")
        (project / "AGENTS.md").write_text("project rules", encoding="utf-8")

        result = load_instructions(str(project))

        assert "project rules" in result
        assert "outside home" not in result

    def test_budget_drops_broader_files_before_the_most_specific(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(instructions_module, "PROJECT_DOC_MAX_BYTES", 100)
        repo = self._repo(tmp_path)
        package = repo / "pkg"
        package.mkdir()
        (repo / "AGENTS.md").write_text("root " + "x" * 95, encoding="utf-8")
        (package / "AGENTS.md").write_text("pkg rules", encoding="utf-8")

        result = load_instructions(str(package))

        assert "pkg rules" in result
        assert "root " not in result

    def test_budget_truncates_a_single_oversized_file(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(instructions_module, "PROJECT_DOC_MAX_BYTES", 50)
        repo = self._repo(tmp_path)
        (repo / "AGENTS.md").write_text("start " + "y" * 200, encoding="utf-8")

        result = load_instructions(str(repo))

        assert result.startswith("start ")
        assert "truncated" in result
        assert len(result.encode("utf-8")) < 200

    def test_user_level_agents_md_is_loaded(
        self, tmp_path: Path, _isolated_home: Path
    ) -> None:
        user_dir = _isolated_home / ".birdcode"
        user_dir.mkdir()
        (user_dir / "AGENTS.md").write_text("user agents rules", encoding="utf-8")
        repo = self._repo(tmp_path)
        (repo / "AGENTS.md").write_text("project rules", encoding="utf-8")

        result = load_instructions(str(repo))

        assert result.index("project rules") < result.index("user agents rules")

    def test_symlinked_agents_md_is_not_followed(self, tmp_path: Path) -> None:
        repo = self._repo(tmp_path)
        outside = tmp_path / "secret.md"
        outside.write_text("SECRET_SENTINEL", encoding="utf-8")
        try:
            (repo / "AGENTS.md").symlink_to(outside)
        except OSError:
            pytest.skip("symlinks unavailable")

        assert "SECRET_SENTINEL" not in load_instructions(str(repo))

    def test_worktree_without_agents_md_falls_back_to_source(
        self, tmp_path: Path
    ) -> None:
        workspace = tmp_path / "worktree"
        workspace.mkdir()
        source = self._repo(tmp_path)
        (source / "AGENTS.md").write_text("source agents rules", encoding="utf-8")

        result = load_instructions(str(workspace), fallback_root=str(source))

        assert "source agents rules" in result

# =========================================================================
# B. 会话记录 SessionRecord
# =========================================================================

class TestSessionRecord:
    def test_user_message_roundtrip(self) -> None:
        msg = Message(role="user", content="hello world")
        records = SessionRecord.from_message(msg)
        assert len(records) == 1
        assert records[0].type == RecordType.USER
        assert records[0].content == "hello world"

        line = records[0].to_jsonl()
        restored = SessionRecord.from_jsonl(line)
        assert restored is not None
        assert restored.type == RecordType.USER
        assert restored.content == "hello world"

    def test_assistant_with_tool_uses(self) -> None:
        msg = Message(
            role="assistant",
            content="Let me check",
            tool_uses=[
                ToolUseBlock(tool_use_id="t1", tool_name="ReadFile", arguments={"path": "/a"})
            ],
        )
        records = SessionRecord.from_message(msg)
        assert len(records) == 1
        assert records[0].type == RecordType.ASSISTANT
        assert isinstance(records[0].content, list)
        assert records[0].content[0]["type"] == "text"
        assert records[0].content[1]["type"] == "tool_use"

    def test_tool_results_multiple_records(self) -> None:
        msg = Message(
            role="user",
            content="",
            tool_results=[
                ToolResultBlock(tool_use_id="t1", content="result1"),
                ToolResultBlock(tool_use_id="t2", content="result2", is_error=True),
            ],
        )
        records = SessionRecord.from_message(msg)
        assert len(records) == 2
        assert records[0].type == RecordType.TOOL_RESULT
        assert records[0].tool_use_id == "t1"
        assert records[1].is_error is True

    def test_malformed_jsonl_returns_none(self) -> None:
        assert SessionRecord.from_jsonl("{bad json") is None
        assert SessionRecord.from_jsonl('{"type":"unknown","content":"x","timestamp":"2025-01-01T00:00:00"}') is None

    def test_plain_assistant_message(self) -> None:
        msg = Message(role="assistant", content="done")
        records = SessionRecord.from_message(msg)
        assert len(records) == 1
        assert records[0].content == "done"

# =========================================================================
# C. 会话 Session 与会话管理器 SessionManager
# =========================================================================

class TestSession:
    def test_update_usage_persists_input_and_output_tokens(
        self, tmp_path: Path
    ) -> None:
        manager = SessionManager(str(tmp_path))
        session = manager.create()

        session.update_usage(input_tokens=120, output_tokens=30)
        session.close()
        resumed = manager.resume(session.session_id)
        assert resumed is not None
        assert resumed.session.meta.input_tokens == 120
        assert resumed.session.meta.output_tokens == 30
        assert resumed.session.meta.total_tokens == 150
        resumed.session.close()

    def test_append_writes_human_readable_jsonl_and_updates_metadata(
        self, tmp_path: Path
    ) -> None:
        sessions_dir = tmp_path / ".birdcode" / "sessions"
        sessions_dir.mkdir(parents=True)
        meta = SessionMeta(id="test_session")
        meta.save(sessions_dir / "test_session.meta")
        jsonl_path = sessions_dir / "test_session.jsonl"

        with open(jsonl_path, "a", encoding="utf-8") as f:
            session = Session("test_session", f, meta, sessions_dir)
            session.append(Message(role="user", content="hello"))
            session.append(Message(role="assistant", content="hi"))

        lines = jsonl_path.read_text(encoding="utf-8").strip().splitlines()
        records = [SessionRecord.from_jsonl(line) for line in lines]
        assert [record.content for record in records if record is not None] == [
            "hello",
            "hi",
        ]
        assert meta.message_count == 2
        assert meta.title == "hello"

    def test_jsonl_write_failure_raises_and_leaves_metadata_for_the_retry(
        self, tmp_path: Path
    ) -> None:
        # The terminal retries failed writes in order; a swallowed failure
        # would leave a silent gap in the middle of the log instead.
        sessions_dir = tmp_path / ".birdcode" / "sessions"
        sessions_dir.mkdir(parents=True)
        meta = SessionMeta(id="test_session")
        blocker = sessions_dir / "test_session.jsonl"
        blocker.mkdir()
        session = Session("test_session", None, meta, sessions_dir)

        with pytest.raises(OSError):
            session.append(Message(role="user", content="hello"))
        assert meta.message_count == 0
        assert meta.title == ""

        blocker.rmdir()
        session.append(Message(role="user", content="hello"))
        assert meta.message_count == 1
        assert meta.title == "hello"
        assert SessionMeta.load(sessions_dir / "test_session.meta") is not None

    @pytest.mark.skipif(os.name == "nt", reason="POSIX mode bits are not Windows ACLs")
    def test_jsonl_and_metadata_are_private(self, tmp_path: Path) -> None:
        manager = SessionManager(str(tmp_path))
        session = manager.create()
        session.append(Message(role="user", content="secret"))

        jsonl_path = manager._sessions_dir / f"{session.session_id}.jsonl"
        meta_path = manager._sessions_dir / f"{session.session_id}.meta"
        assert stat.S_IMODE(jsonl_path.stat().st_mode) == 0o600
        assert stat.S_IMODE(meta_path.stat().st_mode) == 0o600
        assert stat.S_IMODE(manager._sessions_dir.stat().st_mode) == 0o700

    def test_title_set_from_first_user_message(self, tmp_path: Path) -> None:
        sessions_dir = tmp_path / ".birdcode" / "sessions"
        sessions_dir.mkdir(parents=True)
        meta = SessionMeta(id="test_session")
        jsonl_path = sessions_dir / "test_session.jsonl"

        with open(jsonl_path, "a", encoding="utf-8") as f:
            session = Session("test_session", f, meta, sessions_dir)
            session.append(Message(role="assistant", content="welcome"))
            assert meta.title == ""
            session.append(Message(role="user", content="my first question"))
            assert meta.title == "my first question"

class TestSessionManager:

    def test_create_and_list(self, tmp_path: Path) -> None:
        mgr = SessionManager(str(tmp_path))
        s1 = mgr.create()
        s1.append(Message(role="user", content="test"))
        s1.close()

        s2 = mgr.create()
        s2.append(Message(role="user", content="test2"))
        s2.close()

        metas = mgr.list()
        assert len(metas) == 2
        assert metas[0].last_active >= metas[1].last_active

    def test_delete(self, tmp_path: Path) -> None:
        mgr = SessionManager(str(tmp_path))
        s = mgr.create()
        sid = s.session_id
        s.close()

        assert mgr.delete(sid) is True
        assert mgr.delete(sid) is False
        assert len(mgr.list()) == 0

    def test_cleanup_removes_old_sessions(self, tmp_path: Path) -> None:
        mgr = SessionManager(str(tmp_path))
        s = mgr.create()
        s.meta.last_active = datetime.now(timezone.utc) - timedelta(days=31)
        s.meta.save(mgr._sessions_dir / f"{s.session_id}.meta")
        s.close()

        removed = mgr.cleanup(max_age_days=30)
        assert removed == 1
        assert len(mgr.list()) == 0

    @pytest.mark.asyncio
    async def test_coordinated_cleanup_removes_checkpoint_before_catalog(
        self, tmp_path: Path
    ) -> None:
        from birdcode.memory.session import cleanup_expired_sessions

        manager = SessionManager(str(tmp_path))
        session = manager.create()
        session.meta.last_active = datetime.now(timezone.utc) - timedelta(days=31)
        session.meta.save(manager._sessions_dir / f"{session.session_id}.meta")
        session.close()
        deleted_threads: list[str] = []

        class _Runtime:
            async def delete_session(self, session_id: str) -> bool:
                deleted_threads.append(session_id)
                return True

        removed = await cleanup_expired_sessions(manager, _Runtime(), max_age_days=30)

        assert removed == 1
        assert deleted_threads == [session.session_id]
        assert manager.resume(session.session_id) is None

    def test_resume_rejects_catalog_path_traversal(self, tmp_path: Path) -> None:
        manager = SessionManager(str(tmp_path))
        escaped = manager._sessions_dir.parent / "escaped.meta"
        SessionMeta(id="escaped").save(escaped)

        assert manager.resume("../escaped") is None

    def test_create_generates_valid_id(self, tmp_path: Path) -> None:
        mgr = SessionManager(str(tmp_path))
        s = mgr.create()
        assert s.session_id.startswith("session_")
        assert len(s.session_id.split("_")) == 4
        s.close()

# =========================================================================
# D. 消息链校验与会话恢复
# =========================================================================

class TestValidateMessageChain:
    def test_complete_chain(self) -> None:
        now = datetime.now(timezone.utc)
        records = [
            SessionRecord(type=RecordType.USER, content="hi", timestamp=now),
            SessionRecord(
                type=RecordType.ASSISTANT,
                content=[
                    {"type": "text", "text": "checking"},
                    {"type": "tool_use", "id": "t1", "name": "ReadFile", "input": {}},
                ],
                timestamp=now,
            ),
            SessionRecord(
                type=RecordType.TOOL_RESULT,
                content="file content",
                timestamp=now,
                tool_use_id="t1",
            ),
            SessionRecord(type=RecordType.ASSISTANT, content="done", timestamp=now),
        ]
        assert validate_message_chain(records) == 4

    def test_truncate_at_missing_tool_result(self) -> None:
        now = datetime.now(timezone.utc)
        records = [
            SessionRecord(type=RecordType.USER, content="hi", timestamp=now),
            SessionRecord(type=RecordType.ASSISTANT, content="ok", timestamp=now),
            SessionRecord(
                type=RecordType.ASSISTANT,
                content=[
                    {"type": "tool_use", "id": "t2", "name": "Bash", "input": {}},
                ],
                timestamp=now,
            ),
        ]
        assert validate_message_chain(records) == 2

    def test_empty_records(self) -> None:
        assert validate_message_chain([]) == 0

class TestRecordsToMessages:
    def test_basic_roundtrip(self) -> None:
        now = datetime.now(timezone.utc)
        records = [
            SessionRecord(type=RecordType.USER, content="hello", timestamp=now),
            SessionRecord(type=RecordType.ASSISTANT, content="world", timestamp=now),
        ]
        messages = records_to_messages(records)
        assert len(messages) == 2
        assert messages[0].role == "user"
        assert messages[1].role == "assistant"

    def test_tool_result_grouping(self) -> None:
        now = datetime.now(timezone.utc)
        records = [
            SessionRecord(type=RecordType.USER, content="go", timestamp=now),
            SessionRecord(
                type=RecordType.ASSISTANT,
                content=[
                    {"type": "tool_use", "id": "t1", "name": "ReadFile", "input": {}},
                    {"type": "tool_use", "id": "t2", "name": "Bash", "input": {}},
                ],
                timestamp=now,
            ),
            SessionRecord(
                type=RecordType.TOOL_RESULT, content="r1", timestamp=now, tool_use_id="t1"
            ),
            SessionRecord(
                type=RecordType.TOOL_RESULT, content="r2", timestamp=now, tool_use_id="t2"
            ),
            SessionRecord(type=RecordType.ASSISTANT, content="done", timestamp=now),
        ]
        messages = records_to_messages(records)
        assert len(messages) == 4
        assert messages[0].role == "user"
        assert messages[1].role == "assistant"
        assert len(messages[1].tool_uses) == 2
        assert messages[2].role == "user"
        assert len(messages[2].tool_results) == 2
        assert messages[3].role == "assistant"

    def test_system_prompt_skipped(self) -> None:
        now = datetime.now(timezone.utc)
        records = [
            SessionRecord(type=RecordType.SYSTEM_PROMPT, content="system", timestamp=now),
            SessionRecord(type=RecordType.USER, content="hi", timestamp=now),
        ]
        messages = records_to_messages(records)
        assert len(messages) == 1
        assert messages[0].content == "hi"

class TestSessionResume:
    def test_resume_returns_catalog_entry_without_duplicate_messages(self, tmp_path: Path) -> None:
        mgr = SessionManager(str(tmp_path))
        s = mgr.create()
        sid = s.session_id
        s.append(Message(role="user", content="hello"))
        s.append(Message(role="assistant", content="hi"))
        s.close()

        result = mgr.resume(sid)
        assert result is not None
        assert result.messages == []
        result.session.close()

    def test_resume_nonexistent_returns_none(self, tmp_path: Path) -> None:
        mgr = SessionManager(str(tmp_path))
        assert mgr.resume("nonexistent") is None

    def test_resume_truncates_incomplete_chain(self, tmp_path: Path) -> None:
        mgr = SessionManager(str(tmp_path))
        s = mgr.create()
        sid = s.session_id
        s.append(Message(role="user", content="start"))
        s.append(Message(role="assistant", content="ok"))
        s.append(
            Message(
                role="assistant",
                content="checking",
                tool_uses=[
                    ToolUseBlock(tool_use_id="t1", tool_name="Bash", arguments={"command": "ls"})
                ],
            )
        )
        s.close()

        result = mgr.resume(sid)
        assert result is not None
        assert result.messages == []
        result.session.close()

# =========================================================================
# D2. 压缩边界的持久化 + 恢复时重新加载压缩后的状态
# =========================================================================

class TestCompactBoundaryRoundTrip:
    def test_make_and_parse_boundary_text_only(self) -> None:
        keep = [
            Message(role="user", content="recent question"),
            Message(role="assistant", content="recent answer"),
        ]
        rec = make_compact_boundary("the summary", keep)
        assert rec.type == RecordType.COMPACT_BOUNDARY
        assert rec.content["summary"] == "the summary"

        # JSONL 往返序列化（content 是一个 dict，必须能完整地序列化/反序列化）
        line = rec.to_jsonl()
        restored = SessionRecord.from_jsonl(line)
        assert restored is not None
        assert restored.type == RecordType.COMPACT_BOUNDARY

        summary, keep_msgs = parse_compact_boundary(restored)
        assert summary == "the summary"
        assert len(keep_msgs) == 2
        assert keep_msgs[0].role == "user"
        assert keep_msgs[0].content == "recent question"
        assert keep_msgs[1].role == "assistant"
        assert keep_msgs[1].content == "recent answer"

    def test_boundary_preserves_tool_pairs_in_keep(self) -> None:
        # 保留的尾部消息中包含 tool_use ↔ tool_result 配对，必须完整保留
        keep = [
            Message(
                role="assistant",
                content="running",
                tool_uses=[
                    ToolUseBlock(tool_use_id="t9", tool_name="Bash", arguments={"command": "ls"})
                ],
            ),
            Message(
                role="user",
                content="",
                tool_results=[ToolResultBlock(tool_use_id="t9", content="file.txt")],
            ),
            Message(role="assistant", content="done"),
        ]
        rec = make_compact_boundary("sum", keep)
        restored = SessionRecord.from_jsonl(rec.to_jsonl())
        _, keep_msgs = parse_compact_boundary(restored)
        assert len(keep_msgs) == 3
        assert keep_msgs[0].tool_uses[0].tool_use_id == "t9"
        assert keep_msgs[1].tool_results[0].tool_use_id == "t9"
        assert keep_msgs[1].tool_results[0].content == "file.txt"
        assert keep_msgs[2].content == "done"

    def test_parse_malformed_boundary_degrades(self) -> None:
        bad = SessionRecord(
            type=RecordType.COMPACT_BOUNDARY, content="not a dict",
            timestamp=datetime.now(timezone.utc),
        )
        summary, keep_msgs = parse_compact_boundary(bad)
        assert summary == ""
        assert keep_msgs == []

    def test_resume_ignores_compacted_jsonl_history(self, tmp_path: Path) -> None:
        """JSONL 只供人工查看，SessionManager 不再从中恢复消息。"""
        mgr = SessionManager(str(tmp_path))
        s = mgr.create()
        sid = s.session_id

        # 已被摘要掉的原始前缀——不应被重放。
        s.append(Message(role="user", content="OLD raw question one"))
        s.append(Message(role="assistant", content="OLD raw answer one"))
        s.append(Message(role="user", content="OLD raw question two"))
        s.append(Message(role="assistant", content="OLD raw answer two"))

        # 边界内联了摘要 + 原样保留的尾部消息。
        keep = [
            Message(role="user", content="KEPT recent question"),
            Message(role="assistant", content="KEPT recent answer"),
        ]
        s.append_record(make_compact_boundary("SUMMARY OF OLD STUFF", keep))

        # 边界之后的续写。
        s.append(Message(role="user", content="NEW followup"))
        s.append(Message(role="assistant", content="NEW reply"))
        s.close()

        result = mgr.resume(sid)
        assert result is not None
        assert result.messages == []
        result.session.close()

    def test_resume_ignores_multiple_jsonl_boundaries(self, tmp_path: Path) -> None:
        """JSONL 中有多少压缩边界都不会改变恢复结果。"""
        mgr = SessionManager(str(tmp_path))
        s = mgr.create()
        sid = s.session_id

        s.append(Message(role="user", content="gen0 raw"))
        s.append_record(make_compact_boundary("FIRST summary", [
            Message(role="user", content="gen1 kept"),
        ]))
        s.append(Message(role="assistant", content="between boundaries"))
        s.append_record(make_compact_boundary("SECOND summary", [
            Message(role="user", content="gen2 kept"),
        ]))
        s.append(Message(role="user", content="after second"))
        s.close()

        result = mgr.resume(sid)
        assert result is not None
        assert result.messages == []
        result.session.close()

    def test_resume_ignores_plain_jsonl_history(self, tmp_path: Path) -> None:
        """没有压缩边界的旧 JSONL 同样不会被恢复。"""
        mgr = SessionManager(str(tmp_path))
        s = mgr.create()
        sid = s.session_id
        s.append(Message(role="user", content="q1"))
        s.append(Message(role="assistant", content="a1"))
        s.append(Message(role="user", content="q2"))
        s.append(Message(role="assistant", content="a2"))
        s.close()

        result = mgr.resume(sid)
        assert result is not None
        assert result.messages == []
        result.session.close()

    def test_append_record_does_not_bump_message_count(self, tmp_path: Path) -> None:
        mgr = SessionManager(str(tmp_path))
        s = mgr.create()
        s.append(Message(role="user", content="hi"))
        before = s.meta.message_count
        s.append_record(make_compact_boundary("x", []))
        assert s.meta.message_count == before  # 边界只是一个标记，不算一轮对话
        s.close()

# =========================================================================
# E. 时间间隔提示消息
# =========================================================================

class TestTimeGapMessage:
    def test_no_gap_returns_none(self) -> None:
        recent = datetime.now(timezone.utc) - timedelta(hours=1)
        assert build_time_gap_message(recent) is None

    def test_gap_returns_message(self) -> None:
        old = datetime.now(timezone.utc) - timedelta(hours=48)
        msg = build_time_gap_message(old)
        assert msg is not None
        assert "代码可能有变更" in msg.content

# =========================================================================
# F. 会话元数据 SessionMeta
# =========================================================================

class TestSessionMeta:
    def test_save_and_load(self, tmp_path: Path) -> None:
        meta = SessionMeta(
            id="test_123",
            title="Test session",
            summary="A test",
            message_count=10,
            total_tokens=5000,
            input_tokens=4500,
            output_tokens=500,
        )
        path = tmp_path / "test.meta"
        meta.save(path)

        loaded = SessionMeta.load(path)
        assert loaded is not None
        assert loaded.id == "test_123"
        assert loaded.title == "Test session"
        assert loaded.message_count == 10
        assert loaded.input_tokens == 4500
        assert loaded.output_tokens == 500

    def test_load_old_metadata_derives_input_tokens_from_total(
        self, tmp_path: Path
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        path = tmp_path / "legacy.meta"
        path.write_text(
            '{"id":"legacy","total_tokens":42,"created_at":"'
            + now
            + '","last_active":"'
            + now
            + '"}',
            encoding="utf-8",
        )

        loaded = SessionMeta.load(path)

        assert loaded is not None
        assert loaded.input_tokens == 42
        assert loaded.output_tokens == 0

    def test_load_invalid_returns_none(self, tmp_path: Path) -> None:
        path = tmp_path / "bad.meta"
        path.write_text("not json", encoding="utf-8")
        assert SessionMeta.load(path) is None

# =========================================================================
# H. 会话注入长期记忆 inject_long_term_memory
# =========================================================================

class TestConversationInjection:
    def test_inject_long_term_memory(self) -> None:
        conv = ConversationManager()
        conv.inject_environment("env info")
        conv.inject_long_term_memory("project rules", "user prefs")

        assert len(conv.history) == 2
        assert conv.history[0].content == "env info"
        assert "<system-reminder>" in conv.history[1].content
        assert "birdcodeMd" in conv.history[1].content
        assert "project rules" in conv.history[1].content
        assert "autoMemory" in conv.history[1].content
        assert "user prefs" in conv.history[1].content
        assert "currentDate" in conv.history[1].content
        assert conv.ltm_injected is True

    def test_inject_idempotent(self) -> None:
        conv = ConversationManager()
        conv.inject_long_term_memory("rules", "mems")
        conv.inject_long_term_memory("rules2", "mems2")
        assert sum(1 for m in conv.history if "<system-reminder>" in m.content) == 1

    def test_inject_instructions_only(self) -> None:
        conv = ConversationManager()
        conv.inject_long_term_memory("rules", "")
        assert len(conv.history) == 1
        assert "<system-reminder>" in conv.history[0].content
        assert "birdcodeMd" in conv.history[0].content
        assert "rules" in conv.history[0].content

    def test_inject_memories_only(self) -> None:
        conv = ConversationManager()
        conv.inject_long_term_memory("", "mems")
        assert len(conv.history) == 1
        assert "<system-reminder>" in conv.history[0].content
        assert "autoMemory" in conv.history[0].content
        assert "mems" in conv.history[0].content

    def test_inject_nothing(self) -> None:
        conv = ConversationManager()
        conv.inject_long_term_memory("", "")
        assert len(conv.history) == 0
        assert conv.ltm_injected is False

    def test_replace_history_resets_ltm(self) -> None:
        conv = ConversationManager()
        conv.inject_long_term_memory("rules", "mems")
        assert conv.ltm_injected is True
        conv.replace_history([])
        assert conv.ltm_injected is False

class TestSessionRetention:
    @pytest.mark.asyncio
    async def test_sessions_older_than_thirty_days_are_kept_without_retention(
        self, tmp_path: Path
    ) -> None:
        from birdcode.memory.session import cleanup_expired_sessions

        manager = SessionManager(str(tmp_path))
        session = manager.create()
        session.meta.last_active = datetime.now(timezone.utc) - timedelta(days=400)
        session.meta.save(manager._sessions_dir / f"{session.session_id}.meta")
        session.close()
        deleted_threads: list[str] = []

        class _Runtime:
            async def delete_session(self, session_id: str) -> bool:
                deleted_threads.append(session_id)
                return True

        removed = await cleanup_expired_sessions(manager, _Runtime(), max_age_days=None)

        assert removed == 0
        assert deleted_threads == []
        resumed = manager.resume(session.session_id)
        assert resumed is not None
        resumed.session.close()

    def test_catalog_cleanup_without_retention_removes_nothing(
        self, tmp_path: Path
    ) -> None:
        manager = SessionManager(str(tmp_path))
        session = manager.create()
        session.meta.last_active = datetime.now(timezone.utc) - timedelta(days=400)
        session.meta.save(manager._sessions_dir / f"{session.session_id}.meta")
        session.close()

        assert manager.cleanup(max_age_days=None) == 0
        assert [meta.id for meta in manager.list()] == [session.session_id]

    def test_close_records_clean_end(self, tmp_path: Path) -> None:
        manager = SessionManager(str(tmp_path))
        session = manager.create()
        session_id = session.session_id
        assert session.meta.ended_at is None

        session.close()

        meta = SessionMeta.load(manager._sessions_dir / f"{session_id}.meta")
        assert meta is not None
        assert meta.ended_at is not None
        assert meta.ended_at >= meta.last_active

    def test_metadata_without_end_time_loads_as_not_ended(self, tmp_path: Path) -> None:
        path = tmp_path / "old.meta"
        path.write_text(
            json.dumps(
                {
                    "id": "old",
                    "created_at": "2026-01-01T00:00:00+00:00",
                    "last_active": "2026-01-01T00:00:00+00:00",
                }
            ),
            encoding="utf-8",
        )

        meta = SessionMeta.load(path)

        assert meta is not None
        assert meta.ended_at is None
