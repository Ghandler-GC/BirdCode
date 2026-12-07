from __future__ import annotations

import time

import pytest

from birdcode.context.manager import (
    RECOVERY_FILE_LIMIT,
    RECOVERY_SKILLS_BUDGET,
    RECOVERY_TOKENS_PER_FILE,
    RECOVERY_TOKENS_PER_SKILL,
    RecoveryState,
    _RECOVERY_CHARS_PER_TOKEN,
    build_recovery_attachment,
)

def test_recovery_attachment_empty_when_nothing_recorded():
    assert build_recovery_attachment(None, None) == ""
    assert build_recovery_attachment(RecoveryState(), None) == ""

def test_recovery_attachment_emits_all_sections():
    state = RecoveryState()
    state.record_file_read("/tmp/a.py", "print('hi')\n")
    state.record_skill_invocation("planner", "step 1\nstep 2\n")
    schemas = [
        {"name": "ReadFile", "description": "Read a file and return contents.\nWith line numbers."},
        {"name": "Bash", "description": ""},
    ]
    out = build_recovery_attachment(state, schemas)
    assert "/tmp/a.py" in out
    assert "planner" in out
    assert "- ReadFile — Read a file and return contents." in out
    assert "- Bash" in out
    assert "提示" in out  # 结尾提示部分的标题

def test_recovery_file_limit_and_order():
    state = RecoveryState()
    # 记录 7 个时间分散的文件；只有最新的 5 个应当出现。
    for i in range(7):
        state.record_file_read(f"/f{i}", "x")
        # 强制设置时间戳，使顺序确定
        rec = state._files[f"/f{i}"]
        rec.timestamp = 1000.0 + i

    files = state.snapshot_files(RECOVERY_FILE_LIMIT)
    assert len(files) == 5
    assert files[0].path == "/f6"  # 最新的排在最前
    assert files[-1].path == "/f2"

def test_recovery_truncates_per_file():
    huge = "x" * int(RECOVERY_TOKENS_PER_FILE * _RECOVERY_CHARS_PER_TOKEN * 3)
    state = RecoveryState()
    state.record_file_read("/big", huge)
    out = build_recovery_attachment(state, None)
    assert "内容已截断" in out

def test_recovery_skills_budget():
    state = RecoveryState()
    body = "y" * int(RECOVERY_TOKENS_PER_SKILL * _RECOVERY_CHARS_PER_TOKEN)
    for i in range(6):
        name = f"skill-{i}"
        state.record_skill_invocation(name, body)
        rec = state._skills[name]
        rec.timestamp = 1000.0 + i

    out = build_recovery_attachment(state, None)
    emitted = out.count("### skill-")
    # 25K / 每个 skill 5K ⇒ 最多 5 个
    assert 1 <= emitted <= 5


def test_recovery_attachment_includes_current_todos():
    state = RecoveryState()
    state.record_todos([
        {"content": "写失败测试", "status": "completed"},
        {"content": "修改压缩实现", "status": "in_progress"},
        {"content": "跑回归", "status": "pending"},
    ])

    out = build_recovery_attachment(state, None)

    assert "## 当前待办" in out
    assert "[x] 写失败测试" in out
    assert "[>] 修改压缩实现" in out
    assert "[ ] 跑回归" in out


def test_recovery_ignores_malformed_todos():
    state = RecoveryState()
    state.record_todos([{"content": "ok", "status": "pending"}, {"status": "pending"}, "bad"])

    assert state.snapshot_todos() == [{"content": "ok", "status": "pending"}]


def test_recovery_file_records_are_capped():
    state = RecoveryState()
    for i in range(RECOVERY_FILE_LIMIT + 3):
        state.record_file_read(f"/f{i}", "x")
    # 重新读取会把文件移到最新位置，而不是被淘汰。
    state.record_file_read("/f3", "fresh")

    paths = {record.path for record in state.snapshot_files(0)}
    assert len(paths) == RECOVERY_FILE_LIMIT
    assert "/f3" in paths
    assert "/f0" not in paths


def test_recovery_state_round_trips_through_disk(tmp_path):
    state = RecoveryState()
    state.record_file_read("/a.py", "print('a')\n")
    state.record_skill_invocation("planner", "step 1")
    state.record_todos([{"content": "继续", "status": "in_progress"}])
    path = tmp_path / "recovery_state.json"

    state.save(path)
    loaded = RecoveryState.load(path)

    assert [(r.path, r.content) for r in loaded.snapshot_files(0)] == [("/a.py", "print('a')\n")]
    assert [(r.name, r.body) for r in loaded.snapshot_skills()] == [("planner", "step 1")]
    assert loaded.snapshot_todos() == [{"content": "继续", "status": "in_progress"}]
    assert not loaded.dirty


def test_recovery_state_load_tolerates_missing_and_corrupt_files(tmp_path):
    missing = RecoveryState.load(tmp_path / "missing.json")
    corrupt_path = tmp_path / "corrupt.json"
    corrupt_path.write_text("{not json", encoding="utf-8")
    corrupt = RecoveryState.load(corrupt_path)

    for state in (missing, corrupt):
        assert state.snapshot_files(0) == []
        assert state.snapshot_todos() == []


def test_recovery_state_save_only_marks_clean_after_write(tmp_path):
    state = RecoveryState()
    assert not state.dirty
    state.record_todos([{"content": "a", "status": "pending"}])
    assert state.dirty

    state.save(tmp_path / "recovery_state.json")

    assert not state.dirty
