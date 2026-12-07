"""MemoryRead and MemoryNote: the model's only access to long-term memory."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

from birdcode.memory.store import PROJECT_SCOPE, USER_SCOPE, MemoryStore
from birdcode.permissions import (
    DangerousCommandDetector,
    PathSandbox,
    PermissionChecker,
    PermissionMode,
    RuleEngine,
)
from birdcode.tools.memory_note import MemoryNote, MemoryNoteParams
from birdcode.tools.memory_read import MemoryRead, MemoryReadParams


@pytest.fixture
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> MemoryStore:
    home = tmp_path / "home"
    project = tmp_path / "project"
    home.mkdir()
    project.mkdir()
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    store = MemoryStore(project)
    store.write_consolidated(
        USER_SCOPE,
        "## 偏好\n- 回答用中文\n- 提交前先跑测试",
        "- 回答用中文",
    )
    store.write_consolidated(
        PROJECT_SCOPE,
        "## 命令\n- 测试用 make test\n- 部署用 make deploy",
        "- 测试用 make test",
    )
    return store


@pytest.mark.asyncio
async def test_read_returns_the_requested_file(store: MemoryStore) -> None:
    result = await MemoryRead(store).execute(
        MemoryReadParams(action="read", scope="project", file="MEMORY.md")
    )

    assert not result.is_error
    assert "make deploy" in result.output
    assert "回答用中文" not in result.output


@pytest.mark.asyncio
async def test_search_spans_both_scopes_case_insensitively(store: MemoryStore) -> None:
    result = await MemoryRead(store).execute(
        MemoryReadParams(action="search", query="MAKE")
    )

    assert not result.is_error
    assert "project/MEMORY.md" in result.output
    assert "make test" in result.output
    assert "回答用中文" not in result.output


@pytest.mark.asyncio
async def test_search_matches_any_keyword_and_ranks_lines_by_matches(store: MemoryStore) -> None:
    # The model searches with several keywords; a line need not contain the
    # whole query, and the best-matching lines come first.
    result = await MemoryRead(store).execute(
        MemoryReadParams(action="search", scope="project", query="部署 deploy docker")
    )

    lines = result.output.splitlines()
    assert "部署用 make deploy" in lines[0]
    assert not any("make test" in line for line in lines)

    result = await MemoryRead(store).execute(
        MemoryReadParams(action="search", scope="all", query="测试 中文")
    )
    assert "测试用 make test" in result.output
    assert "回答用中文" in result.output


@pytest.mark.asyncio
async def test_search_skips_the_summary_already_in_the_prompt(store: MemoryStore) -> None:
    result = await MemoryRead(store).execute(
        MemoryReadParams(action="search", query="make test")
    )

    assert "memory_summary.md" not in result.output
    assert "project/MEMORY.md" in result.output


@pytest.mark.asyncio
async def test_search_requires_a_query(store: MemoryStore) -> None:
    result = await MemoryRead(store).execute(MemoryReadParams(action="search"))

    assert result.is_error


def test_read_cannot_name_other_files() -> None:
    with pytest.raises(ValueError):
        MemoryReadParams(action="read", scope="user", file="../../.ssh/id_rsa")  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_read_refuses_a_symlinked_file(store: MemoryStore, tmp_path: Path) -> None:
    secret = tmp_path / "secret.txt"
    secret.write_text("不应被读到", encoding="utf-8")
    handbook = store.paths(PROJECT_SCOPE).handbook
    handbook.unlink()
    handbook.symlink_to(secret)

    result = await MemoryRead(store).execute(
        MemoryReadParams(action="read", scope="project", file="MEMORY.md")
    )

    assert "不应被读到" not in result.output


@pytest.mark.asyncio
async def test_note_is_queued_for_the_next_consolidation(store: MemoryStore) -> None:
    result = await MemoryNote(store).execute(
        MemoryNoteParams(scope="project", type="knowledge", content="CI 只在 main 分支运行")
    )

    assert not result.is_error
    pending = store.list_pending(PROJECT_SCOPE)
    assert len(pending) == 1
    payload = json.loads(pending[0].read_text(encoding="utf-8"))
    assert payload["source"]["kind"] == "note"
    assert payload["items"][0]["content"] == "CI 只在 main 分支运行"
    # The current prompt snapshot is not changed by a note.
    assert "CI 只在 main 分支运行" not in store.load_prompt()


@pytest.mark.asyncio
async def test_note_redacts_secrets(store: MemoryStore) -> None:
    await MemoryNote(store).execute(
        MemoryNoteParams(
            scope="project",
            type="reference",
            content="测试 token 是 ghp_" "syntheticMemoryNoteToken000000000000",
        )
    )

    text = store.list_pending(PROJECT_SCOPE)[0].read_text(encoding="utf-8")
    assert "ghp_" "syntheticMemoryNoteToken000000000000" not in text
    assert "[REDACTED]" in text


def test_user_notes_are_limited_to_preferences_and_feedback() -> None:
    with pytest.raises(ValueError):
        MemoryNoteParams(scope="user", type="knowledge", content="项目事实不该进用户记忆")


@pytest.mark.asyncio
@pytest.mark.parametrize("scope", ["user", "project"])
async def test_note_can_queue_a_forget_request(store: MemoryStore, scope: str) -> None:
    await MemoryNote(store).execute(
        MemoryNoteParams(scope=scope, type="forget", content="忘掉部署用 make deploy 这条")
    )

    payload = json.loads(store.list_pending(scope)[0].read_text(encoding="utf-8"))
    assert payload["items"][0]["type"] == "forget"


def test_session_names_cannot_escape_the_summary_directory() -> None:
    for bad in ("../state", "a/b", ".hidden", ""):
        with pytest.raises(ValueError):
            MemoryReadParams(action="read", session=bad)


@pytest.mark.asyncio
async def test_missing_session_summary_is_reported(store: MemoryStore) -> None:
    result = await MemoryRead(store).execute(MemoryReadParams(action="read", session="session_none"))

    assert "没有" in result.output


def _checker(mode: PermissionMode) -> PermissionChecker:
    return PermissionChecker(
        detector=DangerousCommandDetector(),
        sandbox=PathSandbox(tempfile.mkdtemp()),
        rule_engine=RuleEngine(),
        mode=mode,
    )


@pytest.mark.parametrize(
    ("mode", "effect"),
    [
        (PermissionMode.DEFAULT, "ask"),
        (PermissionMode.ACCEPT_EDITS, "ask"),
        (PermissionMode.PLAN, "deny"),
        (PermissionMode.BYPASS, "allow"),
    ],
)
def test_note_goes_through_the_permission_checker(
    store: MemoryStore, mode: PermissionMode, effect: str
) -> None:
    decision = _checker(mode).check(
        MemoryNote(store),
        {"scope": "project", "type": "knowledge", "content": "x"},
    )

    assert decision.effect == effect


@pytest.mark.parametrize("mode", [PermissionMode.DEFAULT, PermissionMode.PLAN])
def test_read_is_allowed_as_a_read_tool(store: MemoryStore, mode: PermissionMode) -> None:
    decision = _checker(mode).check(
        MemoryRead(store), {"action": "search", "query": "make"}
    )

    assert decision.effect == "allow"
