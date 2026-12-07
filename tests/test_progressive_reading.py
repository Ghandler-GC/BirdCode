"""ReadFile and Grep return a bounded amount and say where to continue."""

from __future__ import annotations

from pathlib import Path

import pytest

from birdcode.context.manager import (
    PERSISTED_TAG,
    SINGLE_RESULT_CHAR_LIMIT,
    apply_tool_result_budget,
    create_replacement_state,
)
from birdcode.conversation import ConversationManager, Message, ToolResultBlock, ToolUseBlock
from birdcode.tools.grep import Grep
from birdcode.tools.grep import Params as GrepParams
from birdcode.tools.read_file import MAX_LINE_CHARS, MAX_READ_CHARS, ReadFile
from birdcode.tools.read_file import Params as ReadParams


async def _read(path: Path, **kwargs) -> str:
    result = await ReadFile().execute(ReadParams(file_path=str(path), **kwargs))
    assert not result.is_error, result.output
    return result.output


def _budgeted(content: str, session_dir: Path) -> str:
    conversation = ConversationManager()
    conversation.history.append(
        Message(role="assistant", content="", tool_uses=[ToolUseBlock("r1", "ReadFile", {})])
    )
    conversation.history.append(
        Message(role="user", content="", tool_results=[ToolResultBlock("r1", content)])
    )
    budgeted, _ = apply_tool_result_budget(
        conversation, session_dir, create_replacement_state()
    )
    return budgeted.history[-1].tool_results[0].content


# ── ReadFile ────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_reading_a_large_file_is_never_spilled_to_disk(tmp_path: Path) -> None:
    # A default read of 2000 longish lines used to exceed the spill limit, and
    # reading the spilled file back with the same defaults spilled it again.
    big = tmp_path / "big.py"
    big.write_text("".join(f"value_{i} = '{'x' * 60}'\n" for i in range(2000)))

    output = await _read(big)

    assert len(output) <= SINGLE_RESULT_CHAR_LIMIT
    assert not _budgeted(output, tmp_path / "session").startswith(PERSISTED_TAG)
    last_shown = int(output.split("[Showing lines 1-", 1)[1].split(" ", 1)[0])
    assert last_shown < 2000
    assert f"of 2000. Use offset={last_shown} to read more." in output


@pytest.mark.asyncio
async def test_reading_a_spilled_result_back_is_not_spilled_again(tmp_path: Path) -> None:
    # A large command output is spilled; the model then reads the file back
    # with ReadFile's defaults, which must fit in the conversation this time.
    session = tmp_path / "session"
    preview = _budgeted("".join(f"{i}: {'x' * 70}\n" for i in range(3000)), session)
    assert preview.startswith(PERSISTED_TAG)
    spilled = Path(preview.split("完整内容已保存到：\n", 1)[1].split("\n", 1)[0])

    reread = await _read(spilled)

    assert not _budgeted(reread, session).startswith(PERSISTED_TAG)
    assert "Use offset=" in reread


@pytest.mark.asyncio
async def test_a_partial_read_says_which_lines_and_how_to_continue(tmp_path: Path) -> None:
    path = tmp_path / "a.txt"
    path.write_text("".join(f"line {i}\n" for i in range(1, 11)))

    output = await _read(path, offset=2, limit=3)

    assert output.splitlines()[:3] == ["3\tline 3", "4\tline 4", "5\tline 5"]
    assert output.endswith("[Showing lines 3-5 of 10. Use offset=5 to read more.]")


@pytest.mark.asyncio
async def test_a_complete_read_has_no_note(tmp_path: Path) -> None:
    path = tmp_path / "a.txt"
    path.write_text("one\ntwo\n")

    assert await _read(path) == "1\tone\n2\ttwo"


@pytest.mark.asyncio
async def test_reading_the_end_of_a_file_says_it_is_the_end(tmp_path: Path) -> None:
    path = tmp_path / "a.txt"
    path.write_text("".join(f"line {i}\n" for i in range(1, 11)))

    assert (await _read(path, offset=8)).endswith("[Showing lines 9-10 of 10 (end of file).]")
    assert await _read(path, offset=10) == "[The file has 10 lines; offset=10 is past the end.]"


@pytest.mark.asyncio
async def test_overlong_lines_are_cut_and_marked(tmp_path: Path) -> None:
    path = tmp_path / "min.js"
    path.write_text("short\n" + "y" * (MAX_LINE_CHARS + 500) + "\n")

    first, second = (await _read(path)).splitlines()[:2]

    assert first == "1\tshort"
    assert second.startswith("2\t" + "y" * MAX_LINE_CHARS)
    assert second.endswith("[line truncated, 500 more characters]")


def test_read_limit_stays_below_the_spill_limit() -> None:
    assert MAX_READ_CHARS < SINGLE_RESULT_CHAR_LIMIT


@pytest.mark.parametrize("arguments", [{"offset": -1}, {"limit": 0}])
def test_negative_offset_and_empty_limit_are_rejected(arguments: dict) -> None:
    with pytest.raises(ValueError):
        ReadParams(file_path="a.txt", **arguments)


# ── Grep ────────────────────────────────────────────────────────────────


@pytest.fixture
def tree(tmp_path: Path) -> Path:
    (tmp_path / "auth.py").write_text(
        "import db\n\ndef login(user):\n    return db.check(user)\n\ndef logout():\n    login_count = 0\n"
    )
    (tmp_path / "views.py").write_text("from auth import login\n\nlogin(request.user)\n")
    (tmp_path / "readme.md").write_text("nothing here\n")
    return tmp_path


async def _grep(path: Path, **kwargs) -> str:
    result = await Grep().execute(GrepParams(path=str(path), **kwargs))
    assert not result.is_error, result.output
    return result.output


@pytest.mark.asyncio
async def test_grep_lists_matching_files_by_default(tree: Path) -> None:
    assert await _grep(tree, pattern="login") == "auth.py\nviews.py"


@pytest.mark.asyncio
async def test_grep_content_mode_returns_matching_lines(tree: Path) -> None:
    output = await _grep(tree, pattern="def login", output_mode="content")

    assert output == "auth.py:3:def login(user):"


@pytest.mark.asyncio
async def test_grep_content_mode_can_show_surrounding_lines(tree: Path) -> None:
    output = await _grep(tree, pattern="def l", output_mode="content", context=1)

    # Overlapping windows merge; context lines use '-' like ripgrep.
    assert output.splitlines() == [
        "auth.py-2-",
        "auth.py:3:def login(user):",
        "auth.py-4-    return db.check(user)",
        "auth.py-5-",
        "auth.py:6:def logout():",
        "auth.py-7-    login_count = 0",
    ]


@pytest.mark.asyncio
async def test_grep_separates_distant_context_groups(tree: Path) -> None:
    output = await _grep(tree, pattern="^import|login_count", output_mode="content", context=1)

    assert "--" in output.splitlines()


@pytest.mark.asyncio
async def test_grep_count_mode(tree: Path) -> None:
    assert await _grep(tree, pattern="login", output_mode="count") == (
        "auth.py:2\nviews.py:2\n[4 matching lines in 2 files]"
    )


@pytest.mark.asyncio
async def test_grep_says_how_many_more_results_there_are(tmp_path: Path) -> None:
    for index in range(30):
        (tmp_path / f"m{index:02}.py").write_text("needle\nneedle\n")

    files = await _grep(tmp_path, pattern="needle", head_limit=10)
    lines = await _grep(tmp_path, pattern="needle", output_mode="content", head_limit=5)

    assert files.splitlines()[:10] == [f"m{index:02}.py" for index in range(10)]
    assert files.splitlines()[-1] == (
        "[20 more files not shown. Narrow the pattern, path or include, or raise head_limit.]"
    )
    assert len(lines.splitlines()) == 6
    assert lines.splitlines()[-1] == (
        "[55 more matching lines not shown. Narrow the pattern, path or include, "
        "or raise head_limit.]"
    )


@pytest.mark.asyncio
async def test_grep_cuts_overlong_matching_lines(tmp_path: Path) -> None:
    (tmp_path / "min.js").write_text("needle" + "z" * 5000 + "\n")

    output = await _grep(tmp_path, pattern="needle", output_mode="content")

    assert len(output) < 1000
    assert output.startswith("min.js:1:needle")
    assert "more characters]" in output


@pytest.mark.asyncio
async def test_grep_no_match_message_is_unchanged(tree: Path) -> None:
    assert (await _grep(tree, pattern="nomatch_xyz")).startswith("No matches found.")


@pytest.mark.parametrize(
    "arguments", [{"output_mode": "lines"}, {"context": -1}, {"context": 11}, {"head_limit": 0}]
)
def test_grep_rejects_invalid_options(arguments: dict) -> None:
    with pytest.raises(ValueError):
        GrepParams(pattern="x", **arguments)


@pytest.mark.asyncio
async def test_grep_output_stays_below_the_spill_limit(tmp_path: Path) -> None:
    # head_limit counts matching lines; context lines and long lines could
    # still add up to a result that would be spilled.
    from birdcode.tools.grep import MAX_OUTPUT_CHARS

    for index in range(20):
        (tmp_path / f"f{index:02}.py").write_text(
            "".join(("needle " if row % 21 == 10 else "") + "w" * 400 + "\n" for row in range(2100))
        )

    output = await _grep(
        tmp_path, pattern="needle", output_mode="content", context=10, head_limit=1000
    )

    assert MAX_OUTPUT_CHARS < SINGLE_RESULT_CHAR_LIMIT
    assert len(output) <= MAX_OUTPUT_CHARS + 200
    shown = sum(1 for line in output.splitlines() if ":" in line.split("-", 1)[0] and "needle" in line)
    assert output.splitlines()[-1] == (
        f"[Output limit reached; {2000 - shown} more matching lines not shown. "
        "Narrow the pattern, path or include.]"
    )


# ── Glob ────────────────────────────────────────────────────────────────


async def _glob(path: Path, **kwargs) -> str:
    from birdcode.tools.glob import Glob
    from birdcode.tools.glob import Params as GlobParams

    result = await Glob().execute(GlobParams(path=str(path), **kwargs))
    assert not result.is_error, result.output
    return result.output


@pytest.mark.asyncio
async def test_glob_says_how_many_more_files_there_are(tmp_path: Path) -> None:
    for index in range(300):
        (tmp_path / f"m{index:03}.py").write_text("")

    lines = (await _glob(tmp_path, pattern="*.py")).splitlines()

    assert lines[:100] == [f"m{index:03}.py" for index in range(100)]
    assert lines[100:] == [
        "[200 more files not shown. Narrow the pattern or path, or raise head_limit.]"
    ]
    assert len((await _glob(tmp_path, pattern="*.py", head_limit=300)).splitlines()) == 300


@pytest.mark.asyncio
async def test_glob_output_stays_below_the_spill_limit(tmp_path: Path) -> None:
    from birdcode.tools.file_search import MAX_OUTPUT_CHARS

    for index in range(1000):
        (tmp_path / f"{'n' * 150}{index:04}.py").write_text("")

    output = await _glob(tmp_path, pattern="*.py", head_limit=1000)

    shown = len(output.splitlines()) - 1
    assert len(output) <= MAX_OUTPUT_CHARS + 200
    assert output.splitlines()[-1] == (
        f"[Output limit reached; {1000 - shown} more files not shown. Narrow the pattern or path.]"
    )


@pytest.mark.parametrize("arguments", [{"head_limit": 0}, {"head_limit": 1001}])
def test_glob_rejects_invalid_limits(arguments: dict) -> None:
    from birdcode.tools.glob import Params as GlobParams

    with pytest.raises(ValueError):
        GlobParams(pattern="*", **arguments)
