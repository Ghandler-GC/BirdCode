"""编辑和覆盖文件时保留原有换行风格，只改变实际被替换的字节。"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

import birdcode.file_access as file_access
from birdcode.filehistory import FileHistory
from birdcode.tools.edit_file import EditFile, Params as EditParams
from birdcode.tools.file_state_cache import FileStateCache
from birdcode.tools.read_file import ReadFile, Params as ReadParams
from birdcode.tools.write_file import WriteFile, Params as WriteParams


def _read(path: Path, cache: FileStateCache) -> str:
    return asyncio.run(ReadFile(file_state_cache=cache).execute(ReadParams(file_path=str(path)))).output


def _edit(path: Path, old: str, new: str, *, history: FileHistory | None = None) -> bytes:
    cache = FileStateCache()
    _read(path, cache)
    result = asyncio.run(
        EditFile(file_state_cache=cache, file_history=history).execute(
            EditParams(file_path=str(path), old_string=old, new_string=new)
        )
    )
    assert not result.is_error, result.output
    return path.read_bytes()


def _write(path: Path, content: str) -> bytes:
    cache = FileStateCache()
    if path.exists():
        _read(path, cache)
    result = asyncio.run(
        WriteFile(file_state_cache=cache).execute(WriteParams(file_path=str(path), content=content))
    )
    assert not result.is_error, result.output
    return path.read_bytes()


@pytest.mark.parametrize(
    ("original", "old", "new", "expected"),
    [
        pytest.param(
            b"line one\r\nline two\r\nline three\r\n", "one", "ONE",
            b"line ONE\r\nline two\r\nline three\r\n", id="crlf-word",
        ),
        pytest.param(
            b"keep\r\nthis\nexact\r\n", "keep", "KEEP",
            b"KEEP\r\nthis\nexact\r\n", id="mixed-untouched-lines",
        ),
        pytest.param(
            b"old mac\rline\r", "line", "LINE",
            b"old mac\rLINE\r", id="lone-cr",
        ),
        pytest.param(
            b"a\r\nb\r\nc\r\n", "a\nb", "x\ny\nz",
            b"x\r\ny\r\nz\r\nc\r\n", id="crlf-multiline-region",
        ),
        pytest.param(
            b"a\r\nb\r\n", "a", "a\nadded",
            b"a\r\nadded\r\nb\r\n", id="new-lines-follow-file-style",
        ),
        pytest.param(
            b"a\nb\r\nc\n", "b\nc", "B\nC",
            b"a\nB\r\nC\n", id="mixed-region-keeps-each-break",
        ),
        pytest.param(
            b"plain\nlf\n", "lf", "LF",
            b"plain\nLF\n", id="lf-unchanged",
        ),
    ],
)
def test_edit_changes_only_the_replaced_bytes(
    tmp_path: Path, original: bytes, old: str, new: str, expected: bytes
) -> None:
    path = tmp_path / "file.txt"
    path.write_bytes(original)

    assert _edit(path, old, new) == expected


def test_edit_uniqueness_is_checked_on_the_text_the_model_saw(tmp_path: Path) -> None:
    path = tmp_path / "file.txt"
    path.write_bytes(b"x\r\ny\nx\r\ny\n")
    cache = FileStateCache()
    _read(path, cache)

    result = asyncio.run(
        EditFile(file_state_cache=cache).execute(
            EditParams(file_path=str(path), old_string="x\ny", new_string="z")
        )
    )

    assert result.is_error
    assert "found 2 times" in result.output
    assert path.read_bytes() == b"x\r\ny\nx\r\ny\n"


@pytest.mark.parametrize(
    ("original", "expected"),
    [
        (b"old\r\nfile\r\n", b"new\r\ncontent\r\n"),
        (b"old\nfile\n", b"new\ncontent\n"),
        (b"old\rfile\r", b"new\rcontent\r"),
    ],
    ids=["crlf", "lf", "cr"],
)
def test_overwrite_keeps_the_existing_file_style(
    tmp_path: Path, original: bytes, expected: bytes
) -> None:
    path = tmp_path / "file.txt"
    path.write_bytes(original)

    assert _write(path, "new\ncontent\n") == expected


def test_windows_default_applies_only_to_new_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Simulate the Windows platform default without changing other OS calls."""
    monkeypatch.setattr(file_access, "_PLATFORM_NEWLINE", "\r\n")
    existing = tmp_path / "lf.txt"
    existing.write_bytes(b"a\nb\n")

    assert _edit(existing, "a", "A") == b"A\nb\n"
    assert _write(existing, "x\ny\n") == b"x\ny\n"
    assert _write(tmp_path / "new.txt", "x\ny\n") == b"x\r\ny\r\n"


def test_history_rewind_accepts_a_preserved_crlf_edit(tmp_path: Path) -> None:
    path = tmp_path / "history.txt"
    original = b"one\r\ntwo\r\n"
    path.write_bytes(original)
    history = FileHistory(str(tmp_path), "line-endings")
    history.begin_request(0, "edit")

    assert _edit(path, "two", "TWO", history=history) == b"one\r\nTWO\r\n"
    history.make_snapshot(1, "edit")
    history.rewind(0)

    assert path.read_bytes() == original
