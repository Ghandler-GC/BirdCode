"""Glob and Grep walk the tree once and skip what Git ignores."""

from __future__ import annotations

from pathlib import Path

import pytest

from birdcode.tools.glob import Glob
from birdcode.tools.glob import Params as GlobParams
from birdcode.tools.grep import Grep
from birdcode.tools.grep import Params as GrepParams


def _write(root: Path, relative: str, text: str = "needle\n") -> None:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    (tmp_path / ".git" / "info").mkdir(parents=True)
    (tmp_path / ".git" / "info" / "exclude").write_text("local-only/\n", encoding="utf-8")
    _write(tmp_path, ".gitignore", "vendor/\n*.log\n!keep.log\n/build\n")
    _write(tmp_path, "src/app.py")
    _write(tmp_path, "src/.gitignore", "generated.py\n")
    _write(tmp_path, "src/generated.py")
    _write(tmp_path, "src/build/kept.py")  # "/build" is anchored to the root
    _write(tmp_path, "vendor/lib/big.py")
    _write(tmp_path, "build/out.py")
    _write(tmp_path, "local-only/note.py")
    _write(tmp_path, "debug.log")
    _write(tmp_path, "keep.log")
    _write(tmp_path, ".github/workflow.py")  # hidden but not ignored
    return tmp_path


async def _glob(pattern: str, path: Path) -> list[str]:
    result = await Glob().execute(GlobParams(pattern=pattern, path=str(path)))
    assert not result.is_error, result.output
    return result.output.splitlines()


async def _grep(path: Path, include: str = "") -> list[str]:
    result = await Grep().execute(GrepParams(pattern="needle", path=str(path), include=include))
    assert not result.is_error, result.output
    return [line.split(":", 1)[0] for line in result.output.splitlines()]


@pytest.mark.asyncio
async def test_glob_skips_gitignored_files_and_directories(repo: Path) -> None:
    assert await _glob("**/*.py", repo) == [
        ".github/workflow.py",
        "src/app.py",
        "src/build/kept.py",
    ]
    assert await _glob("*.log", repo) == ["keep.log"]


@pytest.mark.asyncio
async def test_grep_skips_gitignored_files_and_directories(repo: Path) -> None:
    assert await _grep(repo) == [
        ".github/workflow.py",
        "keep.log",
        "src/app.py",
        "src/build/kept.py",
    ]
    assert await _grep(repo, include="*.py") == [
        ".github/workflow.py",
        "src/app.py",
        "src/build/kept.py",
    ]


@pytest.mark.asyncio
async def test_search_from_a_subdirectory_uses_ignore_files_above_it(repo: Path) -> None:
    assert await _glob("**/*.py", repo / "src") == ["app.py", "build/kept.py"]
    assert await _grep(repo / "src") == ["app.py", "build/kept.py"]


@pytest.mark.asyncio
async def test_naming_an_ignored_directory_searches_it(repo: Path) -> None:
    assert await _glob("**/*.py", repo / "vendor") == ["lib/big.py"]
    assert await _grep(repo / "vendor") == ["lib/big.py"]


@pytest.mark.asyncio
async def test_empty_result_says_ignored_paths_were_skipped(repo: Path) -> None:
    result = await Grep().execute(GrepParams(pattern="needle", path=str(repo), include="big.py"))

    assert "No matches found" in result.output
    assert ".gitignore" in result.output


@pytest.mark.asyncio
async def test_gitignore_outside_a_repository_is_not_applied(tmp_path: Path) -> None:
    # Like git and ripgrep: ignore files only take effect inside a repository.
    _write(tmp_path, ".gitignore", "vendor/\n")
    _write(tmp_path, "vendor/lib.py")

    assert await _glob("**/*.py", tmp_path) == ["vendor/lib.py"]


@pytest.mark.asyncio
async def test_fixed_skip_directories_are_still_pruned(repo: Path) -> None:
    _write(repo, "node_modules/pkg/index.py")
    _write(repo, ".venv/lib/site.py")

    assert "node_modules/pkg/index.py" not in await _glob("**/*.py", repo)
    assert ".venv/lib/site.py" not in await _grep(repo)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("pattern", "expected"),
    [
        ("*.py", ["top.py"]),
        ("**/*.py", ["a/b/deep.py", "a/mid.py", "top.py"]),
        ("a/*.py", ["a/mid.py"]),
        ("a/**/*.py", ["a/b/deep.py", "a/mid.py"]),
        ("**/b/*.py", ["a/b/deep.py"]),
        ("t?p.py", ["top.py"]),
        ("[st]op.py", ["top.py"]),
    ],
)
async def test_glob_pattern_semantics_match_pathlib(
    tmp_path: Path, pattern: str, expected: list[str]
) -> None:
    for name in ("top.py", "a/mid.py", "a/b/deep.py"):
        _write(tmp_path, name)

    assert await _glob(pattern, tmp_path) == expected
    assert sorted(
        str(p.relative_to(tmp_path)) for p in tmp_path.glob(pattern) if p.is_file()
    ) == expected


def _git(root: Path, *args: str) -> None:
    import subprocess

    subprocess.run(
        ["git", "-c", "core.hooksPath=/dev/null", *args],
        cwd=root, check=True, capture_output=True,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("index_version", ["2", "3", "4"])
async def test_tracked_files_in_ignored_directories_are_still_searched(
    tmp_path: Path, index_version: str
) -> None:
    # Git never treats a tracked file as ignored, e.g. one force-added under
    # an ignored docs/ directory. Untracked files next to it stay ignored.
    _git(tmp_path, "init", "-q")
    _write(tmp_path, ".gitignore", "docs/\n")
    _write(tmp_path, "docs/notes/复盘.md")
    _write(tmp_path, "docs/notes/local.md")
    _write(tmp_path, "docs/draft.md")
    _write(tmp_path, "src/app.py")
    _git(tmp_path, "add", "-f", ".gitignore", "src/app.py", "docs/notes/复盘.md")
    _git(tmp_path, "update-index", "--index-version", index_version)
    if index_version == "3":
        _git(tmp_path, "update-index", "--skip-worktree", "src/app.py")  # sets an extended flag

    assert await _glob("**/*.md", tmp_path) == ["docs/notes/复盘.md"]
    assert await _grep(tmp_path) == ["docs/notes/复盘.md", "src/app.py"]


@pytest.mark.asyncio
async def test_unreadable_index_falls_back_to_ignore_files(repo: Path) -> None:
    (repo / ".git" / "index").write_bytes(b"DIRC\x00\x00\x00\x09garbage")

    assert await _glob("**/*.py", repo) == [".github/workflow.py", "src/app.py", "src/build/kept.py"]


@pytest.mark.asyncio
async def test_worktree_uses_its_own_index_and_the_shared_exclude_file(tmp_path: Path) -> None:
    main = tmp_path / "main"
    main.mkdir()
    _git(main, "init", "-q")
    _write(main, ".gitignore", "docs/\n")
    _write(main, "docs/tracked.md")
    _git(main, "add", "-f", ".gitignore", "docs/tracked.md")
    _git(main, "-c", "user.email=t@example.invalid", "-c", "user.name=t", "commit", "-qm", "init")
    (main / ".git" / "info").mkdir(exist_ok=True)
    (main / ".git" / "info" / "exclude").write_text("scratch/\n", encoding="utf-8")
    worktree = tmp_path / "wt"
    _git(main, "worktree", "add", "-q", str(worktree))
    _write(worktree, "docs/untracked.md")
    _write(worktree, "scratch/x.md")

    assert (worktree / ".git").is_file()
    assert await _glob("**/*.md", worktree) == ["docs/tracked.md"]


@pytest.mark.asyncio
async def test_birdcode_runtime_state_is_never_searched(tmp_path: Path) -> None:
    # Without a .gitignore rule for .birdcode/, the conversation transcripts
    # (which contain the search term the model just typed) and file backups
    # matched almost every search. Files the user writes there still match.
    for generated in (
        ".birdcode/sessions/s1.jsonl",
        ".birdcode/session/tool-results/r1.txt",
        ".birdcode/file-history/s1/backup.py",
        ".birdcode/history",
        ".birdcode/debug.log",
        ".birdcode/langgraph-checkpoints.sqlite",
        ".birdcode/langgraph-checkpoints.sqlite-wal",
    ):
        _write(tmp_path, generated)
    for authored in (".birdcode/rules/style.md", ".birdcode/plans/plan.md", ".birdcode/BIRDCODE.md"):
        _write(tmp_path, authored)
    _write(tmp_path, "src/app.py")

    expected = [".birdcode/BIRDCODE.md", ".birdcode/plans/plan.md", ".birdcode/rules/style.md", "src/app.py"]
    assert await _grep(tmp_path) == expected
    assert await _glob("**/*", tmp_path) == expected
    # Naming the directory is an explicit request, as for ignored directories.
    assert await _grep(tmp_path / ".birdcode" / "sessions") == ["s1.jsonl"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("pattern", "expected"),
    [
        ("**/*.{py,md}", ["a/b/deep.py", "a/mid.py", "notes.md", "top.py"]),
        ("{a,docs}/*.{py,txt}", ["a/mid.py", "docs/x.txt"]),
        ("**/*.{p{y,yi},md}", ["a/b/deep.py", "a/mid.py", "notes.md", "stub.pyi", "top.py"]),
        ("{a/b,docs}/*", ["a/b/deep.py", "docs/x.txt"]),
        # Not a brace list: kept as literal characters.
        ("{solo}.txt", ["{solo}.txt"]),
        ("{open.txt", ["{open.txt"]),
    ],
)
async def test_glob_expands_brace_lists(tmp_path: Path, pattern: str, expected: list[str]) -> None:
    for name in ("top.py", "a/mid.py", "a/b/deep.py", "notes.md", "stub.pyi", "docs/x.txt",
                 "{solo}.txt", "{open.txt"):
        _write(tmp_path, name)

    assert await _glob(pattern, tmp_path) == expected


@pytest.mark.asyncio
async def test_grep_include_accepts_brace_lists(tmp_path: Path) -> None:
    for name in ("a.py", "b.md", "c.txt"):
        _write(tmp_path, name)

    assert await _grep(tmp_path, include="*.{py,md}") == ["a.py", "b.md"]


def test_brace_expansion_is_bounded() -> None:
    from birdcode.tools.file_search import glob_regex

    with pytest.raises(ValueError, match="too many"):
        glob_regex("{a,b}" * 12)  # 4096 alternatives
