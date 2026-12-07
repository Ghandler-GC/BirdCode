"""One directory walk for Glob and Grep that skips what Git ignores.

Ignored and fixed skip directories (``SKIP_DIRS``) are pruned before they are
entered, so a large ``.venv`` or vendored tree costs nothing. Like git and
ripgrep, ``.gitignore`` files only apply inside a repository: every
``.gitignore`` from the repository root down to the searched directory, the
nested ones met during the walk, and ``.git/info/exclude``. Naming an ignored
directory as the search path searches it, since that is an explicit request.

As in git, a tracked file is never ignored (for example one force-added under
an ignored ``docs/``). Tracked paths come from ``.git/index``, parsed here
rather than by running ``git``: git may execute commands named in the
repository's own config (``core.fsmonitor``), which an untrusted repository
controls. An index that cannot be parsed leaves only the ignore files.

BirdCode's own runtime state under any ``.birdcode/`` directory (transcripts,
tool outputs, file backups, logs, checkpoints) is always skipped: transcripts
contain the very term being searched for. Files the user writes there, such as
rules, hooks and plans, are still searched.
"""

from __future__ import annotations

import os
import re
import struct
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Iterator

import pathspec

from birdcode.tools.base import SKIP_DIRS


_BIRDCODE_DIR = ".birdcode"
_BIRDCODE_STATE_DIRS = frozenset({"file-history", "sessions", "session", "traces"})
_BIRDCODE_STATE_FILES = frozenset({"history", "debug.log"})
_BIRDCODE_STATE_PREFIXES = ("langgraph-checkpoints.sqlite",)


def _is_birdcode_state(directory: Path, name: str, is_dir: bool) -> bool:
    if directory.name != _BIRDCODE_DIR:
        return False
    if is_dir:
        return name in _BIRDCODE_STATE_DIRS
    return name in _BIRDCODE_STATE_FILES or name.startswith(_BIRDCODE_STATE_PREFIXES)


@dataclass
class _Ignores:
    root: Path
    # (directory relative to root, spec); deeper directories come later.
    specs: list[tuple[str, pathspec.GitIgnoreSpec]] = field(default_factory=list)
    exclude: pathspec.GitIgnoreSpec | None = None
    tracked: frozenset[str] = frozenset()
    tracked_dirs: frozenset[str] = frozenset()

    def load(self, directory: Path) -> None:
        spec = _read_spec(directory / ".gitignore")
        if spec is not None:
            relative = directory.relative_to(self.root).as_posix()
            self.specs.append(("" if relative == "." else relative, spec))

    def ignored(self, relative: str, is_dir: bool) -> bool:
        """Git precedence: the deepest .gitignore wins, info/exclude is last."""
        for directory, spec in reversed(self.specs):
            if directory and not relative.startswith(directory + "/"):
                continue
            inner = relative[len(directory) + 1:] if directory else relative
            result = spec.check_file(inner + "/" if is_dir else inner)
            if result.include is not None:
                return result.include
        if self.exclude is not None:
            result = self.exclude.check_file(relative + "/" if is_dir else relative)
            if result.include is not None:
                return result.include
        return False


def _read_spec(path: Path) -> pathspec.GitIgnoreSpec | None:
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return None
    return pathspec.GitIgnoreSpec.from_lines(lines) if lines else None


def _repository_root(start: Path) -> Path | None:
    for directory in (start, *start.parents):
        if (directory / ".git").exists():
            return directory
    return None


def _ignores_for(base: Path) -> _Ignores | None:
    root = _repository_root(base)
    if root is None:
        return None
    git_dir, common_dir = _git_dirs(root / ".git")
    tracked = _tracked_paths(git_dir / "index")
    ignores = _Ignores(
        root,
        exclude=_read_spec(common_dir / "info" / "exclude"),
        tracked=tracked,
        tracked_dirs=frozenset(
            parent for path in tracked for parent in _parents(path)
        ),
    )
    ancestors = [base, *base.parents]
    chain = list(reversed(ancestors[: ancestors.index(root) + 1]))
    for index, directory in enumerate(chain):
        if index and ignores.ignored(directory.relative_to(root).as_posix(), True):
            return None  # the caller named an ignored directory explicitly
        ignores.load(directory)
    return ignores


def _git_dirs(dot_git: Path) -> tuple[Path, Path]:
    """The git directory and the common directory a worktree shares."""
    if not dot_git.is_file():
        return dot_git, dot_git
    try:
        line = dot_git.read_text(encoding="utf-8").strip()
    except OSError:
        return dot_git, dot_git
    if not line.startswith("gitdir:"):
        return dot_git, dot_git
    git_dir = (dot_git.parent / line[len("gitdir:"):].strip()).resolve(strict=False)
    try:
        common = (git_dir / (git_dir / "commondir").read_text(encoding="utf-8").strip())
    except OSError:
        return git_dir, git_dir
    return git_dir, common.resolve(strict=False)


def _parents(path: str) -> Iterator[str]:
    index = path.find("/")
    while index >= 0:
        yield path[:index]
        index = path.find("/", index + 1)


def _tracked_paths(index_file: Path) -> frozenset[str]:
    try:
        stat = index_file.stat()
    except OSError:
        return frozenset()
    return _tracked_paths_cached(str(index_file), stat.st_mtime_ns, stat.st_size)


@lru_cache(maxsize=8)
def _tracked_paths_cached(index_file: str, _mtime_ns: int, _size: int) -> frozenset[str]:
    try:
        data = Path(index_file).read_bytes()
    except OSError:
        return frozenset()
    for hash_size in (20, 32):  # SHA-1 and SHA-256 repositories
        try:
            return frozenset(_parse_index(data, hash_size))
        except (ValueError, struct.error, UnicodeDecodeError, IndexError):
            continue
    return frozenset()


def _parse_index(data: bytes, hash_size: int) -> list[str]:
    """Paths of a git index, versions 2-4 (see git's index-format.txt)."""
    if data[:4] != b"DIRC":
        raise ValueError("not a git index")
    version, count = struct.unpack(">II", data[4:12])
    if version not in (2, 3, 4):
        raise ValueError("unsupported index version")
    offset = 12
    fixed = 40 + hash_size  # ten 32-bit stat fields and the object id
    previous = b""
    paths: list[str] = []
    for _ in range(count):
        start = offset
        (flags,) = struct.unpack(">H", data[offset + fixed: offset + fixed + 2])
        offset += fixed + 2
        if flags & 0x4000:
            if version < 3:
                raise ValueError("extended flag in a version 2 index")
            offset += 2
        if version == 4:
            strip, offset = _varint(data, offset)
            end = data.index(b"\0", offset)
            if strip > len(previous):
                raise ValueError("invalid path compression")
            name = previous[: len(previous) - strip] + data[offset:end]
            offset = end + 1
        else:
            end = data.index(b"\0", offset)
            name = data[offset:end]
            # Entries are NUL-padded to a multiple of eight bytes.
            offset = start + ((end - start) // 8 + 1) * 8
        if offset > len(data):
            raise ValueError("truncated index")
        previous = name
        paths.append(name.decode("utf-8"))
    return paths


def _varint(data: bytes, offset: int) -> tuple[int, int]:
    byte = data[offset]
    offset += 1
    value = byte & 0x7F
    while byte & 0x80:
        byte = data[offset]
        offset += 1
        value = ((value + 1) << 7) | (byte & 0x7F)
    return value, offset


@dataclass
class WalkStats:
    ignored: int = 0


def walk_files(base: Path, stats: WalkStats | None = None) -> Iterator[tuple[Path, str]]:
    """Yield ``(path, path relative to base in posix form)`` in sorted order."""
    ignores = _ignores_for(base)
    # Directories entered only because they hold tracked files; everything
    # untracked below them is ignored, as git does not look inside.
    inside_ignored: set[str] = set()
    for current, dirnames, filenames in os.walk(base):
        directory = Path(current)
        if ignores is not None and directory != base:
            ignores.load(directory)
        prefix = directory.relative_to(base).as_posix()
        prefix = "" if prefix == "." else prefix + "/"
        root_prefix = (
            directory.relative_to(ignores.root).as_posix() if ignores is not None else ""
        )
        here = root_prefix
        root_prefix = "" if root_prefix == "." else root_prefix + "/"
        parent_ignored = here in inside_ignored

        kept_dirs = []
        for name in sorted(dirnames):
            if name in SKIP_DIRS or _is_birdcode_state(directory, name, True):
                continue
            relative = root_prefix + name
            if ignores is not None and (parent_ignored or ignores.ignored(relative, True)):
                if relative not in ignores.tracked_dirs:
                    if stats is not None:
                        stats.ignored += 1
                    continue
                inside_ignored.add(relative)
            kept_dirs.append(name)
        dirnames[:] = kept_dirs

        for name in sorted(filenames):
            if _is_birdcode_state(directory, name, False):
                continue
            relative = root_prefix + name
            if (
                ignores is not None
                and relative not in ignores.tracked
                and (parent_ignored or ignores.ignored(relative, False))
            ):
                if stats is not None:
                    stats.ignored += 1
                continue
            yield directory / name, prefix + name


MAX_BRACE_ALTERNATIVES = 256


@lru_cache(maxsize=256)
def glob_regex(pattern: str) -> re.Pattern[str]:
    """Translate a glob (``*``, ``?``, ``[...]``, ``**``, ``{a,b}``) to a regex."""
    alternatives = _expand_braces(pattern, [0])
    body = "|".join(f"(?:{_translate(item)})" for item in dict.fromkeys(alternatives))
    return re.compile(f"(?:{body})\\Z", re.DOTALL)


def _expand_braces(pattern: str, count: list[int]) -> list[str]:
    """Shell-style brace lists; ``{x}`` without a comma or an unclosed ``{`` stays literal."""
    index = 0
    while index < len(pattern):
        char = pattern[index]
        if char == "[":
            close = pattern.find("]", index + 2)
            index = close + 1 if close > 0 else index + 1
            continue
        if char == "{":
            depth, commas, end = 0, [], index
            while end < len(pattern):
                if pattern[end] == "{":
                    depth += 1
                elif pattern[end] == "}":
                    depth -= 1
                    if depth == 0:
                        break
                elif pattern[end] == "," and depth == 1:
                    commas.append(end)
                end += 1
            if end < len(pattern) and commas:
                head, tail = pattern[:index], pattern[end + 1:]
                bounds = [index, *commas, end]
                results: list[str] = []
                for start, stop in zip(bounds, bounds[1:]):
                    results.extend(
                        _expand_braces(head + pattern[start + 1:stop] + tail, count)
                    )
                return results
        index += 1
    count[0] += 1
    if count[0] > MAX_BRACE_ALTERNATIVES:
        raise ValueError(
            f"too many brace alternatives (more than {MAX_BRACE_ALTERNATIVES}); use a simpler pattern"
        )
    return [pattern]


def _translate(pattern: str) -> str:
    parts = pattern.strip("/").split("/")
    regex = ""
    for index, part in enumerate(parts):
        last = index == len(parts) - 1
        if part == "**":
            regex += ".*" if last else "(?:[^/]+/)*"
            continue
        regex += _segment(part) + ("" if last else "/")
    return regex


def _segment(part: str) -> str:
    out = ""
    index = 0
    while index < len(part):
        char = part[index]
        if char == "*":
            out += "[^/]*"
        elif char == "?":
            out += "[^/]"
        elif char == "[":
            end = part.find("]", index + 2 if part[index + 1:index + 2] in ("!", "]") else index + 1)
            if end < 0:
                out += re.escape(char)
            else:
                body = part[index + 1:end]
                if body.startswith("!"):
                    body = "^" + body[1:]
                out += "[" + body.replace("\\", "\\\\") + "]"
                index = end
        else:
            out += re.escape(char)
        index += 1
    return out


def ignored_note(stats: WalkStats) -> str:
    if not stats.ignored:
        return ""
    return (
        f" ({stats.ignored} paths ignored by .gitignore were skipped; "
        "pass that directory as path to search it.)"
    )


DEFAULT_HEAD_LIMIT = 100
MAX_HEAD_LIMIT = 1_000
# Kept below the spill limit (``context.manager.SINGLE_RESULT_CHAR_LIMIT``)
# like ReadFile, so a search result always reaches the model.
MAX_OUTPUT_CHARS = 40_000


class BoundedOutput:
    """Result lines that stop at ``MAX_OUTPUT_CHARS`` and end with a note on
    how many entries were left out. ``narrow`` names what to narrow, e.g.
    "pattern or path"."""

    def __init__(self, narrow: str) -> None:
        self.narrow = narrow
        self.lines: list[str] = []
        self.size = 0
        self.full = False

    def add(self, line: str) -> bool:
        if self.full or (self.lines and self.size + len(line) + 1 > MAX_OUTPUT_CHARS):
            self.full = True
            return False
        self.lines.append(line)
        self.size += len(line) + 1
        return True

    def finish(self, remaining: int, unit: str) -> str:
        while self.lines and self.lines[-1] == "--":
            self.lines.pop()
        if remaining > 0:
            if self.full:
                self.lines.append(
                    f"[Output limit reached; {remaining} more {unit} not shown. "
                    f"Narrow the {self.narrow}.]"
                )
            else:
                self.lines.append(
                    f"[{remaining} more {unit} not shown. Narrow the {self.narrow}, "
                    "or raise head_limit.]"
                )
        return "\n".join(self.lines)
