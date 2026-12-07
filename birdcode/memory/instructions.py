from __future__ import annotations

from pathlib import Path

from birdcode.path_security import UnsafePathError, absolute_path, secure_read_text

MAX_INCLUDE_DEPTH = 5
INCLUDE_PREFIX = "@include "
AGENTS_FILENAME = "AGENTS.md"
AGENTS_OVERRIDE_FILENAME = "AGENTS.override.md"
# Upper bound for the AGENTS.md chain of one project (Codex uses the same).
PROJECT_DOC_MAX_BYTES = 32 * 1024


def process_includes(
    content: str,
    base_dir: Path,
    project_root: Path,
    depth: int = 0,
) -> str:
    if depth >= MAX_INCLUDE_DEPTH:
        return content

    lines = content.split("\n")
    result: list[str] = []


    for line in lines:
        stripped = line.strip()
        if not stripped.startswith(INCLUDE_PREFIX):
            result.append(line)
            continue

        rel_path = stripped[len(INCLUDE_PREFIX) :].strip()
        try:
            abs_path = absolute_path(base_dir / rel_path)
            included = secure_read_text(abs_path, root=project_root)
        except (UnsafePathError, ValueError):
            result.append("<!-- @include blocked: path outside project -->")
            continue
        except (FileNotFoundError, IsADirectoryError, OSError, UnicodeError):
            result.append("<!-- @include skipped: file not found -->")
            continue
        processed = process_includes(included, abs_path.parent, project_root, depth + 1)
        result.append(processed)

    return "\n".join(result)


def _read_instruction_file(path: Path, include_root: Path) -> str | None:
    try:
        content = secure_read_text(path, root=include_root)
    except (OSError, UnicodeError):
        return None
    return process_includes(content, path.parent, include_root)


def _agents_chain_roots(start: Path) -> tuple[Path, list[Path]]:
    """Return the repository root and the directories from it down to ``start``.

    The walk looks for ``.git`` upwards from ``start`` and never goes above the
    home directory. Without a repository only ``start`` itself is read, so an
    unrelated parent directory cannot add instructions.
    """
    home = absolute_path(Path.home())
    chain = [start]
    current = start
    while True:
        if (current / ".git").exists():
            return current, list(reversed(chain))
        if current == home or current.parent == current:
            return start, [start]
        current = current.parent
        chain.append(current)


def _agents_file(directory: Path) -> Path | None:
    for name in (AGENTS_OVERRIDE_FILENAME, AGENTS_FILENAME):
        candidate = directory / name
        if candidate.is_file():
            return candidate
    return None


def _fit_budget(sections: list[str], budget: int) -> list[str]:
    """Keep the most specific sections within ``budget`` bytes.

    ``sections`` run from the broadest directory to the most specific one.
    Broader files are dropped first; a most specific file that alone exceeds
    the budget is cut, and the cut is marked so the model knows text is missing.
    """
    kept: list[str] = []
    used = 0
    for section in reversed(sections):
        size = len(section.encode("utf-8"))
        if used + size <= budget:
            kept.append(section)
            used += size
            continue
        if not kept:
            head = section.encode("utf-8")[:budget].decode("utf-8", errors="ignore")
            kept.append(f"{head}\n<!-- AGENTS.md truncated: over {budget} bytes -->")
        break
    return list(reversed(kept))


def _load_agents_chain(start: Path) -> list[str]:
    repository_root, directories = _agents_chain_roots(start)
    sections: list[str] = []
    for directory in directories:
        path = _agents_file(directory)
        if path is None:
            continue
        content = _read_instruction_file(path, repository_root)
        if content:
            sections.append(content)
    return _fit_budget(sections, PROJECT_DOC_MAX_BYTES)


# Marks the runtime message that carries one directory's nested AGENTS.md.
NESTED_INSTRUCTIONS_KEY = "birdcode_nested_instructions"


def nested_agents_directories(file_path: str | Path, start: str | Path) -> list[Path]:
    """Directories below ``start`` down to the directory of ``file_path``.

    The startup chain covers ``start`` and its parents; instructions deeper
    down apply once work reaches a file there. Outermost first; empty for a
    file directly in ``start`` or outside it.
    """
    start_dir = absolute_path(start)
    directory = absolute_path(Path(start_dir, file_path)).parent
    if directory == start_dir or not directory.is_relative_to(start_dir):
        return []
    directories: list[Path] = []
    current = start_dir
    for part in directory.relative_to(start_dir).parts:
        current = current / part
        directories.append(current)
    return directories


def read_nested_agents(directory: Path, root: str | Path) -> tuple[Path, str] | None:
    """The AGENTS.override.md or AGENTS.md of ``directory``, read like the
    startup chain: no links below ``root``, includes resolved, cut to budget."""
    path = _agents_file(directory)
    if path is None:
        return None
    content = _read_instruction_file(path, absolute_path(root))
    if not content:
        return None
    return path, _fit_budget([content], PROJECT_DOC_MAX_BYTES)[0]


def load_instructions(
    project_root: str, *, fallback_root: str | None = None
) -> str:
    """Instructions for an Agent working in ``project_root``.

    Order: every ``AGENTS.md`` from the repository root down to
    ``project_root`` (an ``AGENTS.override.md`` replaces the ``AGENTS.md`` of
    its directory), then ``BIRDCODE.md`` and ``.birdcode/BIRDCODE.md`` of
    ``project_root``, then the user's ``~/.birdcode/AGENTS.md`` and
    ``~/.birdcode/BIRDCODE.md``. A managed worktree that lacks its own files uses
    those of ``fallback_root``, the checkout it was created from.
    """
    root = absolute_path(project_root)
    home = Path.home()
    fallback = absolute_path(fallback_root) if fallback_root is not None else None
    if fallback == root:
        fallback = None

    sections = _load_agents_chain(root)
    if not sections and fallback is not None:
        sections = _load_agents_chain(fallback)

    project_paths = [
        (root / "BIRDCODE.md", root),
        (root / ".birdcode" / "BIRDCODE.md", root),
    ]
    if fallback is not None:
        for relative in (Path("BIRDCODE.md"), Path(".birdcode/BIRDCODE.md")):
            try:
                secure_read_text(root / relative, root=root)
            except (OSError, UnicodeError):
                project_paths.append((fallback / relative, fallback))
    paths = project_paths + [
        (home / ".birdcode" / AGENTS_FILENAME, home),
        (home / ".birdcode" / "BIRDCODE.md", home),
    ]

    for path, include_root in paths:
        processed = _read_instruction_file(path, include_root)
        if processed is not None:
            sections.append(processed)

    return "\n---\n".join(sections)
