"""Numbered memory entries, usage citations and forgetting by disuse.

Every top-level bullet of ``MEMORY.md`` is one entry and carries an id that the
code owns: ``[u3]`` in user scope, ``[p12]`` in project scope. The
consolidation model is asked to keep ids and to tag summary bullets with the
ids they come from; the code assigns ids to new bullets and drops any id it
did not issue, so ids stay stable across consolidations.

The main model reports which entries a reply relied on with a trailing
``<memory-used>p12 u3</memory-used>`` line. The line is hidden from the user
(``CitationFilter``) but stays in the transcript, where the memory pipeline
counts it once the session is processed. Entries that were neither used nor
re-confirmed during the last N active days of their scope are removed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date
from typing import Iterable

ID_PREFIX = {"user": "u", "project": "p"}
CITATION_OPEN = "<memory-used>"
CITATION_CLOSE = "</memory-used>"

_ENTRY_RE = re.compile(r"^(?P<bullet>[-*]\s+)(?:\[(?P<id>[up]\d+)\]\s*)?(?P<text>.*)$")
_ID_TOKEN_RE = re.compile(r"\[([up]\d+)\]")
_CITED_ID_RE = re.compile(r"\b([up]\d+)\b")
_CITATION_RE = re.compile(
    re.escape(CITATION_OPEN) + r"(?P<body>.*?)" + re.escape(CITATION_CLOSE), re.DOTALL
)
_DATE_RE = re.compile(r"更新[:：]\s*(\d{4}-\d{2}-\d{2})")
# Any "更新：" value, valid or not, so malformed dates can be reported.
_DATE_MARK_RE = re.compile(r"更新[:：]\s*([^）)\s]*)")
# A MemoryRead search hit: "project/MEMORY.md:12: - [p3] ...".
_SEARCH_HIT_RE = re.compile(r"^(?:user|project)/MEMORY\.md:\d+:\s*[-*]\s+\[([up]\d+)\]", re.MULTILINE)


# ---------------------------------------------------------------------------
# Entries
# ---------------------------------------------------------------------------


@dataclass
class Numbered:
    text: str
    ids: list[str]
    next_id: int
    new_ids: list[str] = field(default_factory=list)


def entry_ids(handbook: str) -> list[str]:
    ids = []
    for line in handbook.splitlines():
        match = _ENTRY_RE.match(line)
        if match and match.group("id"):
            ids.append(match.group("id"))
    return ids


def number_entries(handbook: str, scope: str, *, known: set[str], next_id: int) -> Numbered:
    """Give every entry a unique id of this scope.

    Ids that were issued before (``known``) are kept once; a missing, foreign,
    duplicated or invented id is replaced by a fresh one.
    """
    prefix = ID_PREFIX[scope]
    seen: set[str] = set()
    lines: list[str] = []
    ids: list[str] = []
    new_ids: list[str] = []
    for line in handbook.splitlines():
        match = _ENTRY_RE.match(line)
        if match is None or not match.group("text").strip():
            lines.append(line)
            continue
        entry_id = match.group("id")
        if not entry_id or not entry_id.startswith(prefix) or entry_id not in known or entry_id in seen:
            entry_id = f"{prefix}{next_id}"
            next_id += 1
            new_ids.append(entry_id)
        seen.add(entry_id)
        ids.append(entry_id)
        lines.append(f"{match.group('bullet')}[{entry_id}] {match.group('text').strip()}")
    return Numbered("\n".join(lines), ids, next_id, new_ids)


def clean_summary_ids(summary: str, valid: Iterable[str]) -> str:
    """Drop id tags that do not name an entry of MEMORY.md."""
    allowed = set(valid)

    def replace(match: re.Match[str]) -> str:
        return match.group(0) if match.group(1) in allowed else ""

    return "\n".join(_ID_TOKEN_RE.sub(replace, line).rstrip() for line in summary.splitlines())


def remove_entries(handbook: str, summary: str, removed: set[str]) -> tuple[str, str, dict[str, str]]:
    """Remove entries (with their nested lines) and summary lines citing them."""
    kept: list[str] = []
    texts: dict[str, str] = {}
    dropping = False
    for line in handbook.splitlines():
        match = _ENTRY_RE.match(line)
        if match is not None:
            entry_id = match.group("id")
            dropping = entry_id in removed
            if dropping:
                texts[entry_id] = match.group("text").strip()
                continue
        elif dropping and line.startswith((" ", "\t")) and line.strip():
            continue
        else:
            dropping = False
        kept.append(line)
    summary_lines = [
        line for line in summary.splitlines()
        if not any(entry_id in removed for entry_id in _ID_TOKEN_RE.findall(line))
    ]
    return _drop_empty_sections("\n".join(kept)), _drop_empty_sections("\n".join(summary_lines)), texts


def _drop_empty_sections(text: str) -> str:
    """Remove headings left without any content below them."""
    lines = text.splitlines()
    result: list[str] = []
    for index, line in enumerate(lines):
        if line.startswith("#"):
            level = len(line) - len(line.lstrip("#"))
            body = False
            for following in lines[index + 1:]:
                if following.startswith("#") and len(following) - len(following.lstrip("#")) <= level:
                    break
                if following.strip():
                    body = True
                    break
            if not body:
                continue
        result.append(line)
    cleaned = "\n".join(result)
    return re.sub(r"\n{3,}", "\n\n", cleaned).strip()


def entry_dates(handbook: str) -> dict[str, date]:
    """The "（更新：YYYY-MM-DD）" date of each entry, when present and valid."""
    dates: dict[str, date] = {}
    for line in handbook.splitlines():
        match = _ENTRY_RE.match(line)
        if match is None or not match.group("id"):
            continue
        found = _DATE_RE.search(line)
        if found:
            try:
                dates[match.group("id")] = date.fromisoformat(found.group(1))
            except ValueError:
                continue
    return dates


@dataclass
class DateMark:
    entry_id: str | None
    text: str
    raw: str
    day: date | None


def date_marks(handbook: str) -> list[DateMark]:
    """Every "（更新：…）" on an entry line, with the date when it parses."""
    marks: list[DateMark] = []
    for line in handbook.splitlines():
        match = _ENTRY_RE.match(line)
        if match is None:
            continue
        found = _DATE_MARK_RE.search(line)
        if not found:
            continue
        raw = found.group(1)
        day: date | None = None
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", raw):
            try:
                day = date.fromisoformat(raw)
            except ValueError:
                day = None
        marks.append(DateMark(match.group("id"), match.group("text").strip(), raw, day))
    return marks


# ---------------------------------------------------------------------------
# Usage
# ---------------------------------------------------------------------------


def cited_ids(text: str) -> set[str]:
    """Entry ids named in ``<memory-used>`` tags of an assistant reply."""
    ids: set[str] = set()
    for match in _CITATION_RE.finditer(text):
        ids.update(_CITED_ID_RE.findall(match.group("body")))
    return ids


def search_hit_ids(tool_output: str) -> set[str]:
    """Entry ids returned by a MemoryRead search."""
    return set(_SEARCH_HIT_RE.findall(tool_output))


def strip_citations(text: str) -> str:
    return _CITATION_RE.sub("", text).rstrip()


def stale_ids(
    entries: dict[str, dict],
    dates: dict[str, date],
    active_days: Iterable[date],
    max_unused_active_days: int,
) -> set[str]:
    """Entries not used or re-confirmed during the last N active days.

    Days count only when the scope had a processed session, so a project left
    alone for months keeps its memory.
    """
    days = sorted(set(active_days))
    stale: set[str] = set()
    for entry_id, usage in entries.items():
        touched = [day for day in (_as_date(usage.get("since")), _as_date(usage.get("last_used")), dates.get(entry_id)) if day]
        if not touched:
            continue
        last_touch = max(touched)
        if sum(1 for day in days if day > last_touch) >= max_unused_active_days:
            stale.add(entry_id)
    return stale


def _as_date(value: object) -> date | None:
    if not isinstance(value, str):
        return None
    try:
        return date.fromisoformat(value[:10])
    except ValueError:
        return None


# ---------------------------------------------------------------------------
# Hiding citations from the user
# ---------------------------------------------------------------------------


class CitationFilter:
    """Remove ``<memory-used>…</memory-used>`` from streamed text.

    Text that might be the start of the tag is held back until the next chunk
    shows whether it is; ``flush`` releases it at the end of a reply.
    """

    def __init__(self) -> None:
        self._buffer = ""
        self._inside = False

    def feed(self, text: str) -> str:
        self._buffer += text
        visible: list[str] = []
        while self._buffer:
            if self._inside:
                end = self._buffer.find(CITATION_CLOSE)
                if end < 0:
                    self._buffer = self._buffer[-(len(CITATION_CLOSE) - 1):]
                    break
                self._buffer = self._buffer[end + len(CITATION_CLOSE):]
                self._inside = False
                continue
            start = self._buffer.find(CITATION_OPEN)
            if start >= 0:
                visible.append(self._buffer[:start])
                self._buffer = self._buffer[start + len(CITATION_OPEN):]
                self._inside = True
                continue
            hold = _partial_prefix(self._buffer, CITATION_OPEN)
            visible.append(self._buffer[: len(self._buffer) - hold])
            self._buffer = self._buffer[len(self._buffer) - hold:]
            break
        return "".join(visible)

    def flush(self) -> str:
        rest = "" if self._inside else self._buffer
        self._buffer = ""
        self._inside = False
        return rest


def _partial_prefix(text: str, tag: str) -> int:
    for size in range(min(len(text), len(tag) - 1), 0, -1):
        if tag.startswith(text[-size:]):
            return size
    return 0


__all__ = [
    "CITATION_CLOSE",
    "CITATION_OPEN",
    "CitationFilter",
    "DateMark",
    "ID_PREFIX",
    "Numbered",
    "cited_ids",
    "clean_summary_ids",
    "date_marks",
    "entry_dates",
    "entry_ids",
    "number_entries",
    "remove_entries",
    "search_hit_ids",
    "stale_ids",
    "strip_citations",
]
