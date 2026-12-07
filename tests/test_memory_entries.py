"""Numbered memory entries, usage citations and forgetting by disuse."""

from __future__ import annotations

from datetime import date, timedelta

import pytest

from birdcode.memory.entries import (
    CitationFilter,
    cited_ids,
    clean_summary_ids,
    date_marks,
    entry_dates,
    number_entries,
    remove_entries,
    search_hit_ids,
    stale_ids,
    strip_citations,
)


def test_new_entries_get_fresh_ids_and_issued_ids_are_kept() -> None:
    handbook = "\n".join(
        [
            "# 项目记忆",
            "## 命令",
            "- [p1] 测试用 make test",
            "- 格式化用 ruff format",
            "  - 子条目属于上一条",
            "- [p1] 重复的编号",
            "- [p9] 模型编造的编号",
            "- [u2] 别的范围的编号",
        ]
    )

    numbered = number_entries(handbook, "project", known={"p1", "p2"}, next_id=3)

    assert numbered.text.splitlines() == [
        "# 项目记忆",
        "## 命令",
        "- [p1] 测试用 make test",
        "- [p3] 格式化用 ruff format",
        "  - 子条目属于上一条",
        "- [p4] 重复的编号",
        "- [p5] 模型编造的编号",
        "- [p6] 别的范围的编号",
    ]
    assert numbered.ids == ["p1", "p3", "p4", "p5", "p6"]
    assert numbered.new_ids == ["p3", "p4", "p5", "p6"]
    assert numbered.next_id == 7


def test_summary_keeps_only_ids_that_name_an_entry() -> None:
    summary = "## 要点\n- 测试用 make test [p1]\n- 编造 [p77]\n- 混合 [p1][p8]"

    assert clean_summary_ids(summary, {"p1"}) == "## 要点\n- 测试用 make test [p1]\n- 编造\n- 混合 [p1]"


def test_removing_entries_drops_nested_lines_summary_lines_and_empty_sections() -> None:
    handbook = "## 旧\n- [p1] old-cmd\n  - old-cmd 的细节\n\n## 命令\n- [p2] make test"
    summary = "## 要点\n- old-cmd [p1]\n- make test [p2]\n\n## 旧主题\n- 只有旧的 [p1]"

    new_handbook, new_summary, texts = remove_entries(handbook, summary, {"p1"})

    assert new_handbook == "## 命令\n- [p2] make test"
    assert new_summary == "## 要点\n- make test [p2]"
    assert texts == {"p1": "old-cmd"}


def test_entry_dates_come_from_the_update_marker() -> None:
    handbook = "- [p1] a（更新：2026-03-01）\n- [p2] b\n- [p3] c（更新：2026-13-40）"

    assert entry_dates(handbook) == {"p1": date(2026, 3, 1)}


def test_date_marks_report_valid_and_malformed_update_dates() -> None:
    handbook = "## 主题\n- [p1] a（更新：2026-03-01）\n- b（更新：2026/03/01）\n- [p3] c（更新：2026-13-40）\n- [p4] d\n  - 嵌套（更新：2026-01-01）"
    marks = [(mark.entry_id, mark.raw, mark.day) for mark in date_marks(handbook)]
    assert marks == [
        ("p1", "2026-03-01", date(2026, 3, 1)),
        (None, "2026/03/01", None),
        ("p3", "2026-13-40", None),
    ]


def test_citations_are_parsed_and_stripped() -> None:
    reply = "用 make test。\n<memory-used>p12 u3</memory-used>"

    assert cited_ids(reply) == {"p12", "u3"}
    assert strip_citations(reply) == "用 make test。"
    assert cited_ids("没有引用") == set()


def test_search_hits_name_the_entries_they_returned() -> None:
    output = "project/MEMORY.md:3: - [p2] 部署用 make deploy\nuser/MEMORY.md:1: - [u4] 中文回答\nsessions/s1.md:2: [p9] 只是文字"

    assert search_hit_ids(output) == {"p2", "u4"}


def _days(start: date, count: int) -> list[date]:
    return [start + timedelta(days=offset) for offset in range(count)]


def test_entries_go_stale_only_after_n_active_days_without_use() -> None:
    start = date(2026, 1, 1)
    entries = {
        "p1": {"since": "2026-01-01", "used": 0},
        "p2": {"since": "2026-01-01", "used": 3, "last_used": "2026-02-20"},
        "p3": {"since": "2026-01-01", "used": 0},
    }
    dates = {"p3": date(2026, 2, 25)}  # re-confirmed by a later consolidation
    active = _days(date(2026, 2, 1), 30)

    assert stale_ids(entries, dates, active, 30) == {"p1"}
    assert stale_ids(entries, dates, active, 31) == set()
    # A long absence with few active days forgets nothing.
    assert stale_ids(entries, dates, _days(date(2026, 9, 1), 5), 30) == set()
    del start


@pytest.mark.parametrize("split", range(1, 40))
def test_citation_filter_hides_the_tag_wherever_the_stream_splits(split: int) -> None:
    text = "答案是 make test。\n<memory-used>p12 u3</memory-used>"
    citations = CitationFilter()

    shown = citations.feed(text[:split]) + citations.feed(text[split:]) + citations.flush()

    assert shown == "答案是 make test。\n"


def test_citation_filter_releases_text_that_only_looks_like_a_tag() -> None:
    citations = CitationFilter()

    shown = citations.feed("比较 a <mem") + citations.feed("ory 和 b") + citations.flush()

    assert shown == "比较 a <memory 和 b"


def test_unterminated_tag_is_dropped_at_the_end() -> None:
    citations = CitationFilter()

    assert citations.feed("答案\n<memory-used>p1") + citations.flush() == "答案\n"
