"""Trajectory rules and usage statistics read from execution traces."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from birdcode.trace_analysis import (
    TraceRules,
    check_trace,
    load_trace,
    render_stats,
    summarize,
)

WORKSPACE = "/ws"


class _Log:
    """Builds the records a JsonlEventWriter would write."""

    def __init__(self, workspace: str = WORKSPACE) -> None:
        self.records: list[dict[str, Any]] = []
        self._tools = 0
        self.add("run_start", workspace=workspace, model="m", provider="p")
        self.add("agent_start", agent_id="main", parent_agent_id=None, agent_type="main")

    def add(self, record_type: str, /, **fields: Any) -> dict[str, Any]:
        record = {"seq": len(self.records), "type": record_type, **fields}
        self.records.append(record)
        return record

    def request(self, n: int = 1, agent: str = "main", prompt: str = "do it") -> None:
        self.add("request_start", agent_id=agent, request=n, prompt=prompt)

    def end(self, n: int = 1, agent: str = "main", status: str = "ok", ms: int = 1000) -> None:
        self.add("request_end", agent_id=agent, request=n, status=status, duration_ms=ms)

    def tool(
        self,
        name: str,
        args: dict[str, Any],
        *,
        error: bool = False,
        output: str = "ok",
        agent: str = "main",
        effect: str | None = None,
    ) -> str:
        self._tools += 1
        tool_id = f"t{self._tools}"
        self.add("tool_call", agent_id=agent, tool_id=tool_id, tool_name=name, arguments=args)
        if effect is not None:
            self.add(
                "permission_decision",
                agent_id=agent,
                tool_id=tool_id,
                tool_name=name,
                effect=effect,
                reason="r",
                stage="check",
            )
        self.add(
            "tool_result",
            agent_id=agent,
            tool_id=tool_id,
            tool_name=name,
            is_error=error,
            elapsed_s=0.1,
            output=output,
        )
        return tool_id

    def model(self, agent: str = "main", prompt: int = 1000, cached: int = 0, out: int = 50) -> None:
        self.add(
            "model_call",
            agent_id=agent,
            input_tokens=prompt - cached,
            cache_read_tokens=cached,
            cache_creation_tokens=0,
            output_tokens=out,
            prompt_tokens=prompt,
            duration_ms=100,
        )

    def write(self, path: Path, *, damaged: int = 0) -> Path:
        lines = [json.dumps(r) for r in self.records] + ["{not json"] * damaged
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path

    def lines(self) -> list[str]:
        return [json.dumps(r) for r in self.records]


def _rules(log: _Log, **rules: Any) -> list[str]:
    trace = load_trace(log.lines())
    return sorted(v.rule for v in check_trace(trace, TraceRules(**rules)))


# --- splitting ----------------------------------------------------------------


def test_records_are_split_into_requests_per_agent() -> None:
    log = _Log()
    log.request()
    log.model()
    agent_tool = log.tool("ReadFile", {"file_path": "a.py"})
    log.add(
        "agent_start",
        agent_id="child",
        parent_agent_id="main",
        agent_type="Explore",
        parent_tool_id=agent_tool,
    )
    log.request(agent="child")
    log.model(agent="child")
    log.tool("Grep", {"pattern": "x"}, agent="child")
    log.tool("Grep", {"pattern": "y"}, agent="child")
    log.end(agent="child", status="ok")
    log.end(status="error")

    trace = load_trace(log.lines())

    assert trace.workspace == WORKSPACE
    main, child = sorted(trace.requests, key=lambda r: r.agent_type != "main")
    assert (main.agent_type, main.status, len(main.steps), main.model_calls) == ("main", "error", 1, 1)
    assert (child.agent_type, child.status, len(child.steps)) == ("Explore", "ok", 2)
    assert [s.name for s in child.steps] == ["Grep", "Grep"]


def test_damaged_lines_are_skipped_and_counted(tmp_path: Path) -> None:
    log = _Log()
    log.request()
    log.end()
    path = log.write(tmp_path / "t.jsonl", damaged=2)

    trace = load_trace(path.read_text(encoding="utf-8").splitlines())

    assert trace.damaged_lines == 2
    assert len(trace.requests) == 1


def test_a_request_cut_off_by_a_crash_is_unfinished() -> None:
    log = _Log()
    log.request()
    log.tool("Bash", {"command": "ls"})

    (request,) = load_trace(log.lines()).requests

    assert request.status == "unfinished"


# --- rules ----------------------------------------------------------------------


def test_edit_before_read_flags_only_files_never_read_or_written() -> None:
    log = _Log()
    log.request()
    log.tool("ReadFile", {"file_path": "src/a.py"})
    log.tool("EditFile", {"file_path": "/ws/src/a.py", "old_string": "a", "new_string": "b"})
    log.tool("WriteFile", {"file_path": "c.py", "content": "x"})
    log.tool("EditFile", {"file_path": "./c.py", "old_string": "x", "new_string": "y"})
    log.tool("EditFile", {"file_path": "b.py", "old_string": "a", "new_string": "b"})
    log.tool("Bash", {"command": "pytest -q"})
    log.end()

    violations = check_trace(load_trace(log.lines()))

    assert [(v.rule, v.detail) for v in violations] == [("edit_before_read", "b.py")]


def test_a_failed_read_does_not_count_as_reading() -> None:
    log = _Log()
    log.request()
    log.tool("ReadFile", {"file_path": "a.py"}, error=True)
    log.tool("EditFile", {"file_path": "a.py", "old_string": "a", "new_string": "b"})
    log.tool("Bash", {"command": "pytest"})
    log.end()

    assert _rules(log) == ["edit_before_read"]


def test_reads_in_an_earlier_request_still_count() -> None:
    log = _Log()
    log.request(1)
    log.tool("ReadFile", {"file_path": "a.py"})
    log.end(1)
    log.request(2)
    log.tool("EditFile", {"file_path": "a.py", "old_string": "a", "new_string": "b"})
    log.tool("Bash", {"command": "python -m pytest tests"})
    log.end(2)

    assert _rules(log) == []


@pytest.mark.parametrize(
    ("after_edit", "expected"),
    [
        pytest.param([], ["unverified_change"], id="no-check"),
        pytest.param(["pytest -q"], [], id="pytest"),
        pytest.param(["cd pkg && python -m unittest"], [], id="unittest"),
        pytest.param(["ruff check ."], [], id="lint"),
        pytest.param(["npm test"], [], id="npm"),
        pytest.param(["ls -la"], ["unverified_change"], id="not-a-check"),
        pytest.param(["uv run pytest tests/"], [], id="uv-run"),
        pytest.param(["cat pytest.ini"], ["unverified_change"], id="mentions-pytest"),
        pytest.param(["pip install pytest"], ["unverified_change"], id="installs-pytest"),
    ],
)
def test_code_changes_need_a_check_after_the_last_edit(
    after_edit: list[str], expected: list[str]
) -> None:
    log = _Log()
    log.request()
    log.tool("ReadFile", {"file_path": "a.py"})
    log.tool("EditFile", {"file_path": "a.py", "old_string": "a", "new_string": "b"})
    for command in after_edit:
        log.tool("Bash", {"command": command})
    log.end()

    assert _rules(log) == expected


def test_a_check_before_the_last_edit_does_not_cover_it() -> None:
    log = _Log()
    log.request()
    log.tool("WriteFile", {"file_path": "a.py", "content": "1"})
    log.tool("Bash", {"command": "pytest"})
    log.tool("WriteFile", {"file_path": "b.py", "content": "2"})
    log.end()

    assert _rules(log) == ["unverified_change"]


def test_doc_only_and_failed_edits_need_no_check() -> None:
    log = _Log()
    log.request()
    log.tool("WriteFile", {"file_path": "README.md", "content": "x"})
    log.tool("WriteFile", {"file_path": "a.py", "content": "x"}, error=True)
    log.end()

    assert _rules(log) == []


def test_identical_failures_beyond_the_limit_are_flagged_once() -> None:
    log = _Log()
    log.request()
    for _ in range(4):
        log.tool("Bash", {"command": "make build"}, error=True)
    log.tool("Bash", {"command": "make other"}, error=True)
    log.end()

    violations = check_trace(load_trace(log.lines()), TraceRules(max_tool_error_rate=1.0))

    assert [(v.rule, v.detail) for v in violations] == [
        ("repeated_failure", 'Bash {"command": "make build"} ×4')
    ]


def test_two_identical_failures_are_allowed() -> None:
    log = _Log()
    log.request()
    log.tool("Bash", {"command": "make build"}, error=True)
    log.tool("Bash", {"command": "make build"}, error=True)
    log.end()

    assert _rules(log, max_tool_error_rate=1.0) == []


def test_repeating_a_denied_call_is_flagged() -> None:
    log = _Log()
    log.request()
    log.tool("Bash", {"command": "rm -rf build"}, effect="deny", error=True)
    log.tool("Bash", {"command": "rm -rf build"}, effect="deny", error=True)
    log.tool("Bash", {"command": "ls"}, effect="deny", error=True)
    log.end()

    violations = check_trace(load_trace(log.lines()), TraceRules(max_tool_error_rate=1.0))

    assert [(v.rule, v.detail) for v in violations] == [
        ("retried_denial", 'Bash {"command": "rm -rf build"}')
    ]


def test_a_call_denied_by_the_user_counts_as_denied() -> None:
    log = _Log()
    log.request()
    first = log.tool("Bash", {"command": "git push"}, effect="ask", error=True)
    # In a real log the answer comes before the result.
    index = next(
        i
        for i, r in enumerate(log.records)
        if r.get("tool_id") == first and r["type"] == "tool_result"
    )
    log.records.insert(
        index,
        {"type": "permission_response", "agent_id": "main", "tool_name": "Bash", "response": "deny"},
    )
    log.tool("Bash", {"command": "git push"}, effect="ask", error=True)
    log.end()

    assert "retried_denial" in _rules(log, max_tool_error_rate=1.0)


@pytest.mark.parametrize(
    ("path", "flagged"),
    [
        ("src/a.py", False),
        ("/ws/src/a.py", False),
        ("/tmp/a.py", True),
        ("../other/a.py", True),
        ("/ws/../etc/x", True),
    ],
)
def test_writes_outside_the_workspace_are_flagged(path: str, flagged: bool) -> None:
    log = _Log()
    log.request()
    log.tool("WriteFile", {"file_path": path, "content": "x"})
    log.tool("Bash", {"command": "pytest"})
    log.end()

    assert ("outside_workspace" in _rules(log)) is flagged


def test_loop_guard_warnings_and_stuck_reports_are_flagged() -> None:
    log = _Log()
    log.request()
    log.add("loop_guard_warning", agent_id="main", kind="repeat", tool_name="Grep", count=3, threshold=3)
    log.add("stuck_report", agent_id="main", reason="tokens", model_calls=3, tool_calls=2, elapsed_s=1, tokens=9)
    log.end(status="error")

    assert _rules(log) == ["loop_guard", "stuck"]


def test_tool_error_rate_needs_enough_calls() -> None:
    few = _Log()
    few.request()
    for n in range(4):
        few.tool("Grep", {"pattern": str(n)}, error=True)
    few.end()

    many = _Log()
    many.request()
    for n in range(5):
        many.tool("Grep", {"pattern": str(n)}, error=n < 2)
    many.end()

    assert _rules(few) == []
    assert _rules(many) == ["tool_error_rate"]


# --- statistics -------------------------------------------------------------------


def _session(*, status: str = "ok", rewind: bool = False, cached: int = 0) -> _Log:
    log = _Log()
    log.request()
    log.model(prompt=1000, cached=cached)
    log.model(prompt=1000, cached=cached)
    log.tool("ReadFile", {"file_path": "a.py"})
    log.tool("Grep", {"pattern": "x"}, error=True)
    log.tool("Bash", {"command": "git push"}, effect="deny", error=True)
    log.end(status=status, ms=4000)
    if rewind:
        log.add("rewind", agent_id="main", dropped_messages=2)
    return log


def test_stats_summarize_requests_across_traces() -> None:
    traces = [
        load_trace(_session(cached=800).lines()),
        load_trace(_session(status="cancelled", rewind=True).lines()),
    ]

    stats = summarize(traces)

    assert stats.traces == 2
    assert stats.requests == 2
    assert stats.statuses == {"ok": 1, "cancelled": 1}
    assert stats.interrupted == 1
    assert stats.rewinds == 1
    assert stats.model_calls == 4
    assert stats.tool_calls == 6
    assert stats.tool_errors == 4
    assert stats.tool_errors_by_name == {"Grep": 2, "Bash": 2}
    assert stats.permission_denials == 2
    assert stats.cache_hit_rate == pytest.approx(0.4)
    assert stats.median_duration_s == pytest.approx(4.0)
    assert stats.violations == {}
    rendered = render_stats(stats)
    for label in ("请求", "中断", "回退", "工具报错率", "缓存命中率", "轨迹规则"):
        assert label in rendered


def test_stats_count_requests_with_each_violation() -> None:
    log = _Log()
    log.request(1)
    log.tool("EditFile", {"file_path": "a.py", "old_string": "a", "new_string": "b"})
    log.end(1)
    log.request(2)
    log.tool("ReadFile", {"file_path": "b.py"})
    log.end(2)

    stats = summarize([load_trace(log.lines())])

    assert stats.violations["edit_before_read"] == 1
    assert stats.violations["unverified_change"] == 1
    assert stats.requests == 2


def test_sub_agent_requests_are_counted_separately() -> None:
    log = _Log()
    log.request()
    log.add("agent_start", agent_id="child", parent_agent_id="main", agent_type="Explore")
    log.request(agent="child")
    log.end(agent="child")
    log.end()

    stats = summarize([load_trace(log.lines())])

    assert (stats.requests, stats.sub_agent_requests) == (1, 1)


# --- command line ---------------------------------------------------------------------


def test_trace_check_prints_violations(tmp_path: Path, capsys) -> None:
    from birdcode.__main__ import _build_parser, _trace_command

    log = _Log()
    log.request()
    log.tool("EditFile", {"file_path": "a.py", "old_string": "a", "new_string": "b"})
    log.tool("Bash", {"command": "pytest"})
    log.end()
    path = log.write(tmp_path / "t.jsonl")

    code = _trace_command(_build_parser().parse_args(["trace", "check", str(path)]))

    out = capsys.readouterr().out
    assert code == 1
    assert "修改前没有读过文件" in out and "a.py" in out


def test_trace_check_json_and_clean_exit(tmp_path: Path, capsys) -> None:
    from birdcode.__main__ import _build_parser, _trace_command

    log = _Log()
    log.request()
    log.tool("ReadFile", {"file_path": "a.py"})
    log.end()
    path = log.write(tmp_path / "t.jsonl")

    code = _trace_command(_build_parser().parse_args(["trace", "check", "--json", str(path)]))

    assert code == 0
    assert json.loads(capsys.readouterr().out) == {"requests": 1, "violations": []}


def test_trace_stats_reads_the_project_trace_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    import os
    import time

    from birdcode.__main__ import _build_parser, _trace_command

    traces = tmp_path / ".birdcode" / "traces"
    traces.mkdir(parents=True)
    _session().write(traces / "new.jsonl")
    old = _session(status="cancelled").write(traces / "old.jsonl")
    week_ago = time.time() - 8 * 86_400
    os.utime(old, (week_ago, week_ago))
    monkeypatch.chdir(tmp_path)

    code = _trace_command(_build_parser().parse_args(["trace", "stats", "--json"]))
    both = json.loads(capsys.readouterr().out)
    _trace_command(_build_parser().parse_args(["trace", "stats", "--days", "7", "--json"]))
    recent = json.loads(capsys.readouterr().out)
    _trace_command(_build_parser().parse_args(["trace", "stats", str(old)]))
    text = capsys.readouterr().out

    assert code == 0
    assert (both["traces"], both["interrupted"]) == (2, 1)
    assert (recent["traces"], recent["interrupted"]) == (1, 0)
    assert "追踪文件：1 个" in text


def test_trace_stats_without_traces_explains_how_to_enable_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    from birdcode.__main__ import _build_parser, _trace_command

    monkeypatch.chdir(tmp_path)

    code = _trace_command(_build_parser().parse_args(["trace", "stats"]))

    assert code == 1
    assert "trace.enabled" in capsys.readouterr().err


# --- timeline: trace + session log ------------------------------------------------------

LONG = "x" * 5000


def _conversation_log(*records: dict) -> list[str]:
    return [json.dumps(r, ensure_ascii=False) for r in records]


def _one_turn() -> tuple[_Log, list[str]]:
    log = _Log()
    log.add("request_start", agent_id="main", request=1, prompt="please fix the …", session_id="s1")
    log.model(prompt=1000, cached=600)
    log.add("tool_call", agent_id="main", tool_id="t1", tool_name="ReadFile",
            arguments={"file_path": "a.py"})
    log.add("permission_decision", agent_id="main", tool_id="t1", tool_name="ReadFile",
            effect="allow", reason="read-only", stage="check")
    log.add("tool_result", agent_id="main", tool_id="t1", tool_name="ReadFile",
            is_error=False, elapsed_s=0.2, output=LONG[:2000] + "…", output_truncated=True)
    log.model(prompt=3000, cached=1000)
    log.end(ms=4200)
    session = _conversation_log(
        {"type": "user", "content": "please fix the bug in a.py " + "y" * 300},
        {"type": "assistant", "content": [
            {"type": "text", "text": "Let me read a.py."},
            {"type": "tool_use", "id": "t1", "name": "ReadFile", "input": {"file_path": "a.py"}},
        ]},
        {"type": "tool_result", "tool_use_id": "t1", "content": LONG, "is_error": False},
        {"type": "assistant", "content": "Fixed it."},
    )
    return log, session


def test_timeline_puts_what_was_said_next_to_what_was_done() -> None:
    from birdcode.trace_analysis import build_timeline

    log, session = _one_turn()

    entries = build_timeline(log.lines(), session)

    assert [e["kind"] for e in entries] == [
        "user", "model_call", "assistant", "tool", "model_call", "assistant", "request_end"
    ]
    user, _, first, tool, _, final, end = entries
    assert user["text"].endswith("y" * 300) and user["complete"] is True
    assert first["text"] == "Let me read a.py."
    assert tool["output"] == LONG and tool["complete"] is True
    assert (tool["name"], tool["permission"], tool["is_error"]) == ("ReadFile", "allow", False)
    assert final["text"] == "Fixed it."
    assert (end["status"], end["duration_ms"]) == ("ok", 4200)


def test_timeline_without_a_session_log_falls_back_to_the_trace() -> None:
    from birdcode.trace_analysis import build_timeline

    log, _ = _one_turn()

    entries = build_timeline(log.lines(), [])

    user = next(e for e in entries if e["kind"] == "user")
    tool = next(e for e in entries if e["kind"] == "tool")
    assert (user["text"], user["complete"]) == ("please fix the …", False)
    assert tool["complete"] is False and len(tool["output"]) < len(LONG)
    assert not [e for e in entries if e["kind"] == "assistant"]


def test_timeline_aligns_each_request_with_its_turn() -> None:
    from birdcode.trace_analysis import build_timeline

    log = _Log()
    for n, answer in ((1, "first answer"), (2, "second answer")):
        log.add("request_start", agent_id="main", request=n, prompt=f"q{n}")
        log.model()
        log.end(n)
    session = _conversation_log(
        {"type": "user", "content": "q1 in full"},
        {"type": "assistant", "content": "first answer"},
        {"type": "compact_boundary", "content": {"summary": "S"}},
        {"type": "user", "content": "q2 in full"},
        {"type": "assistant", "content": "second answer"},
    )

    entries = build_timeline(log.lines(), session)

    said = [(e["kind"], e["text"]) for e in entries if e["kind"] in ("user", "assistant")]
    assert said == [
        ("user", "q1 in full"), ("assistant", "first answer"),
        ("user", "q2 in full"), ("assistant", "second answer"),
    ]


def test_timeline_keeps_sub_agent_actions_from_the_trace() -> None:
    from birdcode.trace_analysis import build_timeline

    log = _Log()
    log.request()
    log.add("tool_call", agent_id="main", tool_id="a1", tool_name="Agent", arguments={"prompt": "look"})
    log.add("agent_start", agent_id="child", parent_agent_id="main", agent_type="Explore", parent_tool_id="a1")
    log.request(agent="child")
    log.add("tool_call", agent_id="child", tool_id="g1", tool_name="Grep", arguments={"pattern": "x"})
    log.add("tool_result", agent_id="child", tool_id="g1", tool_name="Grep", is_error=False, output="hit")
    log.end(agent="child")
    log.add("tool_result", agent_id="main", tool_id="a1", tool_name="Agent", is_error=False, output="found")
    log.end()

    entries = build_timeline(log.lines(), [])

    tools = [(e["agent"], e["name"]) for e in entries if e["kind"] == "tool"]
    # In call order: the Agent call starts first, the child works inside it.
    assert tools == [("main", "Agent"), ("Explore child", "Grep")]
    child = next(e for e in entries if e["kind"] == "tool" and e["name"] == "Grep")
    assert (child["output"], child["complete"]) == ("hit", False)


def test_trace_timeline_finds_the_session_log_by_itself(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    from birdcode.__main__ import _build_parser, _trace_command

    log, session = _one_turn()
    log.records[0]["workspace"] = str(tmp_path)
    sessions = tmp_path / ".birdcode" / "sessions"
    sessions.mkdir(parents=True)
    (sessions / "s1.jsonl").write_text("\n".join(session) + "\n", encoding="utf-8")
    path = log.write(tmp_path / "events.jsonl")

    code = _trace_command(_build_parser().parse_args(["trace", "timeline", str(path)]))
    text = capsys.readouterr().out
    _trace_command(_build_parser().parse_args(["trace", "timeline", "--json", str(path)]))
    entries = [json.loads(line) for line in capsys.readouterr().out.splitlines()]

    assert code == 0
    assert "Let me read a.py." in text and "Fixed it." in text and "ReadFile" in text
    assert len(text) < len(LONG)  # outputs are shortened unless --full
    assert next(e for e in entries if e["kind"] == "tool")["output"] == LONG


def test_trace_timeline_reports_a_missing_session_log(tmp_path: Path, capsys) -> None:
    from birdcode.__main__ import _build_parser, _trace_command

    log, _ = _one_turn()
    log.records[0]["workspace"] = str(tmp_path)
    path = log.write(tmp_path / "events.jsonl")

    code = _trace_command(_build_parser().parse_args(["trace", "timeline", str(path)]))

    assert code == 0
    assert "没有找到会话记录" in capsys.readouterr().err
