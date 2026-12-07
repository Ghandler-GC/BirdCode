"""Machine-facing CLI: `-p --output json`, exit codes and `birdcode tool`."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from birdcode.conversation import ConversationManager
from birdcode.headless import (
    EXIT_ERROR,
    EXIT_OK,
    EXIT_STOPPED,
    RunOutcome,
)
from birdcode.runtime.events import StuckReport
from birdcode.tools import ToolRegistry
from birdcode.tools.read_file import ReadFile

REPO = Path(__file__).resolve().parents[1]


# ── run outcome of `-p` ─────────────────────────────────────────────────


def test_a_finished_run_is_completed() -> None:
    outcome = RunOutcome()

    payload = outcome.payload("done", input_tokens=10, output_tokens=2)

    assert outcome.exit_code() == EXIT_OK
    assert payload["status"] == "completed" and payload["stop_reason"] is None
    assert payload["result"] == "done"
    assert payload["usage"] == {"input_tokens": 10, "output_tokens": 2}


def test_a_run_stopped_by_a_limit_is_not_completed() -> None:
    outcome = RunOutcome()
    outcome.observe(StuckReport("time", "ran out of time", 3, 4, 60.0, 1000))

    payload = outcome.payload("partial", input_tokens=0, output_tokens=0)

    assert outcome.exit_code() == EXIT_STOPPED
    assert payload["status"] == "stopped"
    assert payload["stop_reason"] == "time" and payload["stop_report"] == "ran out of time"


def test_an_unfinished_goal_is_not_completed() -> None:
    outcome = RunOutcome()
    outcome.goal_status = "blocked"

    assert outcome.exit_code() == EXIT_STOPPED
    assert outcome.payload("", input_tokens=0, output_tokens=0)["stop_reason"] == "goal_blocked"
    outcome.goal_status = "completed"
    assert outcome.exit_code() == EXIT_OK


def test_a_failed_run_reports_the_error() -> None:
    outcome = RunOutcome()
    outcome.error = "model went away"

    payload = outcome.payload("", input_tokens=0, output_tokens=0)

    assert outcome.exit_code() == EXIT_ERROR
    assert payload["status"] == "error" and payload["error"] == "model went away"


class _Looping:
    """Calls a tool on every turn, so only a model call limit ends the run."""

    def __init__(self) -> None:
        self.calls = 0

    def bind(self, **kwargs):
        return self

    def bind_tools(self, tools, **kwargs):
        return self

    async def ainvoke(self, messages, **kwargs):
        self.calls += 1
        return AIMessage(
            content="",
            tool_calls=[{"id": f"r{self.calls}", "name": "ReadFile", "args": {"file_path": "a.txt"}}],
            usage_metadata={"input_tokens": 10, "output_tokens": 1, "total_tokens": 11},
        )


@pytest.mark.asyncio
async def test_the_prompt_runner_reports_a_limit_stop(tmp_path: Path) -> None:
    from birdcode.__main__ import _run_prompt_logged
    from birdcode.langgraph_runtime.agent import LangChainRuntimeAgent

    (tmp_path / "a.txt").write_text("hello\n", encoding="utf-8")
    registry = ToolRegistry()
    registry.register(ReadFile())
    agent = LangChainRuntimeAgent(
        model=_Looping(),
        registry=registry,
        protocol="anthropic",
        checkpointer=InMemorySaver(),
        work_dir=str(tmp_path),
        max_iterations=2,
    )
    outcome = RunOutcome()

    # The runtime reports the stop and then an error; the -p runner tells the
    # two apart through the stop it observed first.
    with pytest.raises(RuntimeError, match="maximum iterations"):
        await _run_prompt_logged(
            agent, "read it", ConversationManager(), None, observe=outcome.observe
        )

    assert outcome.exit_code() == EXIT_STOPPED
    assert outcome.payload("", input_tokens=0, output_tokens=0)["stop_reason"] == "model_calls"
    await agent.close()


# ── `birdcode tool` ──────────────────────────────────────────────────────


@pytest.fixture
def workspace(tmp_path: Path) -> tuple[Path, dict[str, str]]:
    project = tmp_path / "project"
    project.mkdir()
    (project / "a.py").write_text("needle = 1\n", encoding="utf-8")
    (project / "b.py").write_text("other = 2\n", encoding="utf-8")
    home = tmp_path / "home"
    home.mkdir()
    env = {
        **os.environ,
        "HOME": str(home),
        "PYTHONPATH": str(REPO),
    }
    env.pop("BIRDCODE_INTERNAL_TEAM_CHILD", None)
    return project, env


def _birdcode(workspace, *args: str) -> tuple[int, Any, str]:
    project, env = workspace
    completed = subprocess.run(
        [sys.executable, "-m", "birdcode", "--allow-no-sandbox", "--trust-project", *args],
        cwd=project,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    try:
        payload = json.loads(completed.stdout) if completed.stdout.strip() else None
    except json.JSONDecodeError:
        payload = completed.stdout
    return completed.returncode, payload, completed.stderr


def test_a_tool_runs_on_its_own_and_prints_json(workspace) -> None:
    code, payload, stderr = _birdcode(workspace, "tool", "Grep", "--args-json", '{"pattern": "needle"}')

    assert code == 0, stderr
    assert payload["tool"] == "Grep" and payload["status"] == "ok"
    assert payload["output"] == "a.py"
    assert payload["permission"]["effect"] == "allow"


def test_read_only_tool_runs_leave_no_session_behind(workspace) -> None:
    project, _env = workspace

    code, _payload, stderr = _birdcode(workspace, "tool", "Grep", "--args-json", '{"pattern": "needle"}')

    assert code == 0, stderr
    assert not list((project / ".birdcode" / "sessions").glob("*.meta"))


def test_a_file_change_keeps_its_session_for_undo(workspace) -> None:
    project, _env = workspace

    code, payload, stderr = _birdcode(
        workspace, "--mode", "acceptEdits", "tool", "WriteFile",
        "--args-json", json.dumps({"file_path": "c.py", "content": "x = 1\n"}),
    )

    assert code == 0, (stderr, payload)
    assert (project / "c.py").read_text(encoding="utf-8") == "x = 1\n"
    assert list((project / ".birdcode" / "sessions").glob("*.meta"))


def test_a_denied_call_is_not_run(workspace) -> None:
    project, _env = workspace

    code, payload, stderr = _birdcode(
        workspace, "--mode", "plan", "tool", "WriteFile",
        "--args-json", json.dumps({"file_path": "c.py", "content": "x"}),
    )

    assert code == 3, stderr
    assert payload["status"] == "denied" and payload["executed"] is False
    assert not (project / "c.py").exists()


def test_a_call_that_needs_approval_is_refused_without_a_user(workspace) -> None:
    project, _env = workspace
    (project / "build").mkdir()

    code, payload, stderr = _birdcode(
        workspace, "tool", "Bash", "--args-json", json.dumps({"command": "rm -r build"})
    )

    assert code == 3, stderr
    assert payload["status"] == "denied"
    assert "no one can approve it" in payload["output"]
    assert (project / "build").is_dir()


def test_a_pre_tool_use_hook_can_block_the_call(workspace) -> None:
    project, _env = workspace
    hooks = project / ".birdcode" / "hooks"
    hooks.mkdir(parents=True)
    (hooks / "block.py").write_text(
        "import json, sys\n"
        "context = json.load(sys.stdin)\n"
        "print('blocked ' + context['tool_name'])\n"
        "sys.exit(1)\n",
        encoding="utf-8",
    )
    (hooks / "hooks.yaml").write_text(
        "version: 1\n"
        "hooks:\n"
        "  - id: block-grep\n"
        "    event: pre_tool_use\n"
        "    if: 'tool == \"Grep\"'\n"
        "    reject: true\n"
        "    action:\n"
        "      type: command\n"
        f"      command: {sys.executable} -I .birdcode/hooks/block.py\n",
        encoding="utf-8",
    )

    # Bypass mode runs project Hooks without a stored authorization.
    code, payload, stderr = _birdcode(
        workspace, "--mode", "bypassPermissions", "tool", "Grep",
        "--args-json", '{"pattern": "needle"}',
    )

    assert code == 3, (stderr, payload)
    assert payload["status"] == "denied" and payload["executed"] is False
    assert "blocked Grep" in payload["output"]


def test_bad_tool_names_and_arguments_are_usage_errors(workspace) -> None:
    code, payload, _stderr = _birdcode(workspace, "tool", "NoSuchTool", "--args-json", "{}")
    assert code == 2 and payload["status"] == "unknown_tool"
    assert "Grep" in payload["available"]

    code, payload, _stderr = _birdcode(workspace, "tool", "Grep", "--args-json", '{"pattern": 5, "x": ')
    assert code == 2 and payload["status"] == "invalid_arguments"

    code, payload, _stderr = _birdcode(workspace, "tool", "Grep", "--args-json", '{"path": "."}')
    assert code == 2 and payload["status"] == "invalid_arguments"
    assert "pattern" in payload["error"]


def test_tools_can_be_listed_and_described(workspace) -> None:
    code, payload, stderr = _birdcode(workspace, "tool", "--list")
    assert code == 0, stderr
    names = {tool["name"] for tool in payload}
    assert {"Grep", "ReadFile", "Bash"} <= names

    code, payload, stderr = _birdcode(workspace, "tool", "Grep", "--schema")
    assert code == 0, stderr
    assert "pattern" in json.dumps(payload)


# ── `-p` end to end against a local OpenAI-compatible service ──────────


def _chunk(delta: dict, finish: str | None = None) -> str:
    body = {
        "id": "local", "object": "chat.completion.chunk", "created": 0, "model": "local",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }
    if finish is not None:
        body["usage"] = {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10}
    return "data: " + json.dumps(body) + "\n\n"


@pytest.fixture
def fake_model():
    """A chat completions endpoint: answers "hello", or calls ReadFile forever."""
    import http.server
    import threading

    state = {"mode": "answer", "calls": 0}

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):  # keep test output clean
            pass

        def do_GET(self):
            self.send_response(404)
            self.end_headers()

        def do_POST(self):
            length = int(self.headers.get("content-length", 0))
            self.rfile.read(length)
            state["calls"] += 1
            if state["mode"] == "answer":
                events = [_chunk({"role": "assistant", "content": "hello"}), _chunk({}, "stop")]
            else:
                call = {"index": 0, "id": f"c{state['calls']}", "type": "function",
                        "function": {"name": "ReadFile", "arguments": '{"file_path": "a.py"}'}}
                events = [_chunk({"role": "assistant", "tool_calls": [call]}), _chunk({}, "tool_calls")]
            payload = ("".join(events) + "data: [DONE]\n\n").encode()
            self.send_response(200)
            self.send_header("content-type", "text/event-stream")
            self.send_header("content-length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}/v1", state
    finally:
        server.shutdown()


def _configure(workspace, base_url: str, *, max_iterations: int | None = None) -> None:
    _project, env = workspace
    home = Path(env["HOME"]) / ".birdcode"
    home.mkdir(exist_ok=True)
    (home / "providers.yaml").write_text(
        "providers:\n"
        "  - name: local\n"
        "    protocol: openai-compat\n"
        f"    base_url: {base_url}\n"
        "    model: local-model\n"
        "    api_key: test-key\n"
        "    context_window: 100000\n",
        encoding="utf-8",
    )
    if max_iterations is not None:
        (home / "config.yaml").write_text(f"max_iterations: {max_iterations}\n", encoding="utf-8")


def test_prompt_mode_prints_a_json_result(workspace, fake_model) -> None:
    base_url, _state = fake_model
    _configure(workspace, base_url)

    code, payload, stderr = _birdcode(workspace, "-p", "say hello", "--output", "json")

    assert code == 0, stderr
    assert payload["status"] == "completed" and payload["result"] == "hello"
    assert payload["usage"]["output_tokens"] > 0 and payload["session_id"]


def test_prompt_mode_exits_3_when_a_limit_stops_the_run(workspace, fake_model) -> None:
    base_url, state = fake_model
    state["mode"] = "loop"
    _configure(workspace, base_url, max_iterations=2)

    code, payload, stderr = _birdcode(workspace, "-p", "read a.py", "--output", "json")
    assert code == 3, stderr
    assert payload["status"] == "stopped" and payload["stop_reason"] == "model_calls"
    assert payload["stop_report"]

    code, text, stderr = _birdcode(workspace, "-p", "read a.py")
    assert code == 3
    assert "Traceback" not in stderr
    assert "Stopped (model_calls)" in stderr
