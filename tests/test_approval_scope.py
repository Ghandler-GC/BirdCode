"""An approval covers exactly what the user saw, while it is still current.

Three ways an approval could cover more than the user agreed to:

* "always allow" was stored as a prefix rule, so appending arguments
  (``--force``, another path) to an approved command ran without asking, and
  any allow rule skipped the checks for destructive workspace operations;
* an approval had no lifetime, so a ``git push`` approved a day later pushed
  whatever the branch held by then;
* after a side-effecting call ended with an unknown outcome, the model could
  run the same call again without the user deciding about the repetition.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).parent))
from test_sandboxed_shell_permissions import EnforcedStubBackend, _checker  # noqa: E402

import birdcode.langgraph_runtime.tools as runtime_tools  # noqa: E402
from birdcode.conversation import ConversationManager  # noqa: E402
from birdcode.langgraph_runtime.agent import LangChainRuntimeAgent  # noqa: E402
from birdcode.langgraph_runtime.tools import BirdCodeSecureToolNode, _ToolCall  # noqa: E402
from birdcode.permissions import RuleEngine  # noqa: E402
from birdcode.permissions.rules import parse_exec_policy  # noqa: E402
from birdcode.permissions.unconfirmed import UnconfirmedOperations  # noqa: E402
from birdcode.runtime.events import PermissionAnswer, PermissionRequest, PermissionResponse  # noqa: E402
from birdcode.sandbox.backend import UnsandboxedBackend  # noqa: E402
from birdcode.tools import ToolRegistry  # noqa: E402
from birdcode.tools.base import Tool, ToolResult  # noqa: E402
from birdcode.tools.bash import Bash  # noqa: E402


def _engine(root: Path) -> RuleEngine:
    return RuleEngine(
        project_rules_path=root / ".birdcode" / "rules.yaml",
        local_rules_path=root / ".birdcode" / "permissions.local.yaml",
    )


def _host_checker(root: Path, engine: RuleEngine | None = None):
    checker, _ = _checker(root, backend=UnsandboxedBackend(), rule_engine=engine or _engine(root))
    return checker


def _sandboxed_checker(root: Path, engine: RuleEngine | None = None):
    checker, _ = _checker(root, backend=EnforcedStubBackend(), rule_engine=engine or _engine(root))
    return checker


def _decide(checker, command: str):
    return checker.check(Bash(checker.shell_dialect), {"command": command})


def _always_allow(checker, tool: Tool, arguments: dict[str, Any]) -> None:
    """Persist an approval exactly as the approval prompt's "always" answer does."""
    node = BirdCodeSecureToolNode(ToolRegistry(), permission_checker=checker)
    assert node._persist_approval(tool, _ToolCall("c1", tool.name, arguments), "allow_always", checker) is None


# ── "always allow" covers the approved command only ─────────────────────


@pytest.mark.parametrize(
    ("approved", "extended"),
    [
        ("git commit -m wip", "git commit -m wip --amend"),
        ("python scripts/deploy.py --env staging", "python scripts/deploy.py --env staging --env production"),
        ("curl -X POST https://example.com/api/orders", "curl -X POST https://example.com/api/orders -d @secret.txt"),
    ],
)
def test_always_allow_does_not_cover_appended_arguments(tmp_path: Path, approved: str, extended: str) -> None:
    checker = _host_checker(tmp_path)
    _always_allow(checker, Bash(checker.shell_dialect), {"command": approved})

    assert _decide(checker, approved).effect == "allow"
    assert _decide(checker, extended).effect == "ask"


def test_rules_saved_by_earlier_versions_also_match_exactly(tmp_path: Path) -> None:
    auto_rules = tmp_path / ".birdcode" / "rules" / "auto.rules"
    auto_rules.parent.mkdir(parents=True)
    auto_rules.write_text('prefix_rule(pattern = ["git", "commit", "-m", "wip"], decision = "allow")\n')
    checker = _host_checker(tmp_path)

    assert _decide(checker, "git commit -m wip").effect == "allow"
    assert _decide(checker, "git commit -m wip --amend").effect == "ask"


def test_hand_written_prefix_rules_keep_prefix_matching(tmp_path: Path) -> None:
    rules = tmp_path / ".birdcode" / "rules" / "team.rules"
    rules.parent.mkdir(parents=True)
    rules.write_text('prefix_rule(pattern = ["npm", "test"], decision = "allow")\n')
    checker = _host_checker(tmp_path)

    assert _decide(checker, "npm test -- --watch").effect == "allow"


def test_exact_rules_round_trip_through_the_rules_file() -> None:
    [rule] = parse_exec_policy('prefix_rule(pattern = ["ls"], decision = "allow", exact = True)\n')
    assert rule.exact is True
    assert rule.matches_argv(("ls",)) and not rule.matches_argv(("ls", "-la"))
    with pytest.raises(ValueError):
        parse_exec_policy('prefix_rule(pattern = ["ls"], decision = "allow", exact = "yes")\n')


@pytest.mark.parametrize("make_checker", [_host_checker, _sandboxed_checker])
@pytest.mark.parametrize(
    ("rule", "command"),
    [
        ('["git", "push"]', "git push origin feature --force"),
        ('["git", "push"]', "git push origin feature --delete"),
        ('["rm"]', "rm -rf build"),
        ('["git", "reset"]', "git reset --hard HEAD~3"),
    ],
)
def test_allow_rules_cannot_skip_the_destructive_operation_check(
    tmp_path: Path, make_checker, rule: str, command: str
) -> None:
    rules = tmp_path / ".birdcode" / "rules" / "team.rules"
    rules.parent.mkdir(parents=True)
    rules.write_text(f'prefix_rule(pattern = {rule}, decision = "allow")\n')
    checker = make_checker(tmp_path)

    decision = _decide(checker, command)

    assert decision.effect == "ask"
    assert decision.persistence_allowed is False


def test_without_the_os_sandbox_allow_rules_cannot_reach_outside_the_workspace(tmp_path: Path) -> None:
    rules = tmp_path / ".birdcode" / "rules" / "team.rules"
    rules.parent.mkdir(parents=True)
    rules.write_text('prefix_rule(pattern = ["cp"], decision = "allow")\n')
    checker = _host_checker(tmp_path)

    assert _decide(checker, "cp a.txt b.txt").effect == "allow"
    assert _decide(checker, "cp a.txt /etc/cron.d/job").effect == "ask"
    assert _decide(checker, "cp a.txt ../elsewhere.txt").effect == "ask"


@pytest.mark.parametrize("make_checker", [_host_checker, _sandboxed_checker])
def test_destructive_approvals_are_single_use(tmp_path: Path, make_checker) -> None:
    checker = make_checker(tmp_path)

    decision = _decide(checker, "git push origin main")

    assert decision.effect == "ask"
    assert decision.persistence_allowed is False


class _PathParams(BaseModel):
    file_path: str


class _FakeWrite(Tool):
    name = "WriteFile"
    description = "Pretend to write a file."
    params_model = _PathParams
    category = "write"

    async def execute(self, params: _PathParams) -> ToolResult:
        return ToolResult("written")


def test_always_allow_for_a_path_does_not_turn_into_a_wildcard(tmp_path: Path) -> None:
    checker = _host_checker(tmp_path)
    tool = _FakeWrite()
    _always_allow(checker, tool, {"file_path": "src/[ab].py"})

    assert checker.check(tool, {"file_path": "src/[ab].py"}).effect == "allow"
    assert checker.check(tool, {"file_path": "src/a.py"}).effect == "ask"


# ── approvals expire and stay bound to the commit they were made for ────


class _Command(BaseModel):
    command: str


class _RecordingShell(Tool):
    """Stands in for Bash; ``outcomes`` lists what each call reports."""

    name = "Bash"
    description = "Pretend to run a command."
    params_model = _Command
    category = "command"

    def __init__(self, outcomes: list[str | None] | None = None) -> None:
        self.ran: list[str] = []
        self.outcomes = list(outcomes or [])

    async def execute(self, params: _Command) -> ToolResult:
        self.ran.append(params.command)
        outcome = self.outcomes.pop(0) if self.outcomes else None
        if outcome == "unknown":
            return ToolResult("Error: command timed out; its result is unconfirmed", is_error=True, outcome="unknown")
        return ToolResult("Exit code: 0", exit_code=0)


class _Script:
    def __init__(self, *replies: AIMessage) -> None:
        self.replies = list(replies)
        self.calls: list[list[Any]] = []

    def bind(self, **kwargs):
        return self

    def bind_tools(self, tools, **kwargs):
        return self

    async def ainvoke(self, messages, **kwargs):
        self.calls.append(list(messages))
        reply = self.replies[min(len(self.calls) - 1, len(self.replies) - 1)]
        return reply.model_copy(
            update={"usage_metadata": {"input_tokens": 10, "output_tokens": 1, "total_tokens": 11}}
        )


def _call(command: str, call_id: str) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"id": call_id, "name": "Bash", "args": {"command": command}}])


def _agent(tmp_path: Path, checker, shell: _RecordingShell, *replies: AIMessage) -> LangChainRuntimeAgent:
    registry = ToolRegistry()
    registry.register(shell)
    return LangChainRuntimeAgent(
        model=_Script(*replies),
        registry=registry,
        protocol="anthropic",
        permission_checker=checker,
        checkpointer=InMemorySaver(),
        session_id="approvals",
        work_dir=str(tmp_path),
        completion_check="off",
    )


async def _run(agent: LangChainRuntimeAgent, on_request) -> tuple[list[PermissionRequest], list[ToolMessage]]:
    conversation = ConversationManager()
    conversation.add_user_message("go")
    requests: list[PermissionRequest] = []
    async for event in agent.run(conversation):
        if isinstance(event, PermissionRequest):
            requests.append(event)
            agent.submit_interrupt_response(event.request_id, on_request(event))
    state = await agent.get_state()
    return requests, [m for m in state["messages"] if isinstance(m, ToolMessage)]


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True)


def _repo(path: Path) -> None:
    _git(path, "init", "-q")
    _git(path, "config", "user.email", "t@example.invalid")
    _git(path, "config", "user.name", "t")
    (path / "a.txt").write_text("1")
    _git(path, "add", ".")
    _git(path, "commit", "-qm", "one")


class _Clock:
    def __init__(self) -> None:
        self.now = 1_000_000.0

    def __call__(self) -> float:
        return self.now


@pytest.mark.asyncio
async def test_an_approval_given_after_it_expired_does_not_run(tmp_path: Path, monkeypatch) -> None:
    clock = _Clock()
    monkeypatch.setattr(runtime_tools, "_wall_clock", clock)
    shell = _RecordingShell()
    checker = _host_checker(tmp_path)
    agent = _agent(tmp_path, checker, shell, _call("git push origin feature", "c1"), AIMessage(content="ok"))

    def late_approval(request: PermissionRequest):
        clock.now += checker.approval_ttl_seconds + 1
        return PermissionResponse.ALLOW

    requests, results = await _run(agent, late_approval)

    assert len(requests) == 1
    assert shell.ran == []
    assert "审批已过期" in str(results[0].content)


@pytest.mark.asyncio
async def test_a_push_approval_is_void_when_the_commit_changed(tmp_path: Path) -> None:
    _repo(tmp_path)
    shell = _RecordingShell()
    agent = _agent(tmp_path, _host_checker(tmp_path), shell, _call("git push origin HEAD", "c1"), AIMessage(content="ok"))

    def commit_then_approve(request: PermissionRequest):
        (tmp_path / "a.txt").write_text("2")
        _git(tmp_path, "commit", "-qam", "two")
        return PermissionResponse.ALLOW

    requests, results = await _run(agent, commit_then_approve)

    assert shell.ran == []
    assert "提交已变化" in str(results[0].content)


@pytest.mark.asyncio
async def test_a_current_push_approval_runs(tmp_path: Path) -> None:
    _repo(tmp_path)
    shell = _RecordingShell()
    agent = _agent(tmp_path, _host_checker(tmp_path), shell, _call("git push origin HEAD", "c1"), AIMessage(content="ok"))

    requests, _results = await _run(agent, lambda request: PermissionResponse.ALLOW)

    assert len(requests) == 1 and requests[0].allow_always is False
    assert shell.ran == ["git push origin HEAD"]


def test_approval_ttl_is_configurable_and_projects_only_shorten_it() -> None:
    from birdcode.config import AppConfig, ConfigError, _merge_config
    from birdcode.validator import validate_positive_int_field

    assert validate_positive_int_field(600, "approval_ttl_seconds") == 600
    with pytest.raises(ConfigError):
        validate_positive_int_field(0, "approval_ttl_seconds")
    user = AppConfig(providers=[], approval_ttl_seconds=1800)
    longer = AppConfig(providers=[], approval_ttl_seconds=7200, approval_ttl_seconds_explicit=True)
    shorter = AppConfig(providers=[], approval_ttl_seconds=300, approval_ttl_seconds_explicit=True)
    assert _merge_config(user, longer).approval_ttl_seconds == 1800
    user = AppConfig(providers=[], approval_ttl_seconds=1800)
    assert _merge_config(user, shorter).approval_ttl_seconds == 300


# ── after an unknown outcome, the same operation needs the user ─────────


@pytest.mark.asyncio
async def test_repeating_an_operation_whose_outcome_is_unknown_asks_first(tmp_path: Path) -> None:
    shell = _RecordingShell(outcomes=["unknown", None, None])
    checker = _sandboxed_checker(tmp_path)
    agent = _agent(
        tmp_path,
        checker,
        shell,
        _call("make deploy ENV=staging", "c1"),
        _call("make  ENV=staging deploy", "c2"),  # the same operation, written differently
        _call("make deploy ENV=staging", "c3"),
        AIMessage(content="done"),
    )

    requests, _results = await _run(agent, lambda request: PermissionResponse.ALLOW)

    # Only the repetition right after the unknown outcome asks; once the user
    # approved it and it finished normally, the operation is settled again.
    assert len(requests) == 1
    assert "结果未确认" in requests[0].description
    assert requests[0].allow_always is False
    assert len(shell.ran) == 3


@pytest.mark.asyncio
async def test_a_rejected_repetition_does_not_run(tmp_path: Path) -> None:
    shell = _RecordingShell(outcomes=["unknown"])
    agent = _agent(
        tmp_path,
        _sandboxed_checker(tmp_path),
        shell,
        _call("make deploy", "c1"),
        _call("make deploy", "c2"),
        AIMessage(content="stopped"),
    )

    requests, results = await _run(agent, lambda request: PermissionResponse.DENY)

    assert len(requests) == 1
    assert shell.ran == ["make deploy"]
    assert "Permission denied" in str(results[-1].content)


@pytest.mark.asyncio
async def test_a_rejection_with_feedback_tells_the_model_what_to_do(tmp_path: Path) -> None:
    shell = _RecordingShell(outcomes=["unknown"])
    agent = _agent(
        tmp_path,
        _sandboxed_checker(tmp_path),
        shell,
        _call("make deploy", "c1"),
        _call("make deploy", "c2"),
        AIMessage(content="stopped"),
    )

    requests, results = await _run(
        agent,
        lambda request: PermissionAnswer(
            PermissionResponse.DENY, "deploy to staging only, never production"
        ),
    )

    assert len(requests) == 1
    assert shell.ran == ["make deploy"]
    rejected = str(results[-1].content)
    assert rejected.startswith("Permission denied")
    assert "deploy to staging only, never production" in rejected


@pytest.mark.asyncio
async def test_an_unattended_rejection_does_not_claim_the_user_rejected_it(tmp_path: Path) -> None:
    # -p runs and background agents answer approvals themselves; the model
    # must learn that nobody could approve, not that the user said no.
    shell = _RecordingShell(outcomes=["unknown"])
    agent = _agent(
        tmp_path,
        _sandboxed_checker(tmp_path),
        shell,
        _call("make deploy", "c1"),
        _call("make deploy", "c2"),
        AIMessage(content="stopped"),
    )

    await agent.run_to_completion("go")

    state = await agent.get_state()
    rejected = str([m for m in state["messages"] if isinstance(m, ToolMessage)][-1].content)
    assert shell.ran == ["make deploy"]
    assert rejected.startswith("Permission denied")
    assert "no one can approve it" in rejected
    assert "user" not in rejected.split(";", 1)[0]
    assert "cancelled by user" not in rejected and "user rejected" not in rejected


def test_unconfirmed_operations_survive_a_restart_and_ignore_read_only_commands(tmp_path: Path) -> None:
    path = tmp_path / "unconfirmed.json"
    shell = Bash("bash")
    operations = UnconfirmedOperations(path)
    operations.record(shell, {"command": "git push --force origin feature"}, "unknown")
    operations.record(shell, {"command": "ls -la"}, "unknown")

    reloaded = UnconfirmedOperations(path)
    assert reloaded.contains(shell, {"command": "git push origin feature --force"})
    assert not reloaded.contains(shell, {"command": "ls -la"})

    reloaded.record(shell, {"command": "git push origin feature --force"}, None)
    assert not UnconfirmedOperations(path).contains(shell, {"command": "git push --force origin feature"})
