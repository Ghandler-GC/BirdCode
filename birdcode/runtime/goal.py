"""A user-created, persistent goal. Limits apply only when explicitly set."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from birdcode.path_security import secure_atomic_write_text, secure_read_bytes
from birdcode.runtime.turn_evidence import NO_CHANGE, VERIFIED, TurnEvidence


@dataclass
class GoalState:
    text: str
    status: str = "active"
    token_budget: int = 0
    used_tokens: int = 0
    max_rounds: int = 0
    rounds: int = 0
    blocker: str = ""
    blocked_turns: int = 0
    progress: str = ""
    reason: str = ""
    version: int = 1
    # Preserve unresolved work across rounds; an idle round cannot verify it.
    needs_verification: bool = False
    pending_files: list[str] = field(default_factory=list)


LABELS = {"active": "进行中", "paused": "已暂停", "blocked": "已卡住",
          "budget_exhausted": "预算用完", "round_limit": "达到轮数上限", "completed": "已完成"}


class GoalStore:
    def __init__(self, path: Path) -> None:
        self.path = path
        try:
            raw = json.loads(secure_read_bytes(path, root=path.parent))
        except FileNotFoundError:
            raw = None
        self.state = GoalState(**raw) if raw is not None else None
        self._report: tuple[str, str] | None = None
        self._completion_pending = False

    def _save(self) -> None:
        secure_atomic_write_text(self.path, json.dumps(
            asdict(self.state) if self.state else None, ensure_ascii=False
        ), root=self.path.parent)

    def create(self, text: str, *, max_rounds: int = 0, token_budget: int = 0) -> None:
        if not text.strip() or max_rounds < 0 or token_budget < 0:
            raise ValueError("目标不能为空，限制必须为非负整数")
        version = self.state.version + 1 if self.state else 1
        self.state = GoalState(text.strip(), max_rounds=max_rounds,
                               token_budget=token_budget, version=version)
        self._save()

    def clear(self) -> None:
        self.state = None
        self._save()

    def pause(self, reason: str = "用户暂停") -> None:
        if self.state and self.state.status == "active":
            self.state.status, self.state.reason = "paused", reason
            self._save()

    def resume(self) -> None:
        state = self._require()
        if state.status == "completed":
            raise ValueError("目标已经完成，请创建新目标")
        if state.token_budget and state.used_tokens >= state.token_budget:
            raise ValueError("预算已经用完，请重新设置目标和预算")
        if state.max_rounds and state.rounds >= state.max_rounds:
            raise ValueError("已达到轮数上限，请重新设置目标和限制")
        state.status, state.reason, state.blocker, state.blocked_turns = "active", "", "", 0
        self._save()

    def _require(self) -> GoalState:
        if self.state is None:
            raise ValueError("尚未设置目标，请由用户通过 /goal 创建")
        return self.state

    @property
    def should_continue(self) -> bool:
        return self.state is not None and self.state.status == "active"

    def begin_turn(self) -> None:
        self._report = None
        self._completion_pending = False

    def report_progress(self, progress: str) -> None:
        if not progress.strip():
            raise ValueError("请说明本轮实际取得的进展")
        self._report = ("progress", progress.strip())

    def report_blocker(self, reason: str) -> None:
        if not reason.strip():
            raise ValueError("请说明具体卡点")
        self._report = ("blocker", " ".join(reason.split()))

    def request_complete(self, evidence: TurnEvidence | None) -> None:
        state = self._require()
        if state.status != "active":
            raise ValueError("目标不在进行中")
        if (evidence is None or evidence.status not in {NO_CHANGE, VERIFIED}
                or (state.needs_verification and evidence.status != VERIFIED)):
            detail = evidence.summary() if evidence else "未启用本轮证据记录"
            raise ValueError(f"完成证据不足：{detail}。先验证尚未确认的改动。")
        self._completion_pending = True

    def add_usage(self, tokens: int) -> None:
        state = self.state
        if state is None or state.status != "active":
            return
        state.used_tokens += max(0, tokens)
        if state.token_budget and state.used_tokens >= state.token_budget:
            state.status = "budget_exhausted"
            state.reason = "已达到用户设置的 token 预算"
        self._save()

    def finish_turn(self, evidence: TurnEvidence | None) -> None:
        state = self.state
        if state is None:
            return
        state.rounds += 1
        if evidence is not None:
            if evidence.status == VERIFIED:
                state.needs_verification = False
                state.pending_files = []
            elif evidence.status != NO_CHANGE:
                state.needs_verification = True
                state.pending_files = sorted(set(state.pending_files) | set(evidence.changed_files) | set(evidence.other_changed_files))
        if state.status == "active":
            if (self._completion_pending and evidence is not None
                    and evidence.status in {NO_CHANGE, VERIFIED} and not state.needs_verification):
                state.status, state.reason = "completed", "本轮完成证据已核对"
            else:
                report, text = self._report or ("blocker", "本轮未报告实际进展或具体卡点")
                if report == "progress":
                    state.progress, state.blocker, state.blocked_turns = text, "", 0
                else:
                    state.blocked_turns = state.blocked_turns + 1 if state.blocker == text else 1
                    state.blocker = text
                    if state.blocked_turns >= 3:
                        state.status, state.reason = "blocked", text
                if state.status == "active" and state.max_rounds and state.rounds >= state.max_rounds:
                    state.status, state.reason = "round_limit", "已达到用户设置的轮数上限"
        state.version += 1
        self._save()

    def describe(self) -> str:
        if self.state is None:
            return "未设置会话目标"
        s = self.state
        return (f"目标：{s.text}\n状态：{LABELS[s.status]}；已运行 {s.rounds} 轮；"
                f"用量 {s.used_tokens}/{s.token_budget or '不限'}；轮数上限 {s.max_rounds or '不限'}"
                + (f"\n原因：{s.reason}" if s.reason else ""))

    def reminder(self) -> str:
        if not self.should_continue:
            return ""
        s = self._require()
        return (f"<session-goal>\n{self.describe()}\n上一轮进展：{s.progress or '尚未报告'}；"
                f"卡点：{s.blocker or '无'}（连续 {s.blocked_turns} 轮）。\n"
                "继续推进目标。每轮用 GoalUpdate 报告实际进展（progress），或具体且一致的卡点（blocked）。"
                "工具调用次数本身不代表进展；先判断上一轮推进了什么。"
                "只有逐条核对目标且运行验证后才可请求 completed；本轮结束时系统会再次核对证据。"
                "用户插话是新的要求，不得擅自覆盖或恢复被暂停的目标。\n</session-goal>")
