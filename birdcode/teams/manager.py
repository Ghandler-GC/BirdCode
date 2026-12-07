from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from birdcode.locking import DEFAULT_LOCK_TIMEOUT, SidecarLock, state_ownership_lock

from birdcode.path_security import ensure_no_link_components, ensure_secure_directory
from birdcode.teams.backend_detect import detect_backend
from birdcode.teams.mailbox import (
    Mailbox,
    consume_messages,
    create_message,
    operation_message_id,
)
from birdcode.teams.models import (
    AgentTeam,
    BackendType,
    TeammateInfo,
    TeammateState,
    resolve_team_dir,
    unique_team_name,
)
from birdcode.teams.progress import TeammateProgress
from birdcode.teams.registry import AgentNameRegistry
from birdcode.teams.shared_task import (
    DEAD_END_STATUSES,
    SharedTask,
    SharedTaskStore,
    describe_overlaps,
)
from birdcode.teams.spawn_inprocess import InProcessTeammateHandle


# Teammate reports reach the lead between turns, never during a sleep.
TEAMMATE_SHUTDOWN_GRACE_S = 5.0


@dataclass
class _BoardView:
    board: list[tuple[SharedTask, list[SharedTask]]]
    dispatchable: list[SharedTask] = field(default_factory=list)
    running: list[SharedTask] = field(default_factory=list)
    stuck: list[tuple[SharedTask, list[SharedTask]]] = field(default_factory=list)
    unstaffed: list[SharedTask] = field(default_factory=list)
    # Idle teammates whose next task is already set but still waiting.
    reserved: dict[str, list[str]] = field(default_factory=dict)
    idle: list[TeammateInfo] = field(default_factory=list)

LEAD_WAIT_HINT = (
    "派完就结束这一轮回复：队友每次汇报都会带着任务板快照自动唤醒你。"
    "不要用 sleep 或反复 TaskList 等待。"
)
log = logging.getLogger(__name__)


class TeamError(Exception):
    pass


class TeamManager:
    def __init__(self, worktree_manager: Any = None, trace_manager: Any = None) -> None:
        self._teams: dict[str, AgentTeam] = {}
        self._task_stores: dict[str, SharedTaskStore] = {}
        self._mailboxes: dict[str, Mailbox] = {}
        self._inprocess_handles: dict[str, InProcessTeammateHandle] = {}
        self._pane_ids: dict[str, str] = {}  # agent_id -> pane_id (tmux/iterm2)
        self._detected_backend: BackendType | None = None
        self._worktree_manager = worktree_manager
        self._trace_manager = trace_manager
        self._teammate_team_map: dict[str, str] = {}  # agent_id -> team_name
        self._ownerships: dict[str, SidecarLock] = {}
        # How long TeamDelete waits for teammates to stop on their own.
        self.shutdown_grace_s = TEAMMATE_SHUTDOWN_GRACE_S
        # Whether the lead's current turn was started by the user (not by a
        # team notification). Only a user turn may reopen a paused plan.
        self.user_turn_active = False

    def has_live_panes(self) -> bool:
        return self.live_pane_member_count() > 0

    def live_pane_member_count(self) -> int:
        """Live teammates in their own terminal pane: separate processes that
        the task manager does not track."""
        return sum(
            1
            for team in self._teams.values()
            for member in team.members
            if member.is_reachable and member.backend_type != BackendType.IN_PROCESS.value
        )

    def detect_backend(
        self,
        teammate_mode: str = "",
        is_interactive: bool = True,
    ) -> BackendType:
        if self._detected_backend is None:
            self._detected_backend = detect_backend(teammate_mode, is_interactive)
        return self._detected_backend

    def create_team(
        self,
        name: str,
        lead_agent_id: str,
        description: str = "",
        teammate_mode: str = "",
        is_interactive: bool = True,
    ) -> AgentTeam:
        backend = self.detect_backend(teammate_mode, is_interactive)
        while True:
            slug = unique_team_name(name)
            team_dir = resolve_team_dir(slug)
            try:
                ownership = state_ownership_lock(team_dir / "config.json", timeout=0).acquire()
            except TimeoutError:
                # Reserve the next name without touching another owner's team.
                name = slug + "-2"
                continue
            if team_dir.exists():
                ownership.close()
                continue
            break
        try:
            return self._create_owned(slug, team_dir, ownership, lead_agent_id, description, backend)
        except BaseException:
            ownership.close()
            raise

    def _create_owned(
        self, slug: str, team_dir: Path, ownership: SidecarLock,
        lead_agent_id: str, description: str, backend: BackendType,
    ) -> AgentTeam:
        ensure_secure_directory(team_dir, root=Path.home())

        config_path = str(team_dir / "config.json")
        team = AgentTeam(
            name=slug,
            lead_agent_id=lead_agent_id,
            config_path=config_path,
            description=description,
            _ownership=ownership,
        )
        team.save()

        task_store = SharedTaskStore(team_dir / "tasks.json")
        task_store.init_empty()

        mailbox_dir = team_dir / "mailbox"
        ensure_secure_directory(mailbox_dir, root=Path.home())
        mailbox = Mailbox(mailbox_dir)

        self._teams[slug] = team
        self._task_stores[slug] = task_store
        self._mailboxes[slug] = mailbox
        self._ownerships[slug] = ownership

        log.info("Created team '%s' at %s (backend=%s)", slug, team_dir, backend.value)
        return team

    def get_team(
        self, name: str, *, recover_orphans: bool = True
    ) -> AgentTeam | None:
        if name in self._teams:
            return self._teams[name]
        team_dir = resolve_team_dir(name)
        config_path = team_dir / "config.json"
        if config_path.exists():
            ownership = None
            if recover_orphans:
                try:
                    ownership = state_ownership_lock(config_path, timeout=DEFAULT_LOCK_TIMEOUT).acquire()
                except TimeoutError as error:
                    raise TeamError(f"Team '{name}' is owned by another manager") from error
            try:
                team = AgentTeam.load(str(config_path), ownership=ownership)
            except BaseException:
                if ownership is not None:
                    ownership.close()
                raise
            changed = False
            for member in team.members:
                self._teammate_team_map[member.agent_id] = name
                AgentNameRegistry.instance().register(member.name, member.agent_id)
                if recover_orphans and member.is_reachable:
                    member.set_state(TeammateState.ORPHANED)
                    changed = True
                if member.backend_handle:
                    self._pane_ids[member.agent_id] = member.backend_handle
            if changed:
                try:
                    team.save()
                except BaseException:
                    if ownership is not None:
                        ownership.close()
                    raise
            self._teams[name] = team
            if ownership is not None:
                self._ownerships[name] = ownership
            return team
        return None

    @staticmethod
    def _require_owner(team: AgentTeam) -> None:
        if team._read_only:
            raise TeamError("Read-only team manager cannot modify or delete the team")
        if team._ownership is not None:
            team._ownership.assert_owned()

    def get_task_store(self, team_name: str) -> SharedTaskStore | None:
        if team_name in self._task_stores:
            return self._task_stores[team_name]
        team_dir = resolve_team_dir(team_name)
        tasks_path = team_dir / "tasks.json"
        if tasks_path.exists():
            store = SharedTaskStore(tasks_path)
            self._task_stores[team_name] = store
            return store
        return None

    def get_mailbox(self, team_name: str) -> Mailbox | None:
        if team_name in self._mailboxes:
            return self._mailboxes[team_name]
        team_dir = resolve_team_dir(team_name)
        mailbox_dir = team_dir / "mailbox"
        if mailbox_dir.exists():
            mailbox = Mailbox(mailbox_dir)
            self._mailboxes[team_name] = mailbox
            return mailbox
        return None

    def resolve_recipient(self, team_name: str, name_or_id: str) -> str | None:
        """Resolve a recipient without consulting identities from other teams."""
        team = self.get_team(team_name)
        if team is None:
            return None
        if name_or_id in {"lead", team.lead_agent_id}:
            return team.lead_agent_id
        member = team.get_member(name_or_id)
        return member.agent_id if member is not None else None

    def mark_turn_source(self, *, user: bool) -> None:
        self.user_turn_active = user

    def lead_team_names(self) -> list[str]:
        """Teams this process leads (owns and may modify)."""
        return [name for name, team in self._teams.items() if not team._read_only]

    def resolve_lead_team(self, team_name: str = "") -> tuple[str | None, str]:
        """Pick the team a lead-side tool acts on; return (name, error)."""
        names = self.lead_team_names()
        if team_name:
            if team_name in names:
                return team_name, ""
            listed = "、".join(names) if names else "无"
            return None, f"你没有领导名为 '{team_name}' 的团队。当前团队：{listed}。"
        if not names:
            return None, "还没有团队。先用 TeamCreate 建团队，再在任务板上安排任务。"
        if len(names) > 1:
            return None, f"你同时领导多个团队：{'、'.join(names)}。请用 team_name 指明是哪一个。"
        return names[0], ""

    def notify_assignment(
        self, team_name: str, task: SharedTask, by: str, *, operation_key: str = ""
    ) -> str:
        """Wake the assignee of a task that can start now; return a note for the caller.

        Teammates only read their mailbox when idle, never the task board, so
        without this message an assignment would sit unnoticed. With an
        *operation_key* the notice is that operation's message: repeating the
        operation does not notify the assignee twice.
        """
        assignee = task.assignee
        if not assignee or assignee in {by, "lead"} or task.status != "pending":
            return ""
        store = self.get_task_store(team_name)
        team = self.get_team(team_name)
        if store is None or team is None:
            return ""
        unmet = store.unmet_prerequisites(task.id)
        if unmet:
            waiting = "、".join(f"[{t.id}]" for t in unmet)
            return f"{assignee} 会在前置任务 {waiting} 完成后自动收到通知。"
        member = team.get_member(assignee)
        if member is None:
            return (
                f"队友 {assignee} 还不存在。用 Agent(team_name='{team_name}', name='{assignee}') "
                "启动它，并在 prompt 里让它先用 TaskList 看分配给自己的任务。"
            )
        if not member.is_reachable:
            return f"队友 {assignee} 当前是 {member.state.value}，收不到任务；请改派给其他队友。"
        mailbox = self.get_mailbox(team_name)
        if mailbox is None:
            return ""
        mailbox.write(
            member.agent_id,
            create_message(
                from_agent=by or "lead",
                to_agent=member.agent_id,
                content=(
                    f"{by or 'lead'} 把任务 [{task.id}] {task.title} 分配给了你。"
                    "用 TaskGet 看详情，用 TaskClaim 认领后开始做；做完用 TaskUpdate 标为 "
                    "completed，做不了就标为 failed 并在 error 里写明原因。"
                ),
                summary=f"task {task.id} assigned",
                message_id=(
                    operation_message_id(operation_key, "assignment", member.agent_id)
                    if operation_key
                    else None
                ),
                operation_key=operation_key,
            ),
        )
        self.wake_member(member.agent_id)
        return f"已通知 {assignee}。"

    def notify_reassigned_away(
        self, team_name: str, task: SharedTask, former: str, by: str
    ) -> str:
        """Tell the former owner of a running task that it was moved and to stop.

        The board already refuses the former owner's later updates; this
        message is what keeps it from going on editing files for the task.
        """
        team = self.get_team(team_name)
        mailbox = self.get_mailbox(team_name)
        member = team.get_member(former) if team is not None else None
        if member is None or mailbox is None or not member.is_reachable:
            return ""
        new_owner = task.assignee or "（暂无负责人）"
        mailbox.write(
            member.agent_id,
            create_message(
                from_agent=by or "lead",
                to_agent=member.agent_id,
                content=(
                    f"{by or 'lead'} 把你正在做的任务 [{task.id}] {task.title} 改派给了 {new_owner}，"
                    "你不再负责它。请停止这个任务的工作，不要再修改相关文件或提交它的结果；"
                    "如果已经改过文件，回复说明改了哪些。"
                ),
                summary=f"task {task.id} reassigned",
            ),
        )
        self.wake_member(member.agent_id)
        return f"已通知原负责人 {member.name} 停止该任务。"

    def release_dependents(
        self, team_name: str, task_id: str, by: str
    ) -> list[tuple[SharedTask, str]]:
        """After ``task_id`` completes, wake the owners of tasks it unblocked.

        Returns each released task with the note from notifying its owner.
        """
        store = self.get_task_store(team_name)
        if store is None:
            return []
        return [
            (task, self.notify_assignment(team_name, task, by))
            for task in store.released_by(task_id)
        ]

    def wake_member(self, agent_id: str) -> None:
        """Nudge a pane teammate so it reads its mailbox; in-process ones poll."""
        pane_id = self.get_pane_id(agent_id)
        if pane_id is None:
            return
        try:
            from birdcode.teams.spawn_tmux import send_keys_to_pane

            send_keys_to_pane(pane_id, "")
        except Exception:
            pass

    def _board_view(self, team: AgentTeam, store: SharedTaskStore) -> _BoardView:
        """Sort the board into what the lead can act on and what is in flight."""
        view = _BoardView(board=store.board())

        def owner(task: SharedTask) -> TeammateInfo | None:
            return team.get_member(task.assignee) if task.assignee else None

        busy_owners: set[str] = set()
        for task, unmet in view.board:
            member = owner(task)
            if task.status == "in_progress":
                view.running.append(task)
                if member is not None:
                    busy_owners.add(member.agent_id)
            elif task.status == "pending":
                dead = [t for t in unmet if t.status in DEAD_END_STATUSES]
                if dead:
                    view.stuck.append((task, dead))
                elif task.assignee and member is None:
                    # Assigned to a teammate the lead has not spawned yet,
                    # whether or not the task can start already.
                    view.unstaffed.append(task)
                elif unmet:
                    if member is not None:
                        view.reserved.setdefault(member.agent_id, []).append(f"[{task.id}]")
                elif not task.assignee or (member is not None and not member.is_reachable):
                    view.dispatchable.append(task)
                else:
                    busy_owners.add(member.agent_id)
        view.idle = [
            m for m in team.members
            if m.state is TeammateState.IDLE and m.agent_id not in busy_owners
        ]
        return view

    def lead_handoff_reason(self, lead_agent_id: str) -> str:
        """Why the lead should end its turn now, or "" when it should go on.

        True once nothing that can start is left undispatched and a teammate
        is working or has an assignment it has not picked up: from then on
        the lead can only wait, and teammate reports wake it up. Never while
        a report is waiting, a task is stuck or unstaffed, or during review.
        """
        in_flight: list[str] = []
        for name, team in self._teams.items():
            if team._read_only or team.lead_agent_id != lead_agent_id:
                continue
            mailbox = self.get_mailbox(name)
            store = self.get_task_store(name)
            if mailbox is not None and mailbox.read(team.lead_agent_id):
                return ""
            if store is None or not store.plan().is_open:
                continue
            view = self._board_view(team, store)
            if view.dispatchable or view.stuck or view.unstaffed:
                return ""
            working = [
                m for m in team.members
                if m.is_busy
                or (mailbox is not None and m.is_reachable and mailbox.read(m.agent_id))
            ]
            if not working:
                continue
            tasks = "、".join(f"[{t.id}] {t.title}（{t.assignee}）" for t in view.running)
            in_flight.append(
                f"团队 {name}：" + (f"进行中 {tasks}" if tasks else "")
                + ("；" if tasks else "")
                + "正在工作的队友 " + "、".join(m.name for m in working)
            )
        return "\n".join(in_flight)

    def dispatch_snapshot(self, team_name: str) -> str:
        """What the lead can hand out now: ready tasks, idle teammates, dead ends."""
        team = self.get_team(team_name)
        store = self.get_task_store(team_name)
        if team is None or store is None:
            return ""
        plan = store.plan()
        if plan.status == "accepted":
            return (
                "任务板：团队目标已验收通过，不要再派发任务。还没做的话就汇总结果回复用户。"
                "队友保留并带着各自的上下文，等用户提出新需求时再复用。"
            )
        if plan.status == "needs_user":
            return (
                f"任务板：验收已失败 {plan.review_failures} 次，计划已暂停。不要再派发任务；"
                "把失败原因和当前进展告诉用户，等用户决定。"
            )
        view = self._board_view(team, store)
        if not view.board:
            return ""
        dispatchable, running, stuck, reserved = (
            view.dispatchable, view.running, view.stuck, view.reserved
        )
        if not (dispatchable or running or stuck or view.unstaffed) and not any(
            task.status in ("pending", "blocked") for task, _unmet in view.board
        ):
            return self._review_prompt(plan)

        def tasks(items: list[SharedTask]) -> str:
            return "、".join(f"[{t.id}] {t.title}" for t in items) or "无"

        lines = [
            f"任务板快照——可派发：{tasks(dispatchable)}",
            "进行中："
            + ("、".join(f"[{t.id}] {t.title}（{t.assignee}）" for t in running) or "无"),
            "空闲队友："
            + (
                "、".join(
                    f"{m.name} ({m.agent_type})"
                    + (
                        f"（已排 {'、'.join(reserved[m.agent_id])}，等前置任务）"
                        if m.agent_id in reserved
                        else ""
                    )
                    for m in view.idle
                )
                or "无"
            ),
        ]
        if view.unstaffed:
            lines.append(
                "已分配但队友还没启动："
                + "、".join(f"[{t.id}] {t.title}（{t.assignee}）" for t in view.unstaffed)
                + "。用 Agent(team_name=..., name=...) 启动它们，或改派给现有队友。"
            )
        overlaps = describe_overlaps(store.write_overlaps())
        if overlaps:
            lines.append(
                "改动范围重叠（可能同时进行）："
                + "；".join(overlaps)
                + "。考虑合并、用 blocked_by 排先后，或确认改的是互不相干的部分。"
            )
        if stuck:
            lines.append(
                "受阻（前置任务失败或取消，需要调整计划）："
                + "、".join(
                    f"[{t.id}] {t.title} ← " + "、".join(f"[{d.id}] {d.title}（{d.status}）" for d in dead)
                    for t, dead in stuck
                )
            )
        if dispatchable:
            lines.append(
                "请在这一轮把可派发任务一次分给合适的空闲队友（每个任务调用一次 TaskUpdate 设置 "
                "assignee）；没有合适的队友就用 Agent 新开一个。"
            )
        if dispatchable or running or reserved:
            lines.append(LEAD_WAIT_HINT)
        return "\n".join(lines)

    @staticmethod
    def _review_prompt(plan: Any) -> str:
        criteria = plan.acceptance or "（没有写验收标准，按用户最初的要求检查）"
        lines = [
            "任务板：所有任务都已结束（completed、failed 或 cancelled），进入验收。",
            f"目标：{plan.goal or '（未写）'}",
            f"验收标准：{criteria}",
            "请对照验收标准检查结果：可以自己读代码、跑测试，也可以派 Verification 队友去验证。"
            "然后用 TeamReview 记录结论：通过就 passed=true；不通过就 passed=false 并在 findings "
            "写明问题，再新增修复任务并派发。",
        ]
        if plan.review_failures:
            lines.append(
                f"已失败 {plan.review_failures}/{plan.max_review_failures} 次，"
                f"达到 {plan.max_review_failures} 次后计划会暂停，交给用户决定。"
            )
        return "\n".join(lines)

    def register_member(
        self,
        team_name: str,
        member: TeammateInfo,
    ) -> None:
        team = self.get_team(team_name)
        if team is None:
            raise TeamError(f"Team '{team_name}' not found")
        self._require_owner(team)
        team.add_member(member)
        team.save()

        AgentNameRegistry.instance().register(member.name, member.agent_id)
        self._teammate_team_map[member.agent_id] = team_name
        log.info(
            "Registered member '%s' (agent=%s) in team '%s'",
            member.name,
            member.agent_id,
            team_name,
        )

    def set_member_idle(self, team_name: str, member_name: str) -> None:
        team = self.get_team(team_name)
        if team is None:
            return
        self._require_owner(team)
        if team.set_member_state(member_name, TeammateState.IDLE):
            team.save()

    def set_member_running(self, agent_id: str) -> None:
        resolved = self._member_for_agent(agent_id)
        if resolved is None:
            return
        team, member = resolved
        member.set_state(TeammateState.RUNNING)
        member.last_heartbeat = time.time()
        team.save()

    def on_teammate_turn_completed(
        self,
        agent_id: str,
        result: str,
        *,
        turn_name: str = "",
    ) -> None:
        resolved = self._member_for_agent(agent_id)
        if resolved is None:
            return
        team, member = resolved
        member.set_state(TeammateState.IDLE)
        member.current_turn_id = ""
        member.last_heartbeat = time.time()
        team.save()
        self._write_teammate_event(
            team,
            member,
            event_type="turn_completed",
            result=result,
            summary=f"{turn_name or member.name} completed",
        )

    def on_teammate_failed(self, agent_id: str, error: str) -> None:
        resolved = self._member_for_agent(agent_id)
        if resolved is None:
            return
        team, member = resolved
        member.set_state(TeammateState.FAILED)
        member.current_turn_id = ""
        member.last_heartbeat = time.time()
        team.save()
        self._fail_member_tasks(team, member, error)
        self._write_teammate_event(
            team,
            member,
            event_type="turn_failed",
            result=error,
            summary=f"{member.name} failed",
        )

    def on_teammate_stopped(self, agent_id: str) -> None:
        resolved = self._member_for_agent(agent_id)
        if resolved is None:
            return
        team, member = resolved
        member.set_state(TeammateState.STOPPED)
        member.current_turn_id = ""
        member.last_heartbeat = time.time()
        team.save()

    def _member_for_agent(
        self, agent_id: str
    ) -> tuple[AgentTeam, TeammateInfo] | None:
        team_name = self.get_team_for_teammate(agent_id)
        if team_name is None:
            return None
        team = self.get_team(team_name)
        if team is None:
            return None
        member = team.get_member(agent_id)
        if member is None:
            return None
        self._require_owner(team)
        return team, member

    def _write_teammate_event(
        self,
        team: AgentTeam,
        member: TeammateInfo,
        *,
        event_type: str,
        result: str,
        summary: str,
    ) -> None:
        mailbox = self.get_mailbox(team.name)
        if mailbox is None:
            return
        mailbox.write(
            team.lead_agent_id,
            create_message(
                from_agent=member.name,
                to_agent=team.lead_agent_id,
                content=result,
                summary=summary,
                message_type="teammate_event",
                metadata={
                    "event_type": event_type,
                    "agent_id": member.agent_id,
                    "result": result,
                },
            ),
        )

    def register_inprocess_handle(
        self, agent_id: str, handle: InProcessTeammateHandle | Any
    ) -> None:
        self._inprocess_handles[agent_id] = handle

    def register_pane_id(self, agent_id: str, pane_id: str) -> None:
        self._pane_ids[agent_id] = pane_id
        resolved = self._member_for_agent(agent_id)
        if resolved is not None:
            team, member = resolved
            member.backend_handle = pane_id
            team.save()

    def get_pane_id(self, agent_id: str) -> str | None:
        return self._pane_ids.get(agent_id)

    async def delete_team(self, team_name: str) -> None:
        team = self.get_team(team_name)
        if team is None:
            raise TeamError(f"Team '{team_name}' not found")
        self._require_owner(team)

        active = team.active_members()
        if active:
            names = ", ".join(m.name for m in active)
            raise TeamError(f"Cannot delete team: active members: {names}")

        dirty: list[str] = []
        for member in team.members:
            if member.worktree_path and not await self._worktree_is_clean(
                member.worktree_path
            ):
                dirty.append(member.name)
        if dirty:
            raise TeamError(
                "Cannot delete team: worktrees have changes or new commits: "
                + ", ".join(dirty)
            )

        await self._request_shutdown(team)
        for member in list(team.members):
            await self._stop_member(team, member)
        for member in team.members:
            await self._forget_member_history(member)

        for member in list(team.members):
            if member.worktree_path and not await self._cleanup_worktree(
                member.worktree_path
            ):
                raise TeamError(
                    f"Cannot delete team: worktree cleanup failed: {member.name}"
                )
            if member.worktree_path:
                member.worktree_path = ""
                team.save()

        team_dir = resolve_team_dir(team_name)
        try:
            self._remove_dir(team_dir)
        except (OSError, ValueError) as error:
            raise TeamError(f"Cannot delete team directory: {error}") from error

        for member in team.members:
            AgentNameRegistry.instance().unregister(member.name)
            self._inprocess_handles.pop(member.agent_id, None)
            self._pane_ids.pop(member.agent_id, None)
            self._teammate_team_map.pop(member.agent_id, None)
            if self._trace_manager:
                self._trace_manager.remove(member.agent_id)

        self._teams.pop(team_name, None)
        self._task_stores.pop(team_name, None)
        self._mailboxes.pop(team_name, None)
        ownership = self._ownerships.pop(team_name, None)
        team._read_only = True
        team._ownership = None
        if ownership is not None:
            ownership.close()

        log.info("Deleted team '%s'", team_name)

    def close(self) -> None:
        """Release configuration ownership even when a team cannot be deleted."""
        for name, ownership in list(self._ownerships.items()):
            team = self._teams.get(name)
            if team is not None:
                team._read_only = True
                team._ownership = None
            ownership.close()
        self._ownerships.clear()
        self._teams.clear()

    def get_team_for_teammate(self, agent_id: str) -> str | None:
        if agent_id in self._teammate_team_map:
            return self._teammate_team_map[agent_id]
        for name, team in self._teams.items():
            for m in team.members:
                if m.agent_id == agent_id:
                    return name
        return None

    def drain_lead_mailbox(self) -> list[str]:
        notes: list[str] = []
        for team_name in list(self._teams.keys()):
            team = self.get_team(team_name)
            if team is None or team._read_only:
                continue
            mailbox = self.get_mailbox(team_name)
            if mailbox is None:
                continue
            with consume_messages(mailbox, team.lead_agent_id) as msgs:
                if not msgs:
                    continue
                parts = [f'<team-notification team="{team_name}">']
                for m in msgs:
                    if m.message_type == "teammate_event":
                        self._apply_teammate_event(team, m.metadata)
                        result = str(m.metadata.get("result", m.content))
                        event_type = str(m.metadata.get("event_type", "teammate_event"))
                        parts.append(
                            f"from={m.from_agent} event={event_type}: {result}"
                        )
                        if event_type == "turn_failed":
                            note = self._failed_tasks_note(team, m.metadata, result)
                            if note:
                                parts.append(note)
                    else:
                        parts.append(f"from={m.from_agent}: {m.content}")
                snapshot = self.dispatch_snapshot(team_name)
                if snapshot:
                    parts.append(snapshot)
                parts.append("</team-notification>")
                notes.append("\n".join(parts))
        return notes

    def _apply_teammate_event(
        self, team: AgentTeam, metadata: dict[str, Any]
    ) -> None:
        agent_id = str(metadata.get("agent_id", ""))
        member = team.get_member(agent_id)
        if member is None:
            return
        event_type = str(metadata.get("event_type", ""))
        state = {
            "ready": TeammateState.IDLE,
            "turn_started": TeammateState.RUNNING,
            "turn_completed": TeammateState.IDLE,
            "turn_failed": TeammateState.FAILED,
            "worker_stopped": TeammateState.STOPPED,
        }.get(event_type)
        if state is None:
            return
        member.set_state(state)
        member.last_heartbeat = time.time()
        if state is not TeammateState.RUNNING:
            member.current_turn_id = ""
        team.save()

    def _fail_member_tasks(self, team: AgentTeam, member: TeammateInfo, error: str) -> None:
        """Mark the unfinished tasks a failed teammate owned as failed."""
        store = self.get_task_store(team.name)
        if store is None:
            return
        reason = f"负责的队友 {member.name} 失败：{error.strip()[:300]}"
        try:
            store.fail_assigned({member.name, member.agent_id}, reason)
        except (OSError, ValueError) as exc:
            log.warning("Unable to mark tasks of %s failed: %s", member.name, exc)

    def _failed_tasks_note(self, team: AgentTeam, metadata: dict[str, Any], error: str) -> str:
        """Tell the lead which tasks a failed teammate left behind.

        Pane teammates run in their own process and only report the event, so
        their tasks are marked here, when the lead reads it.
        """
        member = team.get_member(str(metadata.get("agent_id", "")))
        store = self.get_task_store(team.name)
        if member is None or store is None:
            return ""
        self._fail_member_tasks(team, member, error)
        owners = {member.name, member.agent_id}
        failed = [task for task in store.list_tasks(status="failed") if task.assignee in owners]
        if not failed:
            return ""
        listed = "、".join(f"[{task.id}] {task.title}" for task in failed)
        return (
            f"任务板上 {member.name} 负责的未完成任务已标为 failed：{listed}。"
            "其他队友读任务板时能看到失败原因，并可用 TaskClaim 接手重试。"
        )

    def get_all_teammate_progress(self) -> list[TeammateProgress]:
        """Collect progress objects attached to every registered teammate."""
        results: list[TeammateProgress] = []
        for team in self._teams.values():
            for member in team.members:
                if hasattr(member, "progress") and member.progress is not None:
                    results.append(member.progress)
        return results

    def on_teammate_completed(self, agent_id: str) -> None:
        self.on_teammate_stopped(agent_id)

    def has_running_members(self) -> bool:
        return any(member.is_busy for team in self._teams.values() for member in team.members)

    def has_pending_work(self) -> bool:
        """A teammate is working or has a message it has not picked up yet.

        Right after the lead assigns a task the teammate is still idle until
        it polls its mailbox, so busy states alone would look like no work.
        """
        for name, team in self._teams.items():
            mailbox = self._mailboxes.get(name)
            for member in team.members:
                if member.is_busy:
                    return True
                if mailbox is not None and member.is_reachable and mailbox.read(member.agent_id):
                    return True
        return False

    async def _request_shutdown(self, team: AgentTeam) -> None:
        """Ask idle teammates to stop and give them a moment before forcing.

        An in-process teammate leaves its mailbox loop; a pane teammate
        reports worker_stopped and then closes its own session and worker,
        which killing its pane would cut short.
        """
        mailbox = self.get_mailbox(team.name)
        waiting = [m for m in team.members if self._member_is_live(m)]
        if mailbox is None or not waiting:
            return
        for member in waiting:
            mailbox.write(
                member.agent_id,
                create_message(
                    from_agent="lead",
                    to_agent=member.agent_id,
                    content="The team is being deleted. Stop now.",
                    summary="shutdown",
                    message_type="shutdown_request",
                ),
            )
        deadline = time.monotonic() + self.shutdown_grace_s
        while True:
            self._apply_stop_reports(team, mailbox)
            waiting = [m for m in waiting if self._member_is_live(m)]
            if not waiting or time.monotonic() >= deadline:
                return
            await asyncio.sleep(0.02)

    async def _forget_member_history(self, member: TeammateInfo) -> None:
        """Delete a stopped teammate's checkpoints and cached tool output.

        Teammates write to the project's checkpoint database under a random
        thread id that nothing else records, so without this they pile up.
        A failure is logged and never blocks deleting the team.
        """
        from birdcode.context.manager import remove_private_directory
        from birdcode.langgraph_runtime.agent import delete_checkpoint_thread

        if member.checkpoint_path and member.session_id:
            try:
                await delete_checkpoint_thread(Path(member.checkpoint_path), member.session_id)
            except Exception as error:  # noqa: BLE001 - cleanup must not block deletion
                log.warning("Cannot delete history of teammate %s: %s", member.name, error)
        if member.session_dir:
            try:
                remove_private_directory(Path(member.session_dir))
            except OSError as error:
                log.warning("Cannot delete tool output of teammate %s: %s", member.name, error)

    def _member_is_live(self, member: TeammateInfo) -> bool:
        if member.state in {TeammateState.STOPPED, TeammateState.FAILED}:
            return False
        handle = self._inprocess_handles.get(member.agent_id)
        if handle is not None:
            return getattr(handle, "status", "stopped") == "running"
        return bool(self._pane_ids.get(member.agent_id) or member.backend_handle)

    def _apply_stop_reports(self, team: AgentTeam, mailbox: Mailbox) -> None:
        """Mark pane teammates that reported worker_stopped, without consuming."""
        for message in mailbox.read(team.lead_agent_id):
            metadata = message.metadata or {}
            if (
                message.message_type == "teammate_event"
                and metadata.get("event_type") == "worker_stopped"
            ):
                self._apply_teammate_event(team, metadata)

    async def _stop_member(
        self, team: AgentTeam, member: TeammateInfo
    ) -> None:
        if member.state in {TeammateState.STOPPED, TeammateState.FAILED}:
            self._clear_member_runtime_handle(member)
            member.set_state(TeammateState.STOPPED)
            team.save()
            return
        handle = self._inprocess_handles.get(member.agent_id)
        pane_id = self._pane_ids.get(member.agent_id) or member.backend_handle
        if handle is not None:
            member.set_state(TeammateState.STOPPING)
            team.save()
            cancel = getattr(handle, "cancel", None)
            if callable(cancel):
                cancel()
            for _ in range(300):
                if getattr(handle, "status", "stopped") != "running":
                    break
                await asyncio.sleep(0.01)
            else:
                raise TeamError(f"Cannot terminate teammate: {member.name}")
        if pane_id and not self._kill_pane(pane_id, member.backend_type):
            raise TeamError(f"Cannot terminate teammate pane: {member.name}")
        self._clear_member_runtime_handle(member)
        member.set_state(TeammateState.STOPPED)
        team.save()

    def _clear_member_runtime_handle(self, member: TeammateInfo) -> None:
        self._inprocess_handles.pop(member.agent_id, None)
        self._pane_ids.pop(member.agent_id, None)
        member.backend_handle = ""

    async def stop_teammate(self, agent_id: str) -> TeammateInfo:
        resolved = self._member_for_agent(agent_id)
        if resolved is None:
            raise TeamError(f"Teammate '{agent_id}' not found")
        team, member = resolved
        await self._stop_member(team, member)
        return member

    def _kill_pane(self, pane_id: str, backend_type: str) -> bool:
        try:
            if backend_type == BackendType.TMUX.value:
                from birdcode.teams.spawn_tmux import kill_pane

                kill_pane(pane_id)
                return True
            if backend_type == BackendType.ITERM2.value:
                from birdcode.teams.spawn_iterm2 import kill_session

                kill_session(pane_id)
                return True
            return False
        except Exception as e:  # noqa: BLE001 - cleanup must fail closed
            log.warning("Failed to kill pane %s: %s", pane_id, e)
            return False

    async def _worktree_is_clean(self, worktree_path: str) -> bool:
        if self._worktree_manager is None:
            log.warning(
                "Preserving worktree because its manager is unavailable: %s",
                worktree_path,
            )
            return False

        try:
            _managed, changes = await self._worktree_manager.inspect_changes(
                Path(worktree_path).name,
                expected_path=worktree_path,
            )
        except Exception as error:  # noqa: BLE001 - cleanup must fail closed
            log.warning(
                "Preserving worktree because its status cannot be inspected: %s: %s",
                worktree_path,
                error,
            )
            return False

        if changes.status == "unknown":
            log.warning(
                "Preserving worktree because its status is unknown: %s: %s",
                worktree_path,
                changes.inspection_error,
            )
            return False
        return changes.status == "clean"

    async def _cleanup_worktree(self, worktree_path: str) -> bool:
        if self._worktree_manager is None:
            log.warning(
                "Preserving worktree because its manager is unavailable: %s",
                worktree_path,
            )
            return False
        try:
            await self._worktree_manager.remove(
                Path(worktree_path).name,
                force=False,
            )
            return True
        except Exception as e:
            log.warning("Worktree removal failed for %s: %s", worktree_path, e)
            return False

    def _remove_dir(self, path: Path) -> None:
        import shutil

        if not path.exists():
            return
        ensure_no_link_components(path, root=Path.home(), allow_missing=False)
        shutil.rmtree(path)
        if path.exists():
            raise OSError(f"directory still exists after removal: {path}")
