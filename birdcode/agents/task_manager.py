from __future__ import annotations

from birdcode.teams.mailbox import consume_messages

import asyncio
import inspect
import logging
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from birdcode.runtime.background_tasks import (
    NO_TIMEOUT,
    BackgroundTaskSupervisor,
    TaskKind,
)

from birdcode.runtime.events import ModelUsageEvent, ToolResultEvent, ToolUseEvent

if TYPE_CHECKING:
    from birdcode.runtime.agent_protocol import RuntimeAgent

log = logging.getLogger(__name__)

TEAM_MAILBOX_POLL_INTERVAL = 1.0


@dataclass
class ProgressInfo:
    tool_call_count: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    last_activity: str = ""
    # Clock time of the last model call or tool call start or end. Command
    # output heartbeats do not count: a hung command keeps sending them.
    last_progress_at: float | None = None
    # True while the Agent runs a turn; a teammate between turns waits for
    # mail and is idle, not stuck.
    turn_active: bool = False
    # No-progress notices sent since the last progress.
    stall_notices: int = 0


# Longest wait between two no-progress notices for the same Agent.
MAX_STALL_NOTICE_INTERVAL_MINUTES = 4 * 60


@dataclass
class BackgroundTask:
    id: str
    name: str
    agent: RuntimeAgent
    task: str
    status: str = "running"
    result: str = ""
    start_time: float = field(default_factory=time.monotonic)
    end_time: float | None = None
    cancel: Callable[[], bool] | None = None
    progress: ProgressInfo = field(default_factory=ProgressInfo)
    execution_id: int = 1
    supervisor_id: str = ""
    conversation: Any = None


def _lifetime_limit(agent: Any) -> float | None:
    """Supervisor timeout for a background Agent: none.

    A teammate lives across turns, waiting in its mailbox between them, until
    its team shuts it down; a one-shot Agent may legitimately work for hours.
    A fixed limit on either lifetime stops busy work. Instead the parent hears
    when an Agent stops making progress (:meth:`TaskManager.poll_stalled`) and
    decides whether to stop it.
    """
    del agent
    return NO_TIMEOUT


def _activity(event: Any) -> str | None:
    """A short description of a progress event, or None for other events."""
    if isinstance(event, ToolUseEvent):
        detail = ""
        for key in ("command", "file_path", "pattern", "description"):
            value = event.arguments.get(key)
            if isinstance(value, str) and value:
                detail = value
                break
        detail = " ".join(detail.split())
        if len(detail) > 120:
            detail = detail[:117] + "..."
        return f"{event.tool_name}({detail})" if detail else event.tool_name
    if isinstance(event, ToolResultEvent):
        return f"{event.tool_name} finished"
    if isinstance(event, ModelUsageEvent):
        return "model call finished"
    return None


class TaskManager:


    def __init__(
        self,
        task_supervisor: BackgroundTaskSupervisor | None = None,
        *,
        clock: Callable[[], float] = time.monotonic,
        stall_after_minutes: float = 15,
        max_concurrent: int = 0,
    ) -> None:
        """``stall_after_minutes`` without progress triggers the first notice
        (0 turns notices off); ``max_concurrent`` caps running background
        Agents, teammates included (0 means no cap)."""
        self._clock = clock
        self.stall_after_minutes = max(0.0, stall_after_minutes)
        self.max_concurrent = max(0, max_concurrent)
        # Agents running outside this manager that share the limit: teammates
        # in their own terminal panes. Set once the team manager exists.
        self.external_running: Callable[[], int] | None = None
        self._tasks: dict[str, BackgroundTask] = {}
        self._followup_lock = asyncio.Lock()
        self._closing = False
        self._notify_queue: asyncio.Queue[tuple[str, int]] = asyncio.Queue()
        self._async_tasks: dict[str, asyncio.Task[None]] = {}
        self._cleanup_tasks: dict[str, asyncio.Task[None]] = {}
        self._finalized_ids: set[str] = set()
        self.task_supervisor = task_supervisor or BackgroundTaskSupervisor()

    @staticmethod
    async def _close_agent_scope(
        agent: RuntimeAgent, status: str = "completed"
    ) -> None:
        close_agent = getattr(agent, "close", None)
        if callable(close_agent):
            try:
                close_signature = inspect.signature(close_agent)
            except (TypeError, ValueError):
                close_signature = None
            accepts_status = (
                close_signature is None
                or "status" in close_signature.parameters
                or any(
                    parameter.kind is inspect.Parameter.VAR_KEYWORD
                    for parameter in close_signature.parameters.values()
                )
            )
            if accepts_status:
                try:
                    result = close_agent(status=status)
                    if inspect.isawaitable(result):
                        await result
                    return
                except Exception as exc:  # noqa: BLE001 - cleanup is best effort
                    log.warning("Could not close background Agent: %s", exc)
                    return

        close_scope = getattr(agent, "close_execution_scope", None)
        if not callable(close_scope):
            return
        try:
            try:
                signature = inspect.signature(close_scope)
            except (TypeError, ValueError):
                signature = None
            accepts_status = (
                signature is None
                or "status" in signature.parameters
                or any(
                    parameter.kind is inspect.Parameter.VAR_KEYWORD
                    for parameter in signature.parameters.values()
                )
            )
            if not accepts_status:
                result = close_scope()
            else:
                result = close_scope(status=status)
            if inspect.isawaitable(result):
                await result
        except Exception as exc:  # noqa: BLE001 - cleanup is best effort
            log.warning("Could not close background Agent execution scope: %s", exc)


    def launch(
        self,
        agent: RuntimeAgent,
        task: str,
        name: str = "",
        fork_conversation: Any = None,
    ) -> str:
        task_id = uuid.uuid4().hex[:8]
        bg = BackgroundTask(
            id=task_id,
            name=name or task_id,
            agent=agent,
            task=task,
        )
        bg.supervisor_id = task_id
        self._tasks[task_id] = bg

        managed = self.task_supervisor.start(
            lambda: self._run_background(task_id, fork_conversation),
            kind=TaskKind.SUBAGENT,
            name=f"subagent:{bg.name}",
            owner=getattr(agent, "agent_id", ""),
            task_id=task_id,
            timeout=_lifetime_limit(agent),
        )
        async_task = managed.asyncio_task
        assert async_task is not None
        self._async_tasks[task_id] = async_task
        async_task.add_done_callback(
            lambda task: self._on_managed_task_done(task_id, task)
        )

        bg.cancel = lambda: self.task_supervisor.cancel(task_id)
        return task_id

    def _on_managed_task_done(
        self, task_id: str, task: asyncio.Task[None]
    ) -> None:
        if self._async_tasks.get(task_id) is not task:
            return
        if not task.cancelled() or task_id in self._finalized_ids:
            return
        cleanup = asyncio.create_task(
            self._finalize_task(task_id, fallback_status="cancelled"),
            name=f"birdcode:finalize-subagent:{task_id}",
        )
        self._cleanup_tasks[task_id] = cleanup
        cleanup.add_done_callback(
            lambda _finished: self._cleanup_tasks.pop(task_id, None)
        )

    async def _finalize_task(
        self, task_id: str, *, fallback_status: str | None = None
    ) -> None:
        if task_id in self._finalized_ids:
            return
        bg = self._tasks.get(task_id)
        if bg is None:
            return
        self._finalized_ids.add(task_id)
        if fallback_status is not None and bg.status == "running":
            bg.status = fallback_status
            if fallback_status == "cancelled":
                bg.result = "Task was cancelled"
        if getattr(bg.agent, "supports_background_followup", False) is not True or bg.agent.team_name:
            await self._close_agent_scope(bg.agent, bg.status)
        bg.end_time = time.monotonic()
        bg.progress.input_tokens = bg.agent.total_input_tokens
        bg.progress.output_tokens = bg.agent.total_output_tokens
        self._async_tasks.pop(task_id, None)
        await self._notify_queue.put((task_id, bg.execution_id))


    async def _run_background(
        self, task_id: str, fork_conversation: Any = None
    ) -> None:
        bg = self._tasks.get(task_id)
        if bg is None:
            return

        try:
            if fork_conversation is not None:
                result = await self._run_turn(bg, "", fork_conversation)
            else:
                result = await self._run_turn(bg, bg.task)
            bg.result = result
            if bg.agent.team_name and bg.agent._team_manager:
                await self._run_team_worker(bg, result)
            else:
                bg.status = "completed"

        except asyncio.CancelledError:
            bg.status = "cancelled"
            bg.result = "Task was cancelled"
            if bg.agent.team_name and bg.agent._team_manager:
                bg.agent._team_manager.on_teammate_stopped(bg.agent.agent_id)
            raise
        except Exception as e:
            log.error("Background task %s failed: %s", task_id, e)
            bg.status = "failed"
            bg.result = f"Error: {e}"
            if bg.agent.team_name and bg.agent._team_manager:
                bg.agent._team_manager.on_teammate_failed(
                    bg.agent.agent_id, bg.result
                )
            raise
        finally:
            await self._finalize_task(task_id)

    async def _run_team_worker(self, bg: BackgroundTask, result: str) -> None:
        team_manager = bg.agent._team_manager
        mailbox = team_manager.get_mailbox(bg.agent.team_name)
        if mailbox is None:
            raise RuntimeError(f"Mailbox unavailable for team '{bg.agent.team_name}'")

        team_manager.on_teammate_turn_completed(
            bg.agent.agent_id,
            result,
            turn_name=bg.name,
        )
        while True:
            await asyncio.sleep(TEAM_MAILBOX_POLL_INTERVAL)
            with consume_messages(mailbox, bg.agent.agent_id) as messages:
                if not messages:
                    continue
                if any(message.message_type == "shutdown_request" for message in messages):
                    bg.status = "completed"
                    team_manager.on_teammate_stopped(bg.agent.agent_id)
                    return

                prompt = "\n\n".join(
                    f"[Message from {message.from_agent}] {message.content}"
                    for message in messages
                )
                team_manager.set_member_running(bg.agent.agent_id)
                result = await self._run_turn(bg, prompt)
                bg.result = result
                team_manager.on_teammate_turn_completed(
                    bg.agent.agent_id,
                    result,
                    turn_name=bg.name,
                )


    def adopt_running(
        self,
        agent: RuntimeAgent,
        task_description: str,
        partial_result: str = "",
        name: str = "",
    ) -> str:
        task_id = uuid.uuid4().hex[:8]
        bg = BackgroundTask(
            id=task_id,
            name=name or task_id,
            agent=agent,
            task=task_description,
            result=partial_result,
        )
        bg.supervisor_id = task_id
        self._tasks[task_id] = bg

        managed = self.task_supervisor.start(
            lambda: self._continue_background(task_id),
            kind=TaskKind.SUBAGENT,
            name=f"subagent:{bg.name}",
            owner=getattr(agent, "agent_id", ""),
            task_id=task_id,
            timeout=_lifetime_limit(agent),
        )
        async_task = managed.asyncio_task
        assert async_task is not None
        self._async_tasks[task_id] = async_task
        async_task.add_done_callback(
            lambda task: self._on_managed_task_done(task_id, task)
        )
        bg.cancel = lambda: self.task_supervisor.cancel(task_id)
        return task_id


    async def _continue_background(self, task_id: str) -> None:
        bg = self._tasks.get(task_id)
        if bg is None:
            return

        try:
            result = await self._run_turn(bg, bg.task)
            bg.result = (bg.result + "\n" + result).strip() if bg.result else result
            bg.status = "completed"
        except asyncio.CancelledError:
            bg.status = "cancelled"
            bg.result = "Task was cancelled"
            raise
        except Exception as e:
            log.error("Background task %s failed: %s", task_id, e)
            bg.status = "failed"
            bg.result = f"Error: {e}"
            raise
        finally:
            await self._finalize_task(task_id)

    async def _run_turn(
        self, bg: BackgroundTask, task: str, conversation: Any = None
    ) -> str:
        if conversation is not None:
            bg.conversation = conversation
        elif bg.conversation is None and getattr(bg.agent, "supports_background_followup", False) is True:
            from birdcode.conversation import ConversationManager
            bg.conversation = ConversationManager()
        conversation = bg.conversation
        execution_id = bg.execution_id
        progress = bg.progress
        progress.turn_active = True
        progress.last_progress_at = self._clock()
        progress.stall_notices = 0
        try:
            if conversation is not None:
                return await bg.agent.run_to_completion(
                    task, conversation, event_sink=lambda event: self.note_event(bg.id, event, execution_id=execution_id)
                )
            return await bg.agent.run_to_completion(
                task, event_sink=lambda event: self.note_event(bg.id, event, execution_id=execution_id)
            )
        finally:
            progress.turn_active = False

    def note_event(self, task_id: str, event: Any, *, execution_id: int | None = None) -> None:
        """Record a runtime event of a background Agent's turn."""
        bg = self._tasks.get(task_id)
        if bg is None or (execution_id is not None and execution_id != bg.execution_id):
            return
        activity = _activity(event)
        if activity is None:
            return
        progress = bg.progress
        progress.last_progress_at = self._clock()
        progress.stall_notices = 0
        progress.last_activity = activity
        if isinstance(event, ToolUseEvent):
            progress.tool_call_count += 1

    def poll_stalled(self) -> list[str]:
        """Notices for running Agents that have made no progress for a while.

        The first notice comes ``stall_after_minutes`` after the last progress,
        then after twice that interval, four times, and so on (capped at
        ``MAX_STALL_NOTICE_INTERVAL_MINUTES``). Nothing is stopped: the parent
        decides whether to wait or use TaskStop.
        """
        if self.stall_after_minutes <= 0:
            return []
        now = self._clock()
        notices: list[str] = []
        for bg in self._tasks.values():
            progress = bg.progress
            if (
                bg.status != "running"
                or not progress.turn_active
                or progress.last_progress_at is None
            ):
                continue
            idle_minutes = (now - progress.last_progress_at) / 60
            if idle_minutes < self._stall_notice_due(progress.stall_notices):
                continue
            progress.stall_notices += 1
            last = progress.last_activity or "no tool call or model answer yet"
            notices.append(
                "<task-notification>\n"
                f"<task_id>{bg.id}</task_id>\n"
                "<status>no_progress</status>\n"
                f"<result>Background agent '{bg.name}' has made no progress for "
                f"{int(idle_minutes)} minutes (no model call finished, no tool call "
                f"started or finished). Last activity: {last}. It is still running. "
                "If it is stuck, stop it with TaskStop; if it is waiting for "
                "legitimate long work, keep waiting.</result>\n"
                "</task-notification>"
            )
        return notices

    def _stall_notice_due(self, sent: int) -> float:
        """Minutes without progress after which notice number ``sent`` is due."""
        first = self.stall_after_minutes
        due = 0.0
        interval = first
        for _ in range(sent + 1):
            due += interval
            interval = min(interval * 2, MAX_STALL_NOTICE_INTERVAL_MINUTES)
        return due

    def running_count(self) -> int:
        return sum(1 for bg in self._tasks.values() if bg.status == "running")

    def concurrency_problem(self) -> str | None:
        """Why another background Agent cannot start now, or None."""
        if self.max_concurrent <= 0:
            return None
        external = self.external_running() if self.external_running is not None else 0
        running = self.running_count() + external
        if running < self.max_concurrent:
            return None
        in_panes = f", {external} in their own terminal panes" if external else ""
        return (
            f"Error: {running} background agents and teammates are already running"
            f"{in_panes} (limit {self.max_concurrent}, max_concurrent_agents). Wait for "
            "one to finish, stop one with TaskStop, or do this work yourself."
        )

    async def supervisor_wait(self, task_id: str) -> None:
        """Wait until a background Agent's task has ended and been finalized."""
        bg = self._tasks.get(task_id)
        await self.task_supervisor.wait(bg.supervisor_id if bg else task_id)
        for _ in range(3):
            await asyncio.sleep(0)

    def resolve(self, task_id_or_name: str) -> BackgroundTask | None:
        direct = self._tasks.get(task_id_or_name)
        if direct is not None:
            return direct
        matches = [bg for bg in self._tasks.values() if bg.name == task_id_or_name]
        return matches[0] if len(matches) == 1 else None

    async def send(self, task_id_or_name: str, text: str) -> str:
        async with self._followup_lock:
            if self._closing:
                raise ValueError("Background agent manager is shutting down")
            bg = self.resolve(task_id_or_name)
            if bg is None or bg.agent.team_name or bg.status == "stopped":
                raise ValueError("Background agent not found, stopped, or name is ambiguous")
            if not text.strip():
                raise ValueError("Message must not be empty")
            running = self._async_tasks.get(bg.id)
            if bg.status == "running" and running is not None and not running.done():
                bg.agent.steer(text)
                return bg.id
            if running is not None:
                await asyncio.gather(running, return_exceptions=True)
            cleanup = self._cleanup_tasks.get(bg.id)
            if cleanup is not None:
                await cleanup
            problem = self.concurrency_problem()
            if problem:
                raise ValueError(problem)
            bg.execution_id += 1
            execution_id = bg.execution_id
            bg.supervisor_id = f"{bg.id}:{execution_id}"
            bg.status, bg.result, bg.task, bg.end_time = "running", "", text, None
            bg.progress = ProgressInfo()
            self._finalized_ids.discard(bg.id)
            managed = self.task_supervisor.start(
                lambda: self._run_followup(bg, text, execution_id),
                kind=TaskKind.SUBAGENT, name=f"subagent:{bg.name}",
                owner=getattr(bg.agent, "agent_id", ""), task_id=bg.supervisor_id,
                timeout=NO_TIMEOUT,
            )
            task = managed.asyncio_task
            assert task is not None
            self._async_tasks[bg.id] = task
            task.add_done_callback(lambda done: self._on_managed_task_done(bg.id, done))
            bg.cancel = lambda: self.task_supervisor.cancel(bg.supervisor_id)
            return bg.id

    async def _run_followup(self, bg: BackgroundTask, text: str, execution_id: int) -> None:
        try:
            result = await self._run_turn(bg, text, bg.conversation)
            if bg.execution_id == execution_id:
                bg.result, bg.status = result, "completed"
        except asyncio.CancelledError:
            if bg.execution_id == execution_id:
                bg.status, bg.result = "cancelled", "Task was cancelled"
            raise
        except Exception as exc:
            if bg.execution_id == execution_id:
                bg.status, bg.result = "failed", f"Error: {exc}"
            raise
        finally:
            if bg.execution_id == execution_id:
                await self._finalize_task(bg.id)

    async def interrupt(self, task_id_or_name: str) -> bool:
        bg = self.resolve(task_id_or_name)
        if bg is None or bg.agent.team_name:
            return False
        task = self._async_tasks.get(bg.id)
        if task is None or task.done():
            return False
        self.cancel(bg.id)
        try:
            async with asyncio.timeout(5):
                await asyncio.gather(task, return_exceptions=True)
        except TimeoutError:
            return False
        return True

    def get(self, task_id: str) -> BackgroundTask | None:
        return self._tasks.get(task_id)

    def list_tasks(self) -> list[BackgroundTask]:
        return list(self._tasks.values())

    def cancel(self, task_id: str) -> bool:
        bg = self._tasks.get(task_id)
        if bg is None or bg.status != "running":
            return False
        return self.task_supervisor.cancel(bg.supervisor_id or task_id)

    async def shutdown(self, *, timeout: float = 3.0) -> list[str]:
        """Cancel and await all sub-agent tasks owned by this manager."""
        self._closing = True
        deadline = time.monotonic() + max(timeout, 0.0)
        active = list(self._async_tasks.items())
        for task_id, _ in active:
            bg = self._tasks.get(task_id)
            self.task_supervisor.cancel(bg.supervisor_id if bg else task_id)
        pending_ids: list[str] = []
        if active:
            done, pending = await asyncio.wait(
                [task for _, task in active], timeout=max(timeout, 0.0)
            )
            for task in done:
                try:
                    task.result()
                except asyncio.CancelledError:
                    pass
            pending_set = set(pending)
            pending_ids.extend(
                task_id for task_id, task in active if task in pending_set
            )

        await asyncio.sleep(0)
        cleanup = list(self._cleanup_tasks.items())
        if cleanup:
            _, pending = await asyncio.wait(
                [task for _, task in cleanup],
                timeout=max(0.0, deadline - time.monotonic()),
            )
            pending_set = set(pending)
            pending_ids.extend(
                task_id for task_id, task in cleanup if task in pending_set
            )
        for bg in self._tasks.values():
            if getattr(bg.agent, "supports_background_followup", False) is True and not bg.agent.team_name:
                await self._close_agent_scope(bg.agent, bg.status)
        return list(dict.fromkeys(pending_ids))

    def poll_completed(self) -> list[BackgroundTask]:
        completed: list[BackgroundTask] = []
        while not self._notify_queue.empty():
            try:
                task_id, execution_id = self._notify_queue.get_nowait()
                bg = self._tasks.get(task_id)
                if bg is not None and bg.execution_id == execution_id:
                    completed.append(bg)
            except asyncio.QueueEmpty:
                break
        return completed
