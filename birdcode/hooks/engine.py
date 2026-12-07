from __future__ import annotations

import asyncio
import copy
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from birdcode.hooks.executors import execute_action
from birdcode.hooks.models import (
    ActionResult,
    Hook,
    HookContext,
    HookIdentity,
    HookSessionState,
    ToolRejectedError,
)
from birdcode.hooks.loader import hook_fingerprint, project_fingerprint
from birdcode.hooks.state import HookStateStore
from birdcode.permissions import PermissionMode
from birdcode.sandbox import ProcessExecutor, SandboxPolicy
from birdcode.runtime.background_tasks import BackgroundTaskSupervisor, TaskKind
from birdcode.shell_analysis import ShellDialect

log = logging.getLogger(__name__)
_INHERIT_SANDBOX_POLICY = object()


@dataclass
class HookNotification:
    hook_id: str
    event: str
    output: str
    success: bool


class HookEngine:
    def __init__(
        self,
        hooks: list[Hook] | None = None,
        *,
        process_executor: ProcessExecutor | None = None,
        sandbox_policy: SandboxPolicy | None = None,
        working_directory: str | Path = ".",
        shell_dialect: ShellDialect | str | None = None,
        task_supervisor: BackgroundTaskSupervisor | None = None,
        authorization_required: bool | None = None,
        project_root: str | Path | None = None,
        state_store: HookStateStore | None = None,
        session_state: HookSessionState | None = None,
    ) -> None:
        self.hooks: list[Hook] = hooks or []
        self.process_executor = process_executor
        self.sandbox_policy = sandbox_policy
        self.working_directory = working_directory
        self.shell_dialect = shell_dialect
        self.task_supervisor = task_supervisor or BackgroundTaskSupervisor()
        self._prompt_messages: list[str] = []
        self._notifications: list[HookNotification] = []
        self.permission_mode = PermissionMode.DEFAULT
        self.authorization_required = (
            project_root is not None or state_store is not None
            if authorization_required is None
            else authorization_required
        )
        self.project_root = (
            Path(project_root).expanduser().resolve(strict=False)
            if project_root is not None
            else None
        )
        self.state_store = state_store
        self._session_state = session_state or HookSessionState()

    @property
    def session_state(self) -> HookSessionState:
        return self._session_state

    def derive_for_agent(
        self,
        *,
        working_directory: str | Path | None = None,
        sandbox_policy: SandboxPolicy | None | object = _INHERIT_SANDBOX_POLICY,
        project_root: str | Path | None = None,
        hooks: list[Hook] | None = None,
    ) -> HookEngine:
        """Create an isolated runtime engine sharing only controlled resources."""

        derived_hooks = copy.deepcopy(self.hooks if hooks is None else hooks)
        for hook in derived_hooks:
            hook.executed = False
        derived = HookEngine(
            derived_hooks,
            process_executor=self.process_executor,
            sandbox_policy=(
                self.sandbox_policy
                if sandbox_policy is _INHERIT_SANDBOX_POLICY
                else cast(SandboxPolicy | None, sandbox_policy)
            ),
            working_directory=(
                self.working_directory
                if working_directory is None
                else working_directory
            ),
            shell_dialect=self.shell_dialect,
            task_supervisor=self.task_supervisor,
            authorization_required=self.authorization_required,
            project_root=(
                self.project_root if project_root is None else project_root
            ),
            state_store=self.state_store,
            session_state=self._session_state,
        )
        derived.permission_mode = self.permission_mode
        return derived

    def _project_identity(self) -> str:
        root = (
            self.project_root
            if self.project_root is not None
            else Path(self.working_directory).expanduser().resolve(strict=False)
        )
        return project_fingerprint(root)

    def _hook_identity(self, hook: Hook) -> HookIdentity:
        return (self._project_identity(), hook.id, hook_fingerprint(hook))

    def _claim_once(self, hook: Hook) -> bool:
        if not hook.once:
            return True
        return self._session_state.claim_once(self._hook_identity(hook))

    def find_matching_hooks(self, event: str, ctx: HookContext) -> list[Hook]:
        matched: list[Hook] = []
        for hook in self.hooks:
            if hook.event != event:
                continue
            if not self._is_authorized(hook):
                continue
            if not hook.should_run():
                continue
            if (
                hook.once
                and self._session_state.once_executed(self._hook_identity(hook))
            ):
                continue
            if hook.condition is not None and not hook.condition.evaluate(ctx):
                continue
            matched.append(hook)
        return matched

    def _is_authorized(self, hook: Hook) -> bool:
        if not self.authorization_required:
            return True
        if self.permission_mode is PermissionMode.BYPASS:
            return True
        identity = self._hook_identity(hook)
        if self._session_state.is_denied(identity):
            return False
        if (
            self.permission_mode is not PermissionMode.DONT_ASK
            and self._session_state.is_allowed(identity)
        ):
            return True
        if self.project_root is None or self.state_store is None:
            return False
        return self.state_store.is_allowed(
            project_fingerprint(self.project_root),
            hook.id,
            hook_fingerprint(hook),
        )

    def pending_authorizations(self) -> list[Hook]:
        """Return configured Hooks that still need a session decision."""
        if not self.authorization_required or self.permission_mode is PermissionMode.BYPASS:
            return []
        return [
            hook
            for hook in self.hooks
            if not self._session_state.is_denied(self._hook_identity(hook))
            and not self._is_authorized(hook)
        ]

    def allow_for_session(self, hook_id: str) -> None:
        for hook in self.hooks:
            if hook.id == hook_id:
                self._session_state.allow(self._hook_identity(hook))

    def deny_for_session(self, hook_id: str) -> None:
        for hook in self.hooks:
            if hook.id == hook_id:
                self._session_state.deny(self._hook_identity(hook))

    def persist_allow(self, hook: Hook) -> bool:
        if self.project_root is None or self.state_store is None:
            return False
        return self.state_store.allow_always(
            project_fingerprint(self.project_root),
            hook.id,
            hook_fingerprint(hook),
        )

    def set_permission_mode(self, mode: PermissionMode | str) -> None:
        # BYPASS is evaluated directly and never populates the session grant
        # set, so returning to a normal mode cannot leak its authorization.
        self.permission_mode = PermissionMode(mode)

    def set_project_root(self, project_root: str | Path) -> None:
        resolved = Path(project_root).expanduser().resolve(strict=False)
        self.project_root = resolved

    def replace_hooks(
        self,
        hooks: list[Hook],
        *,
        project_root: str | Path | None = None,
    ) -> None:
        """Atomically replace project hooks and discard old session decisions."""

        resolved = (
            Path(project_root).expanduser().resolve(strict=False)
            if project_root is not None
            else self.project_root
        )
        self.hooks = list(hooks)
        self.project_root = resolved


    async def run_hooks(
        self,
        event: str,
        ctx: HookContext,
        *,
        force_sync: bool = False,
    ) -> None:
        matched = self.find_matching_hooks(event, ctx)
        for hook in matched:
            if not self._claim_once(hook):
                continue
            hook.mark_executed()
            if hook.async_exec and not force_sync:
                context_snapshot = copy.deepcopy(ctx)
                self.task_supervisor.start(
                    lambda h=hook, c=context_snapshot: self._run_async(h, c),
                    kind=TaskKind.HOOK,
                    name=f"hook:{event}:{hook.id}",
                    owner=hook.id,
                    key=f"hook:{event}:{hook.id}",
                )
            else:
                await self._run_single(hook, ctx)

    async def _run_async(self, hook: Hook, ctx: HookContext) -> None:
        # 先让出一次事件循环，避免调用方结束/取消时卡在子进程创建竞态中。
        await asyncio.sleep(0)
        await self._run_single(hook, ctx)


    async def _run_single(self, hook: Hook, ctx: HookContext) -> None:
        try:
            result = await self._execute_action(hook, ctx)
            if hook.action.type == "prompt" and result.success:
                self._prompt_messages.append(result.output)
            self._notifications.append(
                HookNotification(
                    hook_id=hook.id,
                    event=hook.event,
                    output=result.output,
                    success=result.success,
                )
            )
            if not result.success:
                log.warning(
                    "Hook '%s' action failed: %s", hook.id, result.output
                )
        except Exception as e:
            log.warning("Hook '%s' execution error: %s", hook.id, e)
            self._notifications.append(
                HookNotification(
                    hook_id=hook.id,
                    event=hook.event,
                    output=str(e),
                    success=False,
                )
            )


    async def run_pre_tool_hooks(
        self, ctx: HookContext
    ) -> ToolRejectedError | None:
        matched = self.find_matching_hooks("pre_tool_use", ctx)
        for hook in matched:
            if not self._claim_once(hook):
                continue
            hook.mark_executed()
            try:
                result = await self._execute_action(hook, ctx)
                self._notifications.append(
                    HookNotification(
                        hook_id=hook.id,
                        event="pre_tool_use",
                        output=result.output,
                        success=result.success,
                    )
                )
                if hook.reject or not result.success:
                    return ToolRejectedError(
                        tool=ctx.tool_name,
                        reason=result.output,
                        hook_id=hook.id,
                    )
            except Exception as e:
                log.warning("Hook '%s' execution error: %s", hook.id, e)
                self._notifications.append(
                    HookNotification(
                        hook_id=hook.id,
                        event="pre_tool_use",
                        output=str(e),
                        success=False,
                    )
                )
                return ToolRejectedError(
                    tool=ctx.tool_name,
                    reason=f"pre_tool_use Hook '{hook.id}' failed: {e}",
                    hook_id=hook.id,
                )
        return None

    async def run_turn_end_hooks(self, ctx: HookContext) -> tuple[str, str] | None:
        """Run ``turn_end`` hooks; return ``(hook_id, reason)`` if one blocks.

        A synchronous hook blocks the end of the turn by printing
        ``{"decision": "block", "reason": "..."}`` (the reason goes back to the
        model as its next instruction), or, with ``reject: true``, by failing.
        Asynchronous hooks run in the background and cannot block. Every
        matching hook runs even after one has blocked.
        """
        blocked: tuple[str, str] | None = None
        for hook in self.find_matching_hooks("turn_end", ctx):
            if not self._claim_once(hook):
                continue
            hook.mark_executed()
            if hook.async_exec:
                context_snapshot = copy.deepcopy(ctx)
                self.task_supervisor.start(
                    lambda h=hook, c=context_snapshot: self._run_async(h, c),
                    kind=TaskKind.HOOK,
                    name=f"hook:turn_end:{hook.id}",
                    owner=hook.id,
                    key=f"hook:turn_end:{hook.id}",
                )
                continue
            try:
                result = await self._execute_action(hook, ctx)
            except Exception as e:  # noqa: BLE001 - a broken hook never ends the turn early
                log.warning("Hook '%s' execution error: %s", hook.id, e)
                self._notifications.append(
                    HookNotification(hook_id=hook.id, event="turn_end", output=str(e), success=False)
                )
                continue
            self._notifications.append(
                HookNotification(
                    hook_id=hook.id, event="turn_end", output=result.output, success=result.success
                )
            )
            if hook.action.type == "prompt" and result.success:
                self._prompt_messages.append(result.output)
            reason = _block_reason(result.output) if result.success else None
            if reason is None and hook.reject and not result.success:
                reason = result.output.strip() or f"turn_end hook '{hook.id}' rejected the end of the turn"
            if reason is not None and blocked is None:
                blocked = (hook.id, reason)
        return blocked

    async def _execute_action(self, hook: Hook, ctx: HookContext) -> ActionResult:
        return await execute_action(
            hook.action,
            ctx,
            process_executor=self.process_executor,
            sandbox_policy=self.sandbox_policy,
            working_directory=self.working_directory,
            shell_dialect=self.shell_dialect,
        )

    def get_prompt_messages(self) -> list[str]:
        messages = list(self._prompt_messages)
        self._prompt_messages.clear()
        return messages


    def drain_notifications(self) -> list[HookNotification]:
        notifications = list(self._notifications)
        self._notifications.clear()
        return notifications

    def set_execution_boundary(
        self,
        *,
        working_directory: str | Path,
        sandbox_policy: SandboxPolicy | None,
    ) -> None:
        self.working_directory = working_directory
        self.sandbox_policy = sandbox_policy

    def set_task_supervisor(
        self, task_supervisor: BackgroundTaskSupervisor
    ) -> None:
        self.task_supervisor = task_supervisor


def _block_reason(output: str) -> str | None:
    """The reason of a ``{"decision": "block"}`` reply on the output's last line."""
    lines = [line for line in output.strip().splitlines() if line.strip()]
    if not lines:
        return None
    try:
        reply = json.loads(lines[-1])
    except ValueError:
        return None
    if not isinstance(reply, dict) or reply.get("decision") != "block":
        return None
    reason = reply.get("reason")
    return reason.strip() if isinstance(reason, str) and reason.strip() else None
