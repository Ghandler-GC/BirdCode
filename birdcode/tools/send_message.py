from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, Field

from birdcode.runtime.tool_journal import (
    JournalUnavailableError,
    RecoveredResult,
    current_idempotency_key,
    record_effect_ref,
)
from birdcode.tools.base import Tool, ToolResult

if TYPE_CHECKING:
    from birdcode.teams.manager import TeamManager

log = logging.getLogger(__name__)


class SendMessageParams(BaseModel):
    to: str = Field(
        description=(
            "Recipient teammate name or agent ID. Use '*' to broadcast to every "
            "other member of the current team."
        )
    )
    message: str = Field(description="Message content to deliver to the recipient.")
    summary: str = Field(
        default="",
        description=(
            "Short 5-10 word summary. Required when message_type is 'text'; "
            "optional for structured shutdown messages."
        ),
    )
    message_type: str = Field(
        default="text",
        description=(
            "Message kind: 'text', 'shutdown_request', or 'shutdown_response'."
        ),
    )
    metadata: dict[str, Any] | None = Field(
        default=None,
        description=(
            "Optional structured metadata attached to the message, such as "
            "shutdown request or response details."
        ),
    )


VALID_MESSAGE_TYPES = {"text", "shutdown_request", "shutdown_response"}


class SendMessageTool(Tool[SendMessageParams]):
    name = "SendMessage"
    description = (
        "Send a message to a teammate by name or agent ID. "
        "Use to='*' to broadcast to all teammates. "
        "For text messages, include a short summary (5-10 words). "
        "Supports structured types: shutdown_request, shutdown_response."
    )
    params_model = SendMessageParams
    category = "command"
    is_concurrency_safe = True


    def __init__(
        self,
        team_manager: TeamManager,
        team_name: str,
        from_agent_id: str,
        from_agent_name: str = "",
    ) -> None:
        self._team_manager = team_manager
        self._team_name = team_name
        self._from_agent_id = from_agent_id
        self._from_agent_name = from_agent_name


    def _team(self, params: BaseModel) -> str | ToolResult:
        return self._team_name

    def _sender(self, team: Any) -> tuple[str, str]:
        return self._from_agent_id, self._from_agent_name


    async def execute(self, params: BaseModel) -> ToolResult:
        p: SendMessageParams = params  # type: ignore[assignment]

        if p.message_type not in VALID_MESSAGE_TYPES:
            return ToolResult(
                output=f"Invalid message_type '{p.message_type}'. Must be one of: {', '.join(sorted(VALID_MESSAGE_TYPES))}",
                is_error=True,
            )

        if p.message_type == "text" and not p.summary:
            return ToolResult(
                output="Text messages require a 'summary' field (5-10 words).",
                is_error=True,
            )

        manager = getattr(self, "_task_manager", None)
        background = manager.resolve(p.to) if manager is not None else None
        selected_team = self._team(p)
        teammate = (self._team_manager.resolve_recipient(selected_team, p.to)
                    if isinstance(selected_team, str) else None)
        if background is not None and not background.agent.team_name and teammate is None:
            if p.message_type != "text":
                return ToolResult("Background agents accept text messages; use TaskStop to interrupt.", is_error=True)
            try:
                await manager.send(p.to, f"[Message from parent agent]\n{p.message}")
            except ValueError as exc:
                return ToolResult(str(exc), is_error=True)
            return ToolResult(f"Message sent to background agent '{p.to}'.")

        from birdcode.teams.mailbox import create_message

        team_name = self._team(p)
        if isinstance(team_name, ToolResult):
            return team_name
        team = self._team_manager.get_team(team_name)
        if team is None:
            return ToolResult(output=f"Team '{team_name}' not found", is_error=True)

        mailbox = self._team_manager.get_mailbox(team_name)
        if mailbox is None:
            return ToolResult(output=f"Mailbox not found for team '{team_name}'", is_error=True)

        from_agent_id, from_agent_name = self._sender(team)
        key = current_idempotency_key()
        from birdcode.teams.mailbox import operation_message_id

        msg = create_message(
            from_agent=from_agent_name or from_agent_id,
            to_agent=p.to,
            content=p.message,
            summary=p.summary,
            message_type=p.message_type,
            metadata=p.metadata,
            message_id=operation_message_id(key, "send") if key else None,
            operation_key=key or "",
        )

        if p.to == "*":
            member_ids = [
                m.agent_id for m in team.members
                if m.agent_id != from_agent_id and m.is_reachable
            ]
            if team.lead_agent_id != from_agent_id:
                member_ids.append(team.lead_agent_id)
            failed = self._record_deliveries(team_name, msg, member_ids)
            if failed is not None:
                return failed
            fresh = [aid for aid in member_ids if mailbox.write(aid, msg)]
            self._wake_pane_members(team, member_ids)
            return ToolResult(
                output=f"Message broadcast to {len(member_ids)} teammates."
                + _repeat_note(len(member_ids) - len(fresh))
            )

        target_id = self._team_manager.resolve_recipient(team_name, p.to)
        if target_id is None:
            return ToolResult(
                output=f"Cannot resolve recipient '{p.to}'. Check the name or agent ID.",
                is_error=True,
            )

        member = team.get_member(target_id)
        if member is not None and not member.is_reachable:
            return ToolResult(
                output=(
                    f"Cannot send message to '{p.to}': teammate is "
                    f"{member.state.value}."
                ),
                is_error=True,
            )

        failed = self._record_deliveries(team_name, msg, [target_id])
        if failed is not None:
            return failed
        fresh = mailbox.write(target_id, msg)
        self._wake_pane(target_id)

        return ToolResult(
            output=f"Message sent to '{p.to}'." + _repeat_note(0 if fresh else 1)
        )

    def _record_deliveries(
        self, team_name: str, message: Any, recipients: list[str]
    ) -> ToolResult | None:
        """Journal where an operation message goes before any copy is written."""

        if not message.operation_key:
            return None
        try:
            record_effect_ref(
                {"team": team_name, "message": message.id, "recipients": recipients}
            )
        except JournalUnavailableError as exc:
            return ToolResult(
                output=f"Message not sent: BirdCode could not journal it ({exc}).",
                is_error=True,
            )
        return None

    async def recover_operation(
        self,
        idempotency_key: str,
        effect_ref: Mapping[str, Any] | None,
    ) -> RecoveredResult | None:
        """Check each recipient's mailbox for the interrupted call's message.

        The recipients were journaled before the first copy was written, and a
        mailbox keeps a record of consumed operation messages, so each copy
        is either found or provably missing.
        """

        del idempotency_key
        if not effect_ref:
            return None
        team_name = effect_ref.get("team")
        message_id = effect_ref.get("message")
        recipients = effect_ref.get("recipients")
        if (
            not isinstance(team_name, str)
            or not isinstance(message_id, str)
            or not isinstance(recipients, list)
            or not all(isinstance(r, str) for r in recipients)
        ):
            return None
        mailbox = self._team_manager.get_mailbox(team_name)
        if mailbox is None:
            return None
        found: dict[str, bool | None] = {}
        for recipient in recipients:
            try:
                found[recipient] = mailbox.delivered(recipient, message_id)
            except (OSError, ValueError):
                found[recipient] = None
        delivered = [r for r, ok in found.items() if ok is True]
        missing = [r for r, ok in found.items() if ok is False]
        unknown = [r for r, ok in found.items() if ok is None]
        if len(delivered) == len(recipients):
            return RecoveredResult(
                content=(
                    "[Recovered from the team mailbox: this message had been "
                    f"delivered to all {len(recipients)} recipient(s) before BirdCode "
                    "was interrupted. It was not sent again.]"
                ),
                is_error=False,
                notice=f"SendMessage · 中断前已送达 {len(recipients)} 个收件人",
            )
        if len(missing) == len(recipients):
            return RecoveredResult(
                content=(
                    "BirdCode was interrupted while SendMessage ran. No recipient's "
                    "mailbox has the message, so it was not delivered and was not "
                    "sent again; send it again if it is still needed."
                ),
                is_error=True,
                notice="SendMessage · 中断前未送达",
            )
        parts = []
        if delivered:
            parts.append(f"delivered to {', '.join(delivered)}")
        if missing:
            parts.append(f"not delivered to {', '.join(missing)}")
        if unknown:
            parts.append(f"unknown for {', '.join(unknown)} (no mailbox to check)")
        return RecoveredResult(
            content=(
                "BirdCode was interrupted while SendMessage ran; the message was "
                + "; ".join(parts)
                + ". It was not sent again. Repeating this exact call reuses the "
                "same message id, so recipients that already have it do not get it "
                "twice."
            ),
            is_error=True,
            notice="SendMessage · 中断前只送达了部分收件人",
            outcome="unknown",
        )


    def _wake_pane(self, agent_id: str) -> None:
        pane_id = self._team_manager.get_pane_id(agent_id)
        if pane_id is None:
            return
        try:
            from birdcode.teams.spawn_tmux import send_keys_to_pane
            send_keys_to_pane(pane_id, "")
        except Exception:
            pass

    def _wake_pane_members(self, team: Any, agent_ids: list[str]) -> None:
        for aid in agent_ids:
            self._wake_pane(aid)


def _repeat_note(already: int) -> str:
    if not already:
        return ""
    return (
        f" {already} recipient(s) already had it from an earlier attempt of this "
        "operation and did not get it twice."
    )
