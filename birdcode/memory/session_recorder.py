"""Append a conversation to the session log as it happens.

The session log (``.birdcode/sessions/<id>.jsonl``) is the readable record of
what was said: user messages, model replies and complete tool calls and
results. Resuming reads the LangGraph checkpoint, so the log is observational,
but long-term memory reads only the log. Both the interactive terminal and
``birdcode -p`` write it through :class:`SessionLogRecorder`.

Messages are identified by message id, and tool results by tool-call id,
because compaction and checkpoint round trips rebuild the history as new
objects. Runtime reminders and compaction summaries are never written as
something the user said; a compaction is written as a ``compact_boundary``.
"""

from __future__ import annotations

from typing import Any, Callable

from birdcode.context import is_compact_summary_message
from birdcode.conversation import ConversationManager, Message


def session_log_keys(message: Message) -> set[str]:
    """Stable identity of a message for session-log de-duplication.

    Tool results are keyed by call id because the checkpoint round trip may
    split one multi-result message into several.
    """
    if message.tool_results:
        return {f"tool-result:{result.tool_use_id}" for result in message.tool_results}
    return {f"message:{message.message_id}"}


class SessionLogRecorder:
    """Write each conversation message to the current session log once, in order.

    ``session`` returns the current session (it changes on /resume and /new)
    or None. ``notify`` tells the user about a failed write; a failure never
    ends the turn, and the message is retried before newer ones.
    """

    def __init__(
        self,
        session: Callable[[], Any],
        *,
        notify: Callable[[str], None] | None = None,
    ) -> None:
        self._session = session
        self._notify = notify
        # Messages that failed to reach the log; retried before new ones.
        self.unlogged_keys: set[str] = set()
        self._failure_reported = False

    def reset(self) -> None:
        """Forget pending retries, for a different session."""

        self.unlogged_keys.clear()
        self._failure_reported = False

    def _tell(self, text: str) -> None:
        if self._notify is not None:
            self._notify(text)

    def persist_new(self, conversation: ConversationManager, persisted_ids: set[str]) -> None:
        """Append messages not yet in the session log."""

        if self._session() is None:
            return
        history = list(conversation.history)
        for position, message in enumerate(history):
            keys = session_log_keys(message)
            if keys <= persisted_ids:
                continue
            if message.role == "user" and message.content.startswith("<system-reminder>"):
                persisted_ids |= keys
                continue
            if is_compact_summary_message(message):
                persisted_ids |= keys
                continue
            if not self.append(message, persisted_ids):
                # Keep the order: later messages wait for this one.
                for later in history[position + 1:]:
                    later_keys = session_log_keys(later)
                    if not later_keys <= persisted_ids:
                        self.unlogged_keys |= later_keys
                return

    def append(self, message: Message, persisted_ids: set[str]) -> bool:
        """Append one message; on a storage error remember it for a retry."""

        session = self._session()
        if session is None:
            return True
        keys = session_log_keys(message)
        try:
            session.append(message)
        except OSError as exc:
            self.unlogged_keys |= keys
            if not self._failure_reported:
                self._failure_reported = True
                self._tell(
                    f"会话记录写入失败（{exc}），这部分对话暂时不会进入长期记忆，之后会自动重试。"
                )
            return False
        persisted_ids |= keys
        self.unlogged_keys -= keys
        self._failure_reported = False
        return True

    def record_compaction(
        self,
        conversation: ConversationManager,
        persisted_ids: set[str],
        event: Any,
    ) -> None:
        """Log a compaction before the runtime replaces the history.

        ``event`` is the CompactNotification. It arrives while ``conversation``
        still holds the pre-compaction messages, so unsaved messages are
        flushed first. The kept tail is then marked as logged: after the
        replacement it comes back as new objects that must not be written twice.
        """

        session = self._session()
        if session is None:
            return
        self.persist_new(conversation, persisted_ids)
        boundary = getattr(event, "boundary", None)
        if boundary is None:
            return
        from birdcode.memory.session import make_compact_boundary

        try:
            session.append_record(make_compact_boundary(boundary.summary, boundary.keep))
        except OSError as exc:
            self._tell(f"压缩记录写入会话记录失败（{exc}），长期记忆可能缺少这次压缩的摘要。")
        for message in boundary.keep:
            persisted_ids |= session_log_keys(message)


__all__ = ["SessionLogRecorder", "session_log_keys"]
