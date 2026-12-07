from __future__ import annotations

import json
import re
import time
import uuid
import shutil
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from birdcode.runtime.tool_journal import derived_id
from birdcode.path_security import (
    absolute_path,
    ensure_no_link_components,
    ensure_secure_directory,
    is_link_like,
    secure_atomic_write_text,
    secure_read_text,
    secure_move,
    secure_unlink,
)


@dataclass
class MailboxMessage:
    id: str
    from_agent: str
    to_agent: str
    content: str
    summary: str = ""
    message_type: str = "text"  # text | shutdown_request | shutdown_response
    timestamp: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)
    # Set when the message is one effect of an idempotent operation; its id is
    # then derived from the operation's key, and the mailbox keeps a record of
    # its delivery after it is consumed (see Mailbox.delivered).
    operation_key: str = ""


    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MailboxMessage:
        if not isinstance(data, dict):
            raise ValueError("Mailbox message must be an object")
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


# Per-recipient directory of delivery records for consumed operation messages.
_DELIVERED_DIR = ".delivered"
_OPERATION_MESSAGE_ID = re.compile(r"[0-9a-f]{32}")


def operation_message_id(operation_key: str, *parts: str) -> str:
    """The id of one message an operation sends (one per purpose and recipient).

    Repeating the operation gives the same ids, so its messages are not
    delivered twice.
    """
    return derived_id(operation_key, "mailbox", *parts)


def _is_operation_message(message: MailboxMessage) -> bool:
    return bool(message.operation_key) and bool(
        _OPERATION_MESSAGE_ID.fullmatch(message.id)
    )


class MailboxBatch(list[MailboxMessage]):
    """Claimed messages stay recoverable until the handler confirms success."""

    def __init__(self, root: Path) -> None:
        super().__init__()
        self._root = root
        # (original, claimed, id of an operation message or None)
        self._claimed: list[tuple[Path, Path, str | None]] = []

    def acknowledge(self) -> None:
        while self._claimed:
            original, claimed, operation_message = self._claimed[0]
            if operation_message is not None:
                # Recorded before the message disappears, so a sender that
                # recovers after a crash can still prove the delivery. If the
                # record cannot be written the claimed file stays: it is the
                # proof instead.
                record_dir = original.parent / _DELIVERED_DIR
                ensure_secure_directory(record_dir, root=self._root)
                secure_atomic_write_text(
                    record_dir / operation_message, "", root=self._root
                )
            secure_unlink(claimed, root=self._root)
            self._claimed.pop(0)

    def retry(self) -> None:
        while self._claimed:
            original, claimed, _ = self._claimed[0]
            secure_move(claimed, original, root=self._root, exclusive=True)
            self._claimed.pop(0)


@contextmanager
def consume_messages(mailbox, agent_id: str):
    batch = mailbox.consume(agent_id)
    try:
        yield batch
    except BaseException:
        if isinstance(batch, MailboxBatch):
            batch.retry()
        raise
    else:
        if isinstance(batch, MailboxBatch):
            batch.acknowledge()


class Mailbox:
    def __init__(self, base_dir: str | Path) -> None:
        self._base_dir = absolute_path(base_dir)
        self._root = self._base_dir.parent
        self._consumer_id = uuid.uuid4().hex
        ensure_secure_directory(self._base_dir, root=self._root)

    def _agent_dir(self, agent_id: str) -> Path:
        if not agent_id or agent_id in {".", ".."} or "/" in agent_id or "\\" in agent_id:
            raise ValueError("agent id must be one path component")
        return self._base_dir / agent_id


    def write(self, agent_id: str, message: MailboxMessage) -> bool:
        """Deliver *message*; False when this operation message already was.

        A message with an ``operation_key`` is delivered at most once per
        recipient: repeating the operation finds the earlier delivery.
        """
        d = self._agent_dir(agent_id)
        ensure_secure_directory(d, root=self._root)
        if _is_operation_message(message) and self.delivered(agent_id, message.id):
            return False
        filename = f"{message.timestamp:.6f}_{message.id}.json"
        destination = d / filename
        secure_atomic_write_text(
            destination,
            json.dumps(message.to_dict(), ensure_ascii=False),
            root=self._root,
            overwrite=False,
        )
        return True

    def delivered(self, agent_id: str, message_id: str) -> bool | None:
        """Whether an operation message with *message_id* reached *agent_id*.

        True while it waits, while a consumer holds it, and after it was
        consumed (its delivery record). False when none of these exist. None
        when the recipient has no mailbox directory, which also follows a
        cleanup, so absence proves nothing.
        """
        if not _OPERATION_MESSAGE_ID.fullmatch(message_id):
            raise ValueError("not an operation message id")
        d = self._agent_dir(agent_id)
        try:
            ensure_no_link_components(d, root=self._root, allow_missing=False)
        except FileNotFoundError:
            return None
        suffix = f"_{message_id}.json"
        if any(f.name.endswith(suffix) for f in d.iterdir() if f.is_file()):
            return True
        processing = d / ".processing"
        if processing.is_dir() and not is_link_like(processing):
            for consumer in processing.iterdir():
                if consumer.is_dir() and not is_link_like(consumer) and any(
                    f.name.endswith(suffix) for f in consumer.iterdir()
                ):
                    return True
        record = d / _DELIVERED_DIR / message_id
        return record.is_file() and not is_link_like(record)

    def read(self, agent_id: str) -> list[MailboxMessage]:
        d = self._agent_dir(agent_id)
        try:
            ensure_no_link_components(d, root=self._root, allow_missing=False)
        except OSError:
            return []
        messages: list[MailboxMessage] = []
        for f in sorted(d.iterdir()):
            if f.suffix != ".json" or is_link_like(f) or not f.is_file():
                continue
            try:
                data = json.loads(secure_read_text(f, root=self._root))
                messages.append(MailboxMessage.from_dict(data))
            except (OSError, UnicodeError, ValueError, KeyError, TypeError):
                continue
        return messages

    def consume(self, agent_id: str) -> MailboxBatch:
        d = self._agent_dir(agent_id)
        try:
            ensure_no_link_components(d, root=self._root, allow_missing=False)
        except OSError:
            return MailboxBatch(self._root)
        messages = MailboxBatch(self._root)
        try:
            for f in sorted(d.iterdir()):
                if f.suffix != ".json" or is_link_like(f) or not f.is_file():
                    continue
                processing = d / ".processing" / self._consumer_id
                ensure_secure_directory(processing, root=self._root)
                claimed = processing / f"{uuid.uuid4().hex}_{f.name}"
                try:
                    # Rename arbitrates consumers before either one reads the file.
                    secure_move(f, claimed, root=self._root)
                except FileNotFoundError:
                    continue
                try:
                    data = json.loads(secure_read_text(claimed, root=self._root))
                    message = MailboxMessage.from_dict(data)
                except (OSError, UnicodeError, ValueError, KeyError, TypeError):
                    secure_move(claimed, f, root=self._root, exclusive=True)
                    continue
                messages.append(message)
                messages._claimed.append(
                    (f, claimed, message.id if _is_operation_message(message) else None)
                )
        except BaseException:
            messages.retry()
            raise
        return messages

    def broadcast(
        self,
        team_members: list[str],
        message: MailboxMessage,
        exclude: str = "",
    ) -> None:
        for agent_id in team_members:
            if agent_id == exclude:
                continue
            self.write(agent_id, message)


    def cleanup(self, agent_id: str) -> None:
        d = self._agent_dir(agent_id)
        try:
            ensure_no_link_components(d, root=self._root, allow_missing=False)
            shutil.rmtree(d)
        except FileNotFoundError:
            return

    def cleanup_all(self) -> None:
        try:
            ensure_no_link_components(
                self._base_dir, root=self._root, allow_missing=False
            )
        except OSError:
            return
        for d in self._base_dir.iterdir():
            if d.is_dir() and not is_link_like(d):
                self.cleanup(d.name)


def create_message(
    from_agent: str,
    to_agent: str,
    content: str,
    summary: str = "",
    message_type: str = "text",
    metadata: dict[str, Any] | None = None,
    *,
    message_id: str | None = None,
    operation_key: str = "",
) -> MailboxMessage:
    """A new message; an operation message passes its derived id and key."""
    if operation_key and not (message_id and _OPERATION_MESSAGE_ID.fullmatch(message_id)):
        raise ValueError("an operation message needs a derived 32-hex id")
    return MailboxMessage(
        id=message_id or uuid.uuid4().hex,
        from_agent=from_agent,
        to_agent=to_agent,
        content=content,
        summary=summary,
        message_type=message_type,
        timestamp=time.time(),
        metadata=metadata or {},
        operation_key=operation_key,
    )
