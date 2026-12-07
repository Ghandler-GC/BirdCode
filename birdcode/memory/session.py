from __future__ import annotations

import json
import logging
import random
import re
import string
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from enum import Enum
from pathlib import Path
from typing import IO, Any
from contextlib import contextmanager

from birdcode.locking import DEFAULT_LOCK_TIMEOUT, SidecarLock, state_ownership_lock

from birdcode.conversation import (
    ConversationManager,
    Message,
    ToolResultBlock,
    ToolUseBlock,
)
from birdcode.path_security import (
    absolute_path,
    ensure_secure_directory,
    secure_append_text,
    secure_atomic_write_text,
    secure_read_text,
    secure_remove_tree,
    secure_unlink,
)

SESSIONS_DIR = ".birdcode/sessions"
# Where FileHistory keeps one directory of file backups per session.
FILE_HISTORY_DIR = ".birdcode/file-history"
TITLE_MAX_LENGTH = 50

SESSION_SUMMARY_PROMPT = (
    "你是一个对话摘要助手。请根据下面的对话内容，用一句话总结这个会话的主要内容。"
    "只输出摘要文本，不要加任何前缀或标点符号外的修饰。不要调用任何工具。"
)

TIME_GAP_THRESHOLD = timedelta(hours=24)
log = logging.getLogger(__name__)
_SESSION_ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}\Z")


def _is_valid_session_id(session_id: str) -> bool:
    return bool(_SESSION_ID_PATTERN.fullmatch(session_id)) and session_id not in {
        ".",
        "..",
    }


def _ensure_private_directory(path: Path, *, root: Path) -> None:
    ensure_secure_directory(path, root=root, mode=0o700)


def _atomic_write_private(path: Path, content: str, *, root: Path) -> None:
    secure_atomic_write_text(path, content, root=root, mode=0o600)


def build_time_gap_message(last_active: datetime) -> Message | None:
    """Return a resume reminder when a session has been inactive for a day."""
    if last_active.tzinfo is None:
        last_active = last_active.replace(tzinfo=timezone.utc)
    now = datetime.now(timezone.utc)
    if now - last_active < TIME_GAP_THRESHOLD:
        return None
    return Message(
        role="user",
        content=(
            "这个会话已经有一段时间没有使用了，代码可能有变更。"
            "继续操作前请重新检查相关文件的当前内容。"
        ),
    )


# ---------------------------------------------------------------------------
# RecordType & SessionRecord
# ---------------------------------------------------------------------------


class RecordType(str, Enum):
    SYSTEM_PROMPT = "system_prompt"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL_RESULT = "tool_result"
    COMPRESSION = "compression"
    # Layer-2 compact 标记。auto_compact 压缩对话记录时写入。
    # 内容为结构化载荷（参见 make_compact_boundary / parse_compact_boundary），
    # 包含摘要文本和原样保留的 keep 尾部（以序列化 record 形式内联），
    # 使 resume 可以仅凭此标记重建压缩后的状态，无需重放标记之前的原始前缀。
    COMPACT_BOUNDARY = "compact_boundary"
    # /rewind 回退对话时写入。记录被回退到的那条用户请求的开头文字，
    # 长期记忆提取据此丢弃被撤销的对话（会话恢复不读取 JSONL）。
    REWIND = "rewind"


@dataclass
class SessionRecord:
    type: RecordType
    content: Any
    timestamp: datetime
    tool_use_id: str | None = None
    is_error: bool = False
    message_id: str | None = None

    def to_jsonl(self) -> str:
        data: dict[str, Any] = {
            "type": self.type.value,
            "content": self.content,
            "timestamp": self.timestamp.isoformat(),
        }
        if self.tool_use_id is not None:
            data["tool_use_id"] = self.tool_use_id
        if self.message_id is not None:
            data["message_id"] = self.message_id
        if self.type == RecordType.TOOL_RESULT:
            data["is_error"] = self.is_error
        return json.dumps(data, ensure_ascii=False)

    @classmethod
    def from_jsonl(cls, line: str) -> SessionRecord | None:
        try:
            data = json.loads(line)
            return cls(
                type=RecordType(data["type"]),
                content=data["content"],
                timestamp=datetime.fromisoformat(data["timestamp"]),
                tool_use_id=data.get("tool_use_id"),
                is_error=data.get("is_error", False),
                message_id=data.get("message_id"),
            )
        except (json.JSONDecodeError, KeyError, ValueError):
            return None

    @classmethod
    def from_message(cls, message: Message) -> list[SessionRecord]:
        now = datetime.now(timezone.utc)
        records: list[SessionRecord] = []

        if message.tool_results:
            for tr in message.tool_results:
                records.append(
                    cls(
                        type=RecordType.TOOL_RESULT,
                        content=tr.content,
                        timestamp=now,
                        tool_use_id=tr.tool_use_id,
                        is_error=tr.is_error,
                        message_id=message.message_id,
                    )
                )
        elif message.role == "assistant":
            if message.tool_uses:
                content_blocks: list[dict[str, Any]] = []
                if message.content:
                    content_blocks.append({"type": "text", "text": message.content})
                for tu in message.tool_uses:
                    content_blocks.append(
                        {
                            "type": "tool_use",
                            "id": tu.tool_use_id,
                            "name": tu.tool_name,
                            "input": tu.arguments,
                        }
                    )
                records.append(
                    cls(
                        type=RecordType.ASSISTANT,
                        content=content_blocks,
                        timestamp=now,
                        message_id=message.message_id,
                    )
                )
            else:
                records.append(
                    cls(
                        type=RecordType.ASSISTANT,
                        content=message.content,
                        timestamp=now,
                        message_id=message.message_id,
                    )
                )
        else:
            records.append(
                cls(
                    type=RecordType.USER,
                    content=message.content,
                    timestamp=now,
                    message_id=message.message_id,
                )
            )

        return records


# ---------------------------------------------------------------------------
# Compact boundary 载荷（摘要 + 内联的 keep 尾部）
# ---------------------------------------------------------------------------


def _message_to_record_dicts(message: Message) -> list[dict[str, Any]]:
    """将单条 Message 序列化为与磁盘存储格式一致的 record-dict 列表。

    复用 SessionRecord.from_message，使内联的 keep 尾部与正常追加消息的持久化
    结果逐字节一致（assistant 的 tool_uses 变为 content-blocks 列表，每个
    tool_result 独立成一条 record）。这保证了 tool_use↔tool_result 配对的
    无损往返——不像纯 role+content 文本导出那样会丢失 tool call 的关联关系。
    """
    dicts: list[dict[str, Any]] = []
    for rec in SessionRecord.from_message(message):
        data: dict[str, Any] = {"type": rec.type.value, "content": rec.content}
        if rec.tool_use_id is not None:
            data["tool_use_id"] = rec.tool_use_id
        if rec.message_id is not None:
            data["message_id"] = rec.message_id
        if rec.type == RecordType.TOOL_RESULT:
            data["is_error"] = rec.is_error
        dicts.append(data)
    return dicts


def make_compact_boundary(summary: str, keep: list[Message]) -> SessionRecord:
    """构建供人工检查的 COMPACT_BOUNDARY 日志记录。

    `keep` 是 auto_compact 原样保留的近期尾部消息。将其存储在 boundary record
    内部，可以让 JSONL 独立呈现本次压缩结果；会话恢复不会读取这条记录。
    """
    keep_dicts: list[dict[str, Any]] = []
    for msg in keep:
        keep_dicts.extend(_message_to_record_dicts(msg))
    payload = {"summary": summary, "keep": keep_dicts}
    return SessionRecord(
        type=RecordType.COMPACT_BOUNDARY,
        content=payload,
        timestamp=datetime.now(timezone.utc),
    )


REWIND_TEXT_LENGTH = 200


def make_rewind_marker(user_text: str, *, message_id: str | None = None) -> SessionRecord:
    """Record that the conversation was rewound to before one user request.

    ``message_id`` names the request exactly; the text is kept for markers
    whose id cannot be found in the log (and for logs written before ids).
    """
    content: dict[str, str] = {"user_text": user_text[:REWIND_TEXT_LENGTH]}
    if message_id:
        content["message_id"] = message_id
    return SessionRecord(
        type=RecordType.REWIND,
        content=content,
        timestamp=datetime.now(timezone.utc),
    )


def parse_compact_boundary(record: SessionRecord) -> tuple[str, list[Message]]:
    """解析人工日志中的压缩记录，返回 (summary, keep_messages)。

    对遗留或格式异常的 payload 降级返回 ("", [])。该函数不参与会话恢复。
    """
    content = record.content
    if not isinstance(content, dict):
        return "", []
    summary = content.get("summary", "")
    keep_raw = content.get("keep", [])
    keep_records: list[SessionRecord] = []
    for item in keep_raw if isinstance(keep_raw, list) else []:
        if not isinstance(item, dict) or "type" not in item:
            continue
        try:
            keep_records.append(
                SessionRecord(
                    type=RecordType(item["type"]),
                    content=item.get("content"),
                    timestamp=record.timestamp,
                    tool_use_id=item.get("tool_use_id"),
                    is_error=item.get("is_error", False),
                    message_id=item.get("message_id"),
                )
            )
        except ValueError:
            continue
    return summary, records_to_messages(keep_records)


# ---------------------------------------------------------------------------
# Record ↔ Message 转换
# ---------------------------------------------------------------------------


def records_to_messages(records: list[SessionRecord]) -> list[Message]:
    messages: list[Message] = []
    pending_tool_results: list[ToolResultBlock] = []
    pending_tool_result_message_id: str | None = None

    for record in records:
        if record.type == RecordType.TOOL_RESULT:
            if pending_tool_result_message_id is None:
                pending_tool_result_message_id = record.message_id
            pending_tool_results.append(
                ToolResultBlock(
                    tool_use_id=record.tool_use_id or "",
                    content=(
                        record.content
                        if isinstance(record.content, str)
                        else json.dumps(record.content)
                    ),
                    is_error=record.is_error,
                )
            )
            continue

        if pending_tool_results:
            messages.append(
                Message(
                    role="user",
                    content="",
                    tool_results=pending_tool_results,
                    message_id=pending_tool_result_message_id or uuid.uuid4().hex,
                )
            )
            pending_tool_results = []
            pending_tool_result_message_id = None

        if record.type == RecordType.SYSTEM_PROMPT:
            continue

        if record.type == RecordType.COMPRESSION:
            messages.append(
                Message(
                    role="user",
                    content="本次会话延续自之前的对话，因上下文空间不足进行了压缩。以下是早期对话的摘要：\n\n"
                    + (record.content or ""),
                )
            )
            continue

        if record.type == RecordType.COMPACT_BOUNDARY:
            # 内联展开：摘要作为 user 消息，后接原样保留的 keep 尾部。
            # resume() 通常已预裁剪到最后一个 boundary，所以这里只会处理
            # 权威的那一条；但在此展开可以保证 records_to_messages 对任何
            # 直接调用者都保持自洽。
            summary, keep_messages = parse_compact_boundary(record)
            messages.append(
                Message(
                    role="user",
                    content="本次会话延续自之前的对话，因上下文空间不足进行了压缩。以下是早期对话的摘要：\n\n"
                    + summary,
                )
            )
            messages.extend(keep_messages)
            continue

        if record.type == RecordType.USER:
            messages.append(
                Message(
                    role="user",
                    content=record.content or "",
                    message_id=record.message_id or uuid.uuid4().hex,
                )
            )
        elif record.type == RecordType.ASSISTANT:
            if isinstance(record.content, list):
                text = ""
                tool_uses: list[ToolUseBlock] = []
                for block in record.content:
                    if not isinstance(block, dict):
                        continue
                    if block.get("type") == "text":
                        text += block.get("text", "")
                    elif block.get("type") == "tool_use":
                        tool_uses.append(
                            ToolUseBlock(
                                tool_use_id=block.get("id", ""),
                                tool_name=block.get("name", ""),
                                arguments=block.get("input", {}),
                            )
                        )
                messages.append(
                    Message(
                        role="assistant",
                        content=text,
                        tool_uses=tool_uses,
                        message_id=record.message_id or uuid.uuid4().hex,
                    )
                )
            else:
                messages.append(
                    Message(
                        role="assistant",
                        content=record.content or "",
                        message_id=record.message_id or uuid.uuid4().hex,
                    )
                )

    if pending_tool_results:
        messages.append(
            Message(
                role="user",
                content="",
                tool_results=pending_tool_results,
                message_id=pending_tool_result_message_id or uuid.uuid4().hex,
            )
        )

    return messages


# ---------------------------------------------------------------------------
# 消息链校验
# ---------------------------------------------------------------------------


def validate_message_chain(records: list[SessionRecord]) -> int:
    last_valid = 0
    pending_tool_uses: set[str] = set()

    for i, record in enumerate(records):
        if record.type == RecordType.ASSISTANT and isinstance(record.content, list):
            for block in record.content:
                if isinstance(block, dict) and block.get("type") == "tool_use":
                    tool_id = block.get("id", "")
                    if tool_id:
                        pending_tool_uses.add(tool_id)

        if record.type == RecordType.TOOL_RESULT and record.tool_use_id:
            pending_tool_uses.discard(record.tool_use_id)

        if not pending_tool_uses:
            last_valid = i + 1

    return last_valid


# ---------------------------------------------------------------------------
# SessionMeta
# ---------------------------------------------------------------------------


@dataclass
class SessionMeta:
    id: str
    repository_root: str = ""
    workspace_root: str = ""
    managed_worktree_id: str | None = None
    title: str = ""
    summary: str = ""
    message_count: int = 0
    total_tokens: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    last_active: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    # Set when the owning process closes the session normally; a session whose
    # ended_at is older than last_active was resumed or did not exit cleanly.
    ended_at: datetime | None = None
    # False for ``birdcode -p`` (scripts, evaluations, pane teammates): nobody
    # typed the conversation, so long-term memory does not learn from it.
    interactive: bool = True

    def save(self, path: Path, *, root: Path | None = None) -> None:
        data = {
            "id": self.id,
            "repository_root": self.repository_root,
            "workspace_root": self.workspace_root,
            "managed_worktree_id": self.managed_worktree_id,
            "title": self.title,
            "summary": self.summary,
            "message_count": self.message_count,
            "total_tokens": self.total_tokens,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "created_at": self.created_at.isoformat(),
            "last_active": self.last_active.isoformat(),
            "ended_at": self.ended_at.isoformat() if self.ended_at else None,
            "interactive": self.interactive,
        }
        candidate = absolute_path(path)
        security_root = absolute_path(root) if root is not None else Path(candidate.anchor)
        _atomic_write_private(
            candidate,
            json.dumps(data, ensure_ascii=False, indent=2),
            root=security_root,
        )

    @classmethod
    def load(cls, path: Path, *, root: Path | None = None) -> SessionMeta | None:
        try:
            candidate = absolute_path(path)
            security_root = absolute_path(root) if root is not None else Path(candidate.anchor)
            data = json.loads(secure_read_text(candidate, root=security_root))
            total_tokens = int(data.get("total_tokens", 0))
            input_tokens = int(data.get("input_tokens", total_tokens))
            output_tokens = int(data.get("output_tokens", 0))
            return cls(
                id=data["id"],
                repository_root=data.get("repository_root", ""),
                workspace_root=data.get("workspace_root", ""),
                managed_worktree_id=data.get("managed_worktree_id"),
                title=data.get("title", ""),
                summary=data.get("summary", ""),
                message_count=data.get("message_count", 0),
                total_tokens=total_tokens,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                created_at=datetime.fromisoformat(data["created_at"]),
                last_active=datetime.fromisoformat(data["last_active"]),
                ended_at=(
                    datetime.fromisoformat(data["ended_at"])
                    if data.get("ended_at")
                    else None
                ),
                interactive=data.get("interactive", True) is not False,
            )
        except (FileNotFoundError, json.JSONDecodeError, KeyError, ValueError):
            return None


# ---------------------------------------------------------------------------
# Session（活跃会话句柄）
# ---------------------------------------------------------------------------


class Session:
    def __init__(
        self,
        session_id: str,
        file: IO[str] | None,
        meta: SessionMeta,
        sessions_dir: Path,
        ownership: SidecarLock | None = None,
    ) -> None:
        self.session_id = session_id
        self._file = file
        self.meta = meta
        self._sessions_dir = sessions_dir
        self._security_root = sessions_dir.parent.parent
        self._ownership = ownership or state_ownership_lock(
            sessions_dir / f"{session_id}.meta"
        ).acquire()
        self._closed = False

    def _assert_open(self) -> None:
        if self._closed:
            raise RuntimeError("session is closed")
        self._ownership.assert_owned()

    def append(self, message: Message) -> None:
        """Append an observational JSONL record and update catalog metadata.

        LangGraph checkpoint state remains the only source used for resume.
        """
        self._assert_open()
        # Write first: a failed write raises and must leave the catalog as it
        # was, so the caller's retry neither double-counts nor loses a title.
        self._append_records(SessionRecord.from_message(message))
        self.meta.message_count += 1
        self.meta.last_active = datetime.now(timezone.utc)

        if not self.meta.title and message.role == "user" and message.content:
            self.meta.title = message.content[:TITLE_MAX_LENGTH]

        self._save_meta()

    def read_records(self) -> list[SessionRecord]:
        """Records already in this session's JSONL log (empty when unreadable)."""
        self._assert_open()
        try:
            text = secure_read_text(
                self._sessions_dir / f"{self.session_id}.jsonl",
                root=self._security_root,
            )
        except FileNotFoundError:
            return []
        except (OSError, UnicodeError, ValueError) as exc:
            log.warning("Unable to read observational session JSONL: %s", exc)
            return []
        records = (SessionRecord.from_jsonl(line) for line in text.splitlines())
        return [record for record in records if record is not None]

    def append_record(self, record: SessionRecord) -> None:
        """Append a human-readable event without making it resume state."""
        self._assert_open()
        self.meta.last_active = datetime.now(timezone.utc)
        self._append_records([record])
        self._save_meta()

    def update_usage(self, *, input_tokens: int, output_tokens: int) -> None:
        """Persist cumulative runtime usage used when resuming this session."""
        self._assert_open()
        self.meta.input_tokens = max(input_tokens, 0)
        self.meta.output_tokens = max(output_tokens, 0)
        self.meta.total_tokens = self.meta.input_tokens + self.meta.output_tokens
        self.meta.last_active = datetime.now(timezone.utc)
        self._save_meta()

    def _append_records(self, records: list[SessionRecord]) -> None:
        """Append records; ``OSError`` propagates so callers can retry in order.

        A record that cannot be serialized is skipped: retrying it would fail
        the same way and hold back every later message.
        """
        try:
            payload = "".join(record.to_jsonl() + "\n" for record in records)
        except (TypeError, ValueError) as exc:
            log.warning("Unable to serialize observational session JSONL: %s", exc)
            return
        target = self._file
        if target is None:
            secure_append_text(
                self._sessions_dir / f"{self.session_id}.jsonl",
                payload,
                root=self._security_root,
                locked=False,  # The session lifecycle guarantees one writer.
            )
            return
        target.write(payload)
        target.flush()

    def _save_meta(self) -> None:
        self._assert_open()
        try:
            self.meta.save(
                self._sessions_dir / f"{self.session_id}.meta",
                root=self._security_root,
            )
        except OSError as exc:
            log.warning("Unable to update session catalog metadata: %s", exc)

    def close(self) -> None:
        if self._closed:
            return
        self.meta.ended_at = datetime.now(timezone.utc)
        self._save_meta()
        self._closed = True
        try:
            if self._file is not None and not self._file.closed:
                self._file.flush()
                self._file.close()
        finally:
            self._ownership.close()


# ---------------------------------------------------------------------------
# ResumeResult
# ---------------------------------------------------------------------------


@dataclass
class ResumeResult:
    session: Session
    messages: list[Message]
    last_active: datetime


# ---------------------------------------------------------------------------
# Session 摘要生成
# ---------------------------------------------------------------------------


async def generate_session_summary(
    model: Any, conversation: ConversationManager, protocol: str
) -> str:
    del protocol
    from birdcode.langgraph_runtime.text_call import complete_text

    recent = conversation.history[-10:]
    if not recent:
        return ""

    history = [Message(role="user", content=SESSION_SUMMARY_PROMPT), *recent]
    history.append(
        Message(role="user", content="请用一句话总结上面的对话内容。不要调用工具。")
    )

    try:
        completion = await complete_text(model, history, system=SESSION_SUMMARY_PROMPT)
    except Exception:
        return ""

    return completion.text.strip()


# ---------------------------------------------------------------------------
# SessionManager
# ---------------------------------------------------------------------------


def _generate_session_id() -> str:
    now = datetime.now()
    suffix = "".join(random.choices(string.ascii_lowercase + string.digits, k=4))
    return f"session_{now.strftime('%Y%m%d_%H%M%S')}_{suffix}"


class SessionManager:
    def __init__(
        self,
        work_dir: str,
        *,
        repository_root: str | Path | None = None,
        managed_worktree_id: str | None = None,
    ) -> None:
        workspace_root = absolute_path(work_dir)
        self._sessions_dir = workspace_root / SESSIONS_DIR
        self._repository_root = str(
            Path(repository_root or workspace_root).expanduser().resolve()
        )
        self._workspace_root = str(workspace_root)
        self._managed_worktree_id = managed_worktree_id
        _ensure_private_directory(self._sessions_dir, root=workspace_root)

    def create(self, *, interactive: bool = True) -> Session:
        # A generated name is only a candidate until ownership and publication.
        while True:
            session_id = _generate_session_id()
            path = self._sessions_dir / f"{session_id}.meta"
            ownership = state_ownership_lock(path).acquire()
            if not path.exists():
                break
            ownership.close()
        meta = SessionMeta(
            id=session_id,
            repository_root=self._repository_root,
            workspace_root=self._workspace_root,
            managed_worktree_id=self._managed_worktree_id,
            interactive=interactive,
        )
        try:
            meta.save(path, root=Path(self._workspace_root))
        except BaseException:
            ownership.close()
            raise
        return Session(
            session_id=session_id,
            file=None,
            meta=meta,
            sessions_dir=self._sessions_dir,
            ownership=ownership,
        )

    def list(self) -> list[SessionMeta]:
        metas: list[SessionMeta] = []
        for meta_path in self._sessions_dir.glob("*.meta"):
            meta = SessionMeta.load(meta_path, root=Path(self._workspace_root))
            if meta is not None:
                metas.append(meta)
        metas.sort(key=lambda m: m.last_active, reverse=True)
        return metas

    def resume(
        self, session_id: str, *, timeout: float = DEFAULT_LOCK_TIMEOUT,
    ) -> ResumeResult | None:
        if not _is_valid_session_id(session_id):
            return None
        meta_path = self._sessions_dir / f"{session_id}.meta"
        ownership = state_ownership_lock(meta_path, timeout=timeout).acquire()
        try:
            result = self._resume_owned(session_id, ownership)
        except BaseException:
            ownership.close()
            raise
        if result is None:
            ownership.close()
        return result

    def _resume_owned(self, session_id: str, ownership: SidecarLock) -> ResumeResult | None:
        meta_path = self._sessions_dir / f"{session_id}.meta"
        meta = SessionMeta.load(meta_path, root=Path(self._workspace_root))
        if meta is None:
            return None
        if meta.workspace_root:
            try:
                recorded_workspace = str(
                    Path(meta.workspace_root).expanduser().resolve()
                )
            except OSError:
                return None
            if recorded_workspace != self._workspace_root:
                return None
        session = Session(
            session_id=session_id,
            file=None,
            meta=meta,
            sessions_dir=self._sessions_dir,
            ownership=ownership,
        )

        return ResumeResult(
            session=session,
            messages=[],
            last_active=meta.last_active,
        )

    @contextmanager
    def deletion_guard(self, session_id: str, *, timeout: float = DEFAULT_LOCK_TIMEOUT):
        """Own the session before deleting either checkpoints or catalog files."""
        if not _is_valid_session_id(session_id):
            raise ValueError("invalid session id")
        with state_ownership_lock(self._sessions_dir / f"{session_id}.meta", timeout=timeout):
            yield

    def read_transcript_if_idle(self, session_id: str) -> str | None:
        """Return the JSONL transcript, or None while another owner holds it.

        The ownership lock is held only while reading, so a session that is
        being resumed or is still running is never read half-written.
        """
        if not _is_valid_session_id(session_id):
            return None
        try:
            with self.deletion_guard(session_id, timeout=0):
                return secure_read_text(
                    self._sessions_dir / f"{session_id}.jsonl",
                    root=Path(self._workspace_root),
                )
        except TimeoutError:
            return None
        except FileNotFoundError:
            return ""
        except (OSError, UnicodeError, ValueError):
            return None

    def delete(self, session_id: str, *, timeout: float = DEFAULT_LOCK_TIMEOUT) -> bool:
        if not _is_valid_session_id(session_id):
            return False
        with self.deletion_guard(session_id, timeout=timeout):
            return self._delete_owned(session_id)

    def _delete_owned(self, session_id: str) -> bool:
        jsonl_path = self._sessions_dir / f"{session_id}.jsonl"
        meta_path = self._sessions_dir / f"{session_id}.meta"

        deleted = False
        deleted = secure_unlink(
            jsonl_path, root=Path(self._workspace_root)
        ) or deleted
        deleted = secure_unlink(
            meta_path, root=Path(self._workspace_root)
        ) or deleted
        self._delete_file_history(session_id)
        return deleted

    def _delete_file_history(self, session_id: str) -> None:
        """Remove the session's file backups (copies of project files)."""
        workspace = Path(self._workspace_root)
        try:
            secure_remove_tree(workspace / FILE_HISTORY_DIR / session_id, root=workspace)
        except OSError as exc:
            # The catalog is already gone; a left-over backup is logged, not fatal.
            log.warning("Unable to delete file history of session %s: %s", session_id, exc)

    def cleanup(self, max_age_days: int | None) -> int:
        """Remove expired catalog files only.

        ``None`` keeps every session. Production callers should use
        ``cleanup_expired_sessions`` so the authoritative LangGraph checkpoint
        is deleted first.
        """
        if max_age_days is None:
            return 0
        expired = self.expired_session_ids(max_age_days)
        removed = 0
        for session_id in expired:
            try:
                with self.deletion_guard(session_id, timeout=0):
                    if session_id in self.expired_session_ids(max_age_days):
                        removed += self._delete_owned(session_id)
            except TimeoutError:
                continue
        return removed

    def expired_session_ids(self, max_age_days: int) -> list[str]:
        cutoff = datetime.now(timezone.utc) - timedelta(days=max_age_days)
        expired: list[str] = []
        for meta_path in list(self._sessions_dir.glob("*.meta")):
            meta = SessionMeta.load(meta_path, root=Path(self._workspace_root))
            if (
                meta is not None
                and _is_valid_session_id(meta.id)
                and meta.last_active < cutoff
            ):
                expired.append(meta.id)
        return expired


async def cleanup_expired_sessions(
    manager: SessionManager,
    runtime: Any,
    max_age_days: int | None,
    *,
    memory_store: Any | None = None,
) -> int:
    """Delete checkpoint state before removing its human-readable catalog.

    ``None`` (the default configuration) keeps every session: sessions are
    the source material for long-term memory and must not disappear silently.
    The memory recap of each deleted session is removed from ``memory_store``.
    """

    if max_age_days is None:
        return 0
    removed = 0
    for session_id in manager.expired_session_ids(max_age_days):
        try:
            with manager.deletion_guard(session_id, timeout=0):
                # The catalog may have been refreshed since the initial scan.
                if session_id not in manager.expired_session_ids(max_age_days):
                    continue
                deleted_checkpoint = await runtime.delete_session(session_id)
                if deleted_checkpoint and manager._delete_owned(session_id):
                    removed += 1
                    if memory_store is not None:
                        memory_store.forget_session(session_id)
        except TimeoutError:
            continue
        except Exception as exc:  # noqa: BLE001 - preserve catalog on storage failure
            log.warning("Unable to delete expired checkpoint %s: %s", session_id, exc)
            continue

    return removed
