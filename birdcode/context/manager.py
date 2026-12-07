from __future__ import annotations

import hashlib
import json
import logging
import re
import shutil
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping

from birdcode.conversation import (
    ConversationManager,
    Message,
    ToolResultBlock,
    estimate_tokens,
)
from birdcode.path_security import (
    absolute_path,
    ensure_no_link_components,
    ensure_secure_directory,
    secure_append_text,
    secure_atomic_write_text,
    secure_read_text,
)

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------

SINGLE_RESULT_CHAR_LIMIT = 50_000
AGGREGATE_CHAR_LIMIT = 200_000
PREVIEW_CHARS = 2_000
# 落盘预览同时保留开头和结尾：Shell 日志、测试输出的报错通常在末尾。
PREVIEW_HEAD_CHARS = 1_500
PREVIEW_TAIL_CHARS = PREVIEW_CHARS - PREVIEW_HEAD_CHARS

SUMMARY_OUTPUT_RESERVE = 20_000
AUTO_COMPACT_SAFETY_MARGIN = 13_000
MANUAL_COMPACT_SAFETY_MARGIN = 3_000

# Layer 2 "保留近期原文"窗口（对应 Claude Code compact.ts 的
# buildPostCompactMessages messagesToKeep）。压缩时，尾部消息按 token 累计不超过
# KEEP_RECENT_TOKENS、或消息数不少于 MIN_KEEP_MESSAGES（取先满足的条件保底）保留原文，
# 不纳入摘要。累计超过 KEEP_MAX_TOKENS 时停止，防止单条超大消息吞掉整个窗口。
KEEP_RECENT_TOKENS = 10_000
MIN_KEEP_MESSAGES = 5
KEEP_MAX_TOKENS = 40_000

# 前缀 token 数低于此阈值时不值得做摘要——摘要往返的开销比回收的空间还大，
# 退化为不压缩、保留原始历史（避免「压了个寂寞」）。
MIN_SUMMARIZE_PREFIX_TOKENS = 2_000

# 压缩时由程序直接摘录的用户原话：总预算与单条上限（token 估算）。
USER_MESSAGES_TOKEN_BUDGET = 8_000
USER_MESSAGE_TOKEN_CAP = 500

# 压缩前原文落盘的子目录；摘要消息的 message_id 前缀，供会话日志识别。
COMPACT_TRANSCRIPT_SUBDIR = "compacted"
COMPACT_SUMMARY_ID_PREFIX = "compact-summary:"
_COMPACT_SUMMARY_LEADS = (
    "以下摘要替代了较早的对话",
    "本次会话延续自之前的对话",
)

PERSISTED_TAG = "<persisted-output>"

SESSION_SUBDIR = ".birdcode/session/tool-results"
RECOVERY_STATE_FILENAME = "recovery_state.json"


# ---------------------------------------------------------------------------
# 事件
# ---------------------------------------------------------------------------


@dataclass
class CompactBoundary:
    """Layer 2 压缩的结构化结果，上交给 session 日志层记录。

    `summary` 是大模型对被摘要前缀生成的摘要；`keep` 是 auto_compact 原样保留、
    未做改动的近期尾部消息。session 层可把二者写入便于人工检查的
    compact_boundary 记录；恢复始终读取 LangGraph SQLite checkpoint。
    """

    summary: str
    keep: list[Message]


@dataclass
class CompactEvent:
    before_tokens: int
    # 摘要成功时填充，调用方可据此持久化 compact_boundary 记录。
    # 未产出摘要时为 None。
    boundary: CompactBoundary | None = None
    # 重建后对话的 token 估算值，以及被摘要原文的落盘路径（未写成时为空）。
    after_tokens: int = 0
    transcript_path: str = ""


# ---------------------------------------------------------------------------
# 内容替换状态 — Design B（决策冻结，不做原地修改）
# ---------------------------------------------------------------------------

@dataclass
class ContentReplacementState:
    seen_ids: set[str] = field(default_factory=set)
    replacements: dict[str, str] = field(default_factory=dict)


@dataclass
class ContentReplacementRecord:
    tool_use_id: str
    replacement: str
    kind: str = "tool-result"


def create_replacement_state() -> ContentReplacementState:
    return ContentReplacementState()


def clone_replacement_state(src: ContentReplacementState) -> ContentReplacementState:
    return ContentReplacementState(
        seen_ids=set(src.seen_ids),
        replacements=dict(src.replacements),
    )


REPLACEMENT_RECORDS_FILENAME = "replacement_records.jsonl"


def append_replacement_records(
    session_dir: Path, records: list[ContentReplacementRecord]
) -> None:
    if not records:
        return
    session_dir = _ensure_private_directory(session_dir)
    path = session_dir / REPLACEMENT_RECORDS_FILENAME
    secure_append_text(
        path,
        "".join(
            json.dumps(
                {
                    "kind": record.kind,
                    "tool_use_id": record.tool_use_id,
                    "replacement": record.replacement,
                },
                ensure_ascii=False,
            )
            + "\n"
            for record in records
        ),
        root=Path(session_dir.anchor),
    )


def load_replacement_records(session_dir: Path) -> list[ContentReplacementRecord]:
    path = session_dir / REPLACEMENT_RECORDS_FILENAME
    try:
        content = secure_read_text(path, root=Path(session_dir.anchor))
    except (OSError, UnicodeError):
        return []
    out: list[ContentReplacementRecord] = []
    for line in content.splitlines(keepends=True):
        if not line.endswith("\n"):
            # A crash or a concurrent append can leave the final record partial.
            break
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        out.append(ContentReplacementRecord(
            kind=obj.get("kind", "tool-result"),
            tool_use_id=obj["tool_use_id"],
            replacement=obj["replacement"],
        ))
    return out


def reconstruct_replacement_state(
    messages: list[Message],
    records: list[ContentReplacementRecord],
    inherited_replacements: Mapping[str, str] | None = None,
) -> ContentReplacementState:
    state = create_replacement_state()
    candidate_ids: set[str] = set()
    for msg in messages:
        for tr in msg.tool_results:
            candidate_ids.add(tr.tool_use_id)
    state.seen_ids.update(candidate_ids)
    for r in records:
        if r.kind == "tool-result" and r.tool_use_id in candidate_ids:
            state.replacements[r.tool_use_id] = r.replacement
    if inherited_replacements:
        for tool_use_id, replacement in inherited_replacements.items():
            if tool_use_id in candidate_ids and tool_use_id not in state.replacements:
                state.replacements[tool_use_id] = replacement
    return state


# ---------------------------------------------------------------------------
# Session 目录管理
# ---------------------------------------------------------------------------

def _ensure_private_directory(path: Path, *, root: Path | None = None) -> Path:
    candidate = absolute_path(path)
    security_root = absolute_path(root) if root is not None else Path(candidate.anchor)
    return ensure_secure_directory(candidate, root=security_root, mode=0o700)


def ensure_session_dir(work_dir: str, session_id: str | None = None) -> Path:
    root = absolute_path(work_dir)
    session_dir = root / SESSION_SUBDIR
    if session_id:
        session_key = hashlib.sha256(session_id.encode("utf-8")).hexdigest()[:32]
        session_dir /= session_key
    return _ensure_private_directory(session_dir, root=root)


def remove_private_directory(path: Path) -> None:
    """Delete a session directory for good; a missing one is fine."""
    candidate = absolute_path(path)
    try:
        ensure_no_link_components(candidate, root=Path(candidate.anchor), allow_missing=False)
    except FileNotFoundError:
        return
    shutil.rmtree(candidate)


def cleanup_tool_results(session_dir: Path) -> None:
    candidate = absolute_path(session_dir)
    root = Path(candidate.anchor)
    try:
        ensure_no_link_components(candidate, root=root, allow_missing=False)
    except FileNotFoundError:
        return
    shutil.rmtree(candidate)
    _ensure_private_directory(candidate, root=root)


# ---------------------------------------------------------------------------
# Layer 1：大型工具结果落盘
# ---------------------------------------------------------------------------

def _content_digest(tool_use_id: str, content: str) -> str:
    digest = hashlib.sha256()
    digest.update(tool_use_id.encode("utf-8", errors="surrogatepass"))
    digest.update(b"\0")
    digest.update(content.encode("utf-8", errors="surrogatepass"))
    return digest.hexdigest()


def persist_tool_result(tool_use_id: str, content: str, session_dir: Path) -> Path:
    session_dir = _ensure_private_directory(session_dir)
    file_path = session_dir / f"{_content_digest(tool_use_id, content)}.txt"
    try:
        secure_atomic_write_text(
            file_path, content, root=Path(session_dir.anchor), overwrite=False,
        )
    except FileExistsError:
        if secure_read_text(file_path, root=Path(session_dir.anchor)) != content:
            raise ValueError(f"Content-addressed result failed integrity check: {file_path}")
    return file_path


def _persisted_preview_path(content: str, session_dir: Path) -> Path | None:
    marker = "完整内容已保存到：\n"
    if not content.startswith(PERSISTED_TAG) or marker not in content:
        return None
    raw_path = content.split(marker, 1)[1].split("\n", 1)[0]
    try:
        candidate = Path(raw_path).expanduser().resolve(strict=False)
        root = session_dir.expanduser().resolve(strict=False)
        candidate.relative_to(root)
    except (OSError, ValueError):
        return None
    return candidate


def _head_and_tail(content: str, head: int, tail: int) -> str:
    """Keep both ends of ``content`` and state how much was left out."""
    if len(content) <= head + tail:
        return content
    omitted = len(content) - head - tail
    return f"{content[:head]}\n…（中间省略 {omitted} 字符）…\n{content[-tail:]}"


def make_persisted_preview(content: str, file_path: Path) -> str:
    size_kb = len(content.encode("utf-8")) // 1024
    if len(content) <= PREVIEW_CHARS:
        label = "预览（全文）："
    else:
        label = f"预览（开头 {PREVIEW_HEAD_CHARS} 字符 + 结尾 {PREVIEW_TAIL_CHARS} 字符）："
    preview = _head_and_tail(content, PREVIEW_HEAD_CHARS, PREVIEW_TAIL_CHARS)
    return (
        f"{PERSISTED_TAG}\n"
        f"输出太大（{size_kb}KB），完整内容已保存到：\n"
        f"{file_path}\n"
        f"\n"
        f"{label}\n"
        f"{preview}\n"
        f"</persisted-output>"
    )


def _copy_message_with_results(
    msg: Message, new_tool_results: list[ToolResultBlock]
) -> Message:
    return Message(
        role=msg.role,
        content=msg.content,
        tool_uses=list(msg.tool_uses),
        tool_results=new_tool_results,
        thinking_blocks=list(msg.thinking_blocks),
        message_id=msg.message_id,
    )


def _apply_tool_result_budget_grouped(
    conversation: ConversationManager,
    session_dir: Path,
    state: ContentReplacementState,
) -> tuple[ConversationManager, list[ContentReplacementRecord]]:
    """
    Design B: 不 mutate 原 conversation。

    返回一个新的 ConversationManager，其中 tool_result.content 已根据 state.replacements
    应用了决策，并对本轮 fresh 候选执行了 Pass 1（单条超限）+ Pass 2（聚合超限）。
    已经发给模型的旧结果不再改写：改写历史中间会让其后的提示词缓存全部失效，
    上下文过长时由整体压缩处理。

    state 会被 mutate：本轮新决定的 id 进入 seen_ids，新决定替换的 id 进入 replacements。
    """
    new_records: list[ContentReplacementRecord] = []
    new_history: list[Message] = []

    for msg in conversation.history:
        if not msg.tool_results:
            new_history.append(msg)
            continue

        decisions: dict[str, str] = {}
        fresh: list[ToolResultBlock] = []

        for tr in msg.tool_results:
            if tr.tool_use_id in state.replacements:
                replacement = state.replacements[tr.tool_use_id]
                persisted_path = _persisted_preview_path(replacement, session_dir)
                persisted_missing = False
                if persisted_path is not None:
                    try:
                        ensure_no_link_components(
                            persisted_path,
                            root=session_dir,
                            allow_missing=False,
                        )
                        persisted_missing = not persisted_path.is_file()
                    except OSError:
                        persisted_missing = True
                if persisted_path is not None and persisted_missing:
                    persisted_path = persist_tool_result(
                        tr.tool_use_id, tr.content, session_dir
                    )
                    replacement = make_persisted_preview(tr.content, persisted_path)
                    state.replacements[tr.tool_use_id] = replacement
                    new_records.append(
                        ContentReplacementRecord(
                            tool_use_id=tr.tool_use_id,
                            replacement=replacement,
                        )
                    )
                decisions[tr.tool_use_id] = replacement
            elif tr.tool_use_id in state.seen_ids:
                decisions[tr.tool_use_id] = tr.content
            elif tr.content.startswith(PERSISTED_TAG):
                # 已被外部（如某些工具本身）打上 persisted-output 标签 —— 视为已知决策
                state.seen_ids.add(tr.tool_use_id)
                state.replacements[tr.tool_use_id] = tr.content
                decisions[tr.tool_use_id] = tr.content
                new_records.append(ContentReplacementRecord(
                    tool_use_id=tr.tool_use_id, replacement=tr.content,
                ))
            else:
                fresh.append(tr)

        # Pass 1：单条超限
        persisted_p1: set[str] = set()
        for tr in fresh:
            if len(tr.content) > SINGLE_RESULT_CHAR_LIMIT:
                fp = persist_tool_result(tr.tool_use_id, tr.content, session_dir)
                preview = make_persisted_preview(tr.content, fp)
                decisions[tr.tool_use_id] = preview
                state.replacements[tr.tool_use_id] = preview
                state.seen_ids.add(tr.tool_use_id)
                new_records.append(ContentReplacementRecord(
                    tool_use_id=tr.tool_use_id, replacement=preview,
                ))
                persisted_p1.add(tr.tool_use_id)

        # Pass 2：聚合超限
        remaining = [tr for tr in fresh if tr.tool_use_id not in persisted_p1]
        total = sum(len(c) for c in decisions.values()) + sum(
            len(tr.content) for tr in remaining
        )
        if total > AGGREGATE_CHAR_LIMIT:
            ranked = sorted(remaining, key=lambda tr: len(tr.content), reverse=True)
            for tr in ranked:
                if total <= AGGREGATE_CHAR_LIMIT:
                    break
                fp = persist_tool_result(tr.tool_use_id, tr.content, session_dir)
                preview = make_persisted_preview(tr.content, fp)
                old_len = len(tr.content)
                decisions[tr.tool_use_id] = preview
                state.replacements[tr.tool_use_id] = preview
                state.seen_ids.add(tr.tool_use_id)
                new_records.append(ContentReplacementRecord(
                    tool_use_id=tr.tool_use_id, replacement=preview,
                ))
                total -= old_len - len(preview)

        # 剩余未替换的 fresh 标记为"已见但未替换"
        for tr in fresh:
            if tr.tool_use_id not in state.replacements:
                state.seen_ids.add(tr.tool_use_id)
                decisions[tr.tool_use_id] = tr.content

        # 生成新的 tool_results，保持原始顺序
        new_tool_results = [
            ToolResultBlock(
                tool_use_id=tr.tool_use_id,
                content=decisions[tr.tool_use_id],
                is_error=tr.is_error,
            )
            for tr in msg.tool_results
        ]
        new_history.append(_copy_message_with_results(msg, new_tool_results))

    new_conv = ConversationManager()
    new_conv.history = new_history
    new_conv.env_injected = conversation.env_injected
    new_conv.ltm_injected = conversation.ltm_injected
    new_conv.last_input_tokens = conversation.last_input_tokens
    new_conv.baseline_tokens = conversation.baseline_tokens
    new_conv.anchor_count = conversation.anchor_count

    return new_conv, new_records


def _group_consecutive_tool_result_messages(
    conversation: ConversationManager,
) -> tuple[ConversationManager, bool]:
    grouped_history: list[Message] = []
    changed = False
    index = 0
    while index < len(conversation.history):
        message = conversation.history[index]
        if not message.tool_results:
            grouped_history.append(message)
            index += 1
            continue

        batch = [message]
        index += 1
        while (
            index < len(conversation.history)
            and conversation.history[index].tool_results
        ):
            batch.append(conversation.history[index])
            index += 1
        if len(batch) == 1:
            grouped_history.append(message)
            continue

        changed = True
        grouped_history.append(
            Message(
                role="user",
                content="",
                tool_results=[
                    result
                    for batch_message in batch
                    for result in batch_message.tool_results
                ],
                message_id=batch[0].message_id,
            )
        )

    grouped = ConversationManager(history=grouped_history)
    grouped.env_injected = conversation.env_injected
    grouped.ltm_injected = conversation.ltm_injected
    grouped.last_input_tokens = conversation.last_input_tokens
    grouped.baseline_tokens = conversation.baseline_tokens
    grouped.anchor_count = conversation.anchor_count
    return grouped, changed


def apply_tool_result_budget(
    conversation: ConversationManager,
    session_dir: Path,
    state: ContentReplacementState,
) -> tuple[ConversationManager, list[ContentReplacementRecord]]:
    """Budget each consecutive tool-result batch without changing message boundaries."""

    grouped, changed = _group_consecutive_tool_result_messages(conversation)
    if not changed:
        return _apply_tool_result_budget_grouped(conversation, session_dir, state)

    budgeted, records = _apply_tool_result_budget_grouped(
        grouped, session_dir, state
    )
    budgeted_results = {
        result.tool_use_id: result
        for message in budgeted.history
        for result in message.tool_results
    }
    new_history: list[Message] = []
    for message in conversation.history:
        if not message.tool_results:
            new_history.append(message)
            continue
        new_results = [
            budgeted_results[result.tool_use_id]
            for result in message.tool_results
            if result.tool_use_id in budgeted_results
        ]
        if new_results:
            new_history.append(_copy_message_with_results(message, new_results))

    budgeted_with_boundaries = ConversationManager(history=new_history)
    budgeted_with_boundaries.env_injected = conversation.env_injected
    budgeted_with_boundaries.ltm_injected = conversation.ltm_injected
    budgeted_with_boundaries.last_input_tokens = conversation.last_input_tokens
    budgeted_with_boundaries.baseline_tokens = conversation.baseline_tokens
    budgeted_with_boundaries.anchor_count = conversation.anchor_count
    return budgeted_with_boundaries, records


# ---------------------------------------------------------------------------
# Layer 2：全对话摘要（Auto-Compact）
# ---------------------------------------------------------------------------

def compute_compact_threshold(
    context_window: int, manual: bool = False, ratio: float = 0.0
) -> int:
    """Return the token count at which compaction starts.

    The reserved formula (window − summary output − safety margin) is always the
    upper bound: the summary request itself needs that room. A configured
    ``ratio`` (0 < ratio < 1) can only make automatic compaction start earlier.
    """
    effective = context_window - SUMMARY_OUTPUT_RESERVE
    margin = MANUAL_COMPACT_SAFETY_MARGIN if manual else AUTO_COMPACT_SAFETY_MARGIN
    threshold = effective - margin
    if not manual and 0.0 < ratio < 1.0:
        threshold = min(threshold, int(context_window * ratio))
    return threshold


def should_auto_compact(
    last_input_tokens: int, context_window: int, ratio: float = 0.0
) -> bool:
    return last_input_tokens >= compute_compact_threshold(context_window, ratio=ratio)


SUMMARY_PROMPT = """\
你是一个对话摘要助手。你只能输出纯文本，不能调用任何工具。

请对下面的对话生成一份结构化摘要。

先在 <analysis> 标签中梳理对话中发生了什么（这部分会被丢弃），然后在 <summary> 标签中输出正式摘要。

<summary> 必须包含以下 9 个部分：

1. **主要请求和意图**：用户到底想做什么
2. **关键技术概念**：讨论过的重要技术点
3. **文件和代码段**：涉及哪些文件，关键代码片段要保留
4. **错误和修复**：遇到了什么错，怎么解决的
5. **问题解决过程**：解决问题的思路和方法
6. **用户需求的变化**：用户原话会由程序另外原样附在摘要后面，这里只需概括用户的要求、约束和确认过的方案如何演变
7. **待办任务**：还没完成的事
8. **当前工作**：最近在做什么（要最详细）
9. **可能的下一步**：接下来打算做什么

提醒：不要调用任何工具。工具调用会被拒绝，你会失败。只输出纯文本。"""


def extract_summary(llm_output: str) -> str:
    start = llm_output.find("<summary>")
    end = llm_output.find("</summary>")
    if start == -1 or end == -1:
        return llm_output
    return llm_output[start + len("<summary>"):end].strip()


def build_compact_messages(
    summary: str,
    attachment: str = "",
    has_keep_tail: bool = False,
    transcript_path: str = "",
    user_messages: str = "",
) -> list[Message]:
    content = (
        "以下摘要替代了较早的对话，可能省略细节；"
        "缺少关键依据时重新查证。\n\n"
        + summary
    )
    if user_messages:
        content += "\n\n" + user_messages
    if has_keep_tail:
        content += "\n\n近期消息已原样保留。"
    if transcript_path:
        content += (
            "\n\n如果你需要压缩前的具体细节（代码片段、报错信息等），"
            f"请用 ReadFile 读取完整会话记录（被压缩部分的原文）：\n{transcript_path}"
        )
    if attachment:
        content += "\n\n---\n\n" + attachment
    return [
        Message(
            role="user",
            content=content,
            message_id=f"{COMPACT_SUMMARY_ID_PREFIX}{uuid.uuid4().hex}",
        ),
    ]


def is_compact_summary_message(message: Message) -> bool:
    """Whether ``message`` is a summary produced by compaction, not user input."""
    if message.role != "user" or message.tool_results:
        return False
    if message.message_id.startswith(COMPACT_SUMMARY_ID_PREFIX):
        return True
    return message.content.startswith(_COMPACT_SUMMARY_LEADS)


# ---------------------------------------------------------------------------
# 用户原话：由程序从被摘要的前缀中摘录，不经模型复述
# ---------------------------------------------------------------------------

_USER_SECTION_HEADING = "## 用户原话"
_USER_BLOCK_OPEN = "<user-messages>"
_USER_BLOCK_CLOSE = "</user-messages>"
_USER_ITEM_OPEN = "<user-message>"
_USER_ITEM_CLOSE = "</user-message>"
_USER_BLOCK_RE = re.compile(
    re.escape(_USER_BLOCK_OPEN) + r"\n(.*?)\n" + re.escape(_USER_BLOCK_CLOSE), re.S
)
_USER_ITEM_RE = re.compile(
    re.escape(_USER_ITEM_OPEN) + r"\n(.*?)\n" + re.escape(_USER_ITEM_CLOSE), re.S
)


@dataclass
class _UserText:
    text: str
    # 上一次压缩已截断过的条目原样沿用，不再二次截断。
    capped: bool = False


def _collect_user_messages(messages: list[Message]) -> list[_UserText]:
    """Return what the user actually wrote, oldest first.

    Tool results, runtime reminders and earlier compaction summaries are not
    user input. An earlier summary's verbatim section is carried forward so that
    repeated compactions keep the oldest instructions.
    """
    items: list[_UserText] = []
    for message in messages:
        if message.role != "user" or message.tool_results:
            continue
        if is_compact_summary_message(message):
            items.extend(_parse_user_section(message.content))
            continue
        text = message.content
        if not text.strip() or text.lstrip().startswith("<system-reminder>"):
            continue
        items.append(_UserText(text))
    return items


def _parse_user_section(content: str) -> list[_UserText]:
    block = _USER_BLOCK_RE.search(content)
    if block is None:
        return []
    return [_UserText(item, capped=True) for item in _USER_ITEM_RE.findall(block.group(1))]


def _cap_user_text(item: _UserText) -> str:
    text = item.text.replace(_USER_ITEM_CLOSE, "<\\/user-message>")
    if item.capped:
        return text
    max_chars = int(USER_MESSAGE_TOKEN_CAP * _RECOVERY_CHARS_PER_TOKEN)
    if len(text) <= max_chars:
        return text
    head = max_chars * 2 // 3
    tail = max_chars - head
    omitted = len(text) - head - tail
    return f"{text[:head]}\n…（此条过长，中间省略 {omitted} 字符）…\n{text[-tail:]}"


def render_user_messages(messages: list[Message], *, has_transcript: bool = False) -> str:
    """Render the verbatim user section appended to a compaction summary.

    The earliest message (usually the task goal) is always kept; the rest are
    filled newest-first until ``USER_MESSAGES_TOKEN_BUDGET`` is used up.
    """
    items = [_cap_user_text(item) for item in _collect_user_messages(messages)]
    if not items:
        return ""
    used = _approx_tokens(items[0])
    kept_from = len(items)
    for index in range(len(items) - 1, 0, -1):
        cost = _approx_tokens(items[index])
        if used + cost > USER_MESSAGES_TOKEN_BUDGET:
            break
        used += cost
        kept_from = index
    omitted = kept_from - 1
    lines = [
        _USER_SECTION_HEADING,
        "",
        "以下是被压缩部分中用户的原始消息，由程序按时间顺序直接摘录，未经模型改写。",
        _USER_BLOCK_OPEN,
        f"{_USER_ITEM_OPEN}\n{items[0]}\n{_USER_ITEM_CLOSE}",
    ]
    if omitted > 0:
        where = "，可在下方的完整会话记录中查看" if has_transcript else ""
        lines.append(f"（中间有 {omitted} 条用户消息因篇幅省略{where}）")
    lines.extend(
        f"{_USER_ITEM_OPEN}\n{item}\n{_USER_ITEM_CLOSE}" for item in items[kept_from:]
    )
    lines.append(_USER_BLOCK_CLOSE)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 压缩前原文落盘
# ---------------------------------------------------------------------------


def _render_transcript(messages: list[Message]) -> str:
    parts = [
        "# 压缩前的会话原文",
        "",
        "以下是一次上下文压缩中被摘要替代的对话，按时间顺序排列。",
        "",
    ]
    for index, message in enumerate(messages, start=1):
        if message.tool_results:
            for result in message.tool_results:
                kind = "工具错误" if result.is_error else "工具结果"
                parts.append(f"## [{index}] {kind} {result.tool_use_id}\n\n{result.content}\n")
            continue
        role = "用户" if message.role == "user" else "助手"
        parts.append(f"## [{index}] {role}\n\n{message.content}\n")
        for call in message.tool_uses:
            arguments = json.dumps(call.arguments, ensure_ascii=False, indent=2, default=str)
            parts.append(
                f"### 工具调用 {call.tool_name} ({call.tool_use_id})\n\n"
                f"```json\n{arguments}\n```\n"
            )
    return "\n".join(parts)


def write_compact_transcript(messages: list[Message], session_dir: Path) -> Path | None:
    """Write the summarized prefix verbatim so the model can reread details.

    The file name is derived from the content, so retrying the same compaction
    reuses the same file. Failure only drops the pointer; it never blocks
    compaction.
    """
    text = _render_transcript(messages)
    digest = hashlib.sha256(text.encode("utf-8", errors="surrogatepass")).hexdigest()[:32]
    try:
        directory = _ensure_private_directory(
            absolute_path(session_dir) / COMPACT_TRANSCRIPT_SUBDIR
        )
        path = directory / f"compact-{digest}.md"
        try:
            secure_atomic_write_text(
                path, text, root=Path(directory.anchor), overwrite=False
            )
        except FileExistsError:
            pass
    except (OSError, ValueError):
        log.warning("Failed to write compaction transcript", exc_info=True)
        return None
    return path


# ---------------------------------------------------------------------------
# 压缩后恢复状态
# ---------------------------------------------------------------------------

# 追加到摘要 user 消息的恢复附件限制。compact 会清空工作对话；
# 没有这些快照，模型会忘记刚读过哪些文件、正在执行哪个 skill 的 SOP。
RECOVERY_FILE_LIMIT = 5
RECOVERY_TOKENS_PER_FILE = 5_000
RECOVERY_SKILLS_BUDGET = 25_000
RECOVERY_TOKENS_PER_SKILL = 5_000
_RECOVERY_CHARS_PER_TOKEN = 3.5
_TODO_MARKS = {"completed": "[x]", "in_progress": "[>]", "pending": "[ ]"}


@dataclass
class FileReadRecord:
    path: str
    content: str
    timestamp: float


@dataclass
class SkillInvocationRecord:
    name: str
    body: str
    timestamp: float


class RecoveryState:
    """能在 Layer 2 压缩中存活下来的 per-agent 快照。

    记录 ReadFile 返回的字节内容，以及各个 skill 被调用时附带的 SOP 正文。
    这些记录会被重新附加到摘要的 user 消息上，这样即便对话记录被压缩清空，
    模型仍然保有可用的工作上下文。
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._files: dict[str, FileReadRecord] = {}
        self._skills: dict[str, SkillInvocationRecord] = {}
        self._todos: list[dict[str, str]] = []
        self._dirty = False

    @property
    def dirty(self) -> bool:
        """Whether there are changes not yet written by :meth:`save`."""
        with self._lock:
            return self._dirty

    def record_file_read(self, path: str, content: str) -> None:
        if not path:
            return
        with self._lock:
            # 重新读取同一文件时移到最新位置；只保留附件会用到的最新几份。
            self._files.pop(path, None)
            self._files[path] = FileReadRecord(
                path=path, content=content, timestamp=time.time()
            )
            while len(self._files) > RECOVERY_FILE_LIMIT:
                self._files.pop(next(iter(self._files)))
            self._dirty = True

    def record_skill_invocation(self, name: str, body: str) -> None:
        if not name:
            return
        with self._lock:
            self._skills[name] = SkillInvocationRecord(
                name=name, body=body, timestamp=time.time()
            )
            self._dirty = True

    def record_todos(self, todos: Iterable[Any]) -> None:
        """Replace the checklist with the items TodoWrite last accepted."""
        cleaned: list[dict[str, str]] = []
        for item in todos:
            if not isinstance(item, Mapping):
                continue
            content = item.get("content")
            status = item.get("status")
            if (
                isinstance(content, str)
                and content.strip()
                and status in _TODO_MARKS
            ):
                cleaned.append({"content": content, "status": str(status)})
        with self._lock:
            self._todos = cleaned
            self._dirty = True

    def snapshot_todos(self) -> list[dict[str, str]]:
        with self._lock:
            return [dict(item) for item in self._todos]

    def save(self, path: Path) -> None:
        """Atomically write the snapshot into the private session directory."""
        with self._lock:
            payload = {
                "version": 1,
                "files": [
                    {"path": r.path, "content": r.content, "timestamp": r.timestamp}
                    for r in self._files.values()
                ],
                "skills": [
                    {"name": r.name, "body": r.body, "timestamp": r.timestamp}
                    for r in self._skills.values()
                ],
                "todos": [dict(item) for item in self._todos],
            }
            self._dirty = False
        target = absolute_path(path)
        try:
            directory = _ensure_private_directory(target.parent)
            secure_atomic_write_text(
                directory / target.name,
                json.dumps(payload, ensure_ascii=False),
                root=Path(directory.anchor),
            )
        except BaseException:
            with self._lock:
                self._dirty = True
            raise

    @classmethod
    def load(cls, path: Path) -> RecoveryState:
        """Load a saved snapshot; a missing or damaged file yields an empty state."""
        state = cls()
        target = absolute_path(path)
        try:
            raw = json.loads(secure_read_text(target, root=Path(target.anchor)))
        except FileNotFoundError:
            return state
        except (OSError, UnicodeError, ValueError):
            log.warning("Ignoring unreadable recovery state %s", target, exc_info=True)
            return state
        if not isinstance(raw, dict):
            return state
        for item in raw.get("files", []) if isinstance(raw.get("files"), list) else []:
            if (
                isinstance(item, dict)
                and isinstance(item.get("path"), str)
                and isinstance(item.get("content"), str)
                and isinstance(item.get("timestamp"), (int, float))
            ):
                state._files[item["path"]] = FileReadRecord(
                    item["path"], item["content"], float(item["timestamp"])
                )
        for item in raw.get("skills", []) if isinstance(raw.get("skills"), list) else []:
            if (
                isinstance(item, dict)
                and isinstance(item.get("name"), str)
                and isinstance(item.get("body"), str)
                and isinstance(item.get("timestamp"), (int, float))
            ):
                state._skills[item["name"]] = SkillInvocationRecord(
                    item["name"], item["body"], float(item["timestamp"])
                )
        todos = raw.get("todos")
        if isinstance(todos, list):
            state.record_todos(todos)
        state._dirty = False
        return state

    def snapshot_files(self, limit: int) -> list[FileReadRecord]:
        with self._lock:
            records = list(self._files.values())
        records.sort(key=lambda r: r.timestamp, reverse=True)
        if limit > 0:
            records = records[:limit]
        return records

    def snapshot_skills(self) -> list[SkillInvocationRecord]:
        with self._lock:
            records = list(self._skills.values())
        records.sort(key=lambda r: r.timestamp, reverse=True)
        return records


def _approx_tokens(s: str) -> int:
    if not s:
        return 0
    return int(len(s) / _RECOVERY_CHARS_PER_TOKEN)


def _truncate_by_tokens(s: str, token_budget: int) -> str:
    if token_budget <= 0 or not s:
        return s
    if _approx_tokens(s) <= token_budget:
        return s
    max_chars = int(token_budget * _RECOVERY_CHARS_PER_TOKEN)
    if max_chars <= 0 or max_chars >= len(s):
        return s
    return s[:max_chars] + "\n… (内容已截断)"


def _first_line(s: str) -> str:
    for line in s.split("\n"):
        stripped = line.strip()
        if stripped:
            return stripped
    return ""


def build_recovery_attachment(
    state: RecoveryState | None,
    tool_schemas: list[Mapping[str, Any]] | None,
) -> str:
    """渲染压缩后附件的四个小节。

    没有任何值得附加的内容时返回 ""，让调用方保持摘要消息干净。
    `tool_schemas` 应当是 agent 在下一次请求中将要发送的 schema —— 这里用其中的
    名称和描述来提醒模型当前都接入了哪些工具。
    """
    sections: list[str] = []

    if state is not None:
        files = state.snapshot_files(RECOVERY_FILE_LIMIT)
        if files:
            buf = ["## 最近读过的文件\n",
                   "以下快照是文件读取工具上次返回的内容。如需当前字节请重新读取。\n"]
            for rec in files:
                content = _truncate_by_tokens(rec.content, RECOVERY_TOKENS_PER_FILE)
                ts = time.strftime(
                    "%Y-%m-%dT%H:%M:%SZ", time.gmtime(rec.timestamp)
                )
                buf.append(f"### {rec.path}  (read {ts})\n")
                buf.append("```\n")
                buf.append(content)
                if not content.endswith("\n"):
                    buf.append("\n")
                buf.append("```\n")
            sections.append("".join(buf))

        skills = state.snapshot_skills()
        if skills:
            buf = ["## 已激活的技能\n",
                   "下列技能在本会话中被调用过，其触发条件仍然适用。\n"]
            used = 0
            emitted = False
            for sk in skills:
                body = _truncate_by_tokens(sk.body, RECOVERY_TOKENS_PER_SKILL)
                tokens = _approx_tokens(body) + _approx_tokens(sk.name) + 8
                if used + tokens > RECOVERY_SKILLS_BUDGET:
                    break
                used += tokens
                buf.append(f"### {sk.name}\n\n{body}\n")
                emitted = True
            if emitted:
                sections.append("".join(buf))

        todos = state.snapshot_todos()
        if todos:
            buf = ["## 当前待办\n",
                   "以下是压缩前 TodoWrite 记录的任务列表，继续工作时以此为准并及时更新：\n"]
            buf.extend(
                f"{_TODO_MARKS[item['status']]} {item['content']}\n" for item in todos
            )
            sections.append("".join(buf))

    if tool_schemas:
        buf = ["## 可用工具\n",
               "你仍然可以调用以下工具，需要时直接发起调用即可：\n"]
        for t in tool_schemas:
            name = t.get("name") if isinstance(t, Mapping) else None
            if not name:
                continue
            desc = t.get("description", "") if isinstance(t, Mapping) else ""
            desc = _first_line(desc or "")
            if desc:
                buf.append(f"- {name} — {desc}\n")
            else:
                buf.append(f"- {name}\n")
        sections.append("".join(buf))

    if not sections:
        return ""

    sections.append(
        "## 提示\n\n以上恢复的上下文是重建的。若需要原文代码、错误信息或用户原话，"
        "请用文件读取工具重新读取，不要根据摘要猜测细节。\n"
    )
    return "\n".join(sections)


def _group_messages_by_turn(messages: list[Message]) -> list[list[Message]]:
    groups: list[list[Message]] = []
    current: list[Message] = []
    for msg in messages:
        current.append(msg)
        if msg.role == "assistant" and not msg.tool_uses:
            groups.append(current)
            current = []
    if current:
        groups.append(current)
    return groups


def _message_tokens(msg: Message) -> int:
    """估算单条消息的 token 数，复用共享的字符数启发式算法。"""
    return estimate_tokens([msg])


def _compute_keep_start_index(messages: list[Message]) -> int:
    """决定压缩时尾部要原样保留多少条消息。

    从尾部向头部遍历 `messages`，逐条累加 token 估算值。只要还有任一保底条件
    未满足——累计 token 尚未达到 KEEP_RECENT_TOKENS，或保留的消息数仍少于
    MIN_KEEP_MESSAGES——当前消息就会被纳入保留窗口；但一旦纳入下一条消息会使
    保留总量超过 KEEP_MAX_TOKENS，遍历立即停止（这样单条超大的尾部消息就不会把
    整个 history 都拖进窗口）。

    返回第一条被保留消息的下标（keepStartIndex）。原始遍历结束后，必要时会把这个
    下标往前挪，确保被保留的 tool_result 不会和它对应的 tool_use 被拆散——
    参见 `_align_keep_start_to_tool_pair`。
    """
    n = len(messages)
    if n == 0:
        return 0

    kept_tokens = 0
    kept_count = 0
    keep_start = n  # 尚未保留任何消息

    for i in range(n - 1, -1, -1):
        tok = _message_tokens(messages[i])

        # 在已经保留了至少一条消息的前提下，如果纳入当前消息会突破硬上限则停止
        # （但绝不拒绝保留最后一条消息，即使它单独就超限）。
        if kept_count > 0 and kept_tokens + tok > KEEP_MAX_TOKENS:
            break

        kept_tokens += tok
        kept_count += 1
        keep_start = i

        # 保底条件已满足（token 下限或消息条数下限达到其一）：
        # 近期原文保留足够了，停止回溯。
        if kept_tokens >= KEEP_RECENT_TOKENS or kept_count >= MIN_KEEP_MESSAGES:
            break

    return _align_keep_start_to_tool_pair(messages, keep_start)


def _align_keep_start_to_tool_pair(messages: list[Message], keep_start: int) -> int:
    """按调用 ID 向前补齐保留范围，避免把工具结果与原调用拆开。

    每个结果匹配它之前最近一次使用相同 ID 的调用。向前扩大边界时，也检查新纳入
    消息的依赖；因此连续多个结果和跨批次复用 ID 都不依赖消息是否紧邻。
    原历史中没有对应调用的结果保持原状，本函数不负责修复已有的无效历史。
    """
    if not 0 < keep_start < len(messages):
        return keep_start

    call_indices: dict[str, int] = {}
    source_indices: list[int] = []
    for index, message in enumerate(messages):
        source = index
        for result in message.tool_results:
            source = min(source, call_indices.get(result.tool_use_id, index))
        source_indices.append(source)
        for call in message.tool_uses:
            call_indices[call.tool_use_id] = index

    index = len(messages) - 1
    while index >= keep_start:
        keep_start = min(keep_start, source_indices[index])
        index -= 1
    return keep_start


# 各服务对"输入超过上下文窗口"的报错措辞不同，只能按文本识别。
_PROMPT_TOO_LONG_MARKERS = (
    "maximum context length",  # OpenAI 及 vLLM、DeepSeek 等兼容服务
    "context_length_exceeded",  # OpenAI 错误码
    "context length",
    "context limit",  # Anthropic：input length and max_tokens exceed context limit
    "context window",
    "too many",  # 保留原有识别范围，如 too many tokens
)


def _is_prompt_too_long_error(error: BaseException) -> bool:
    """判断摘要请求是否因输入超出上下文窗口而失败。"""
    message = str(error).lower()
    if "prompt" in message and "long" in message:  # Anthropic：prompt is too long
        return True
    return any(marker in message for marker in _PROMPT_TOO_LONG_MARKERS)


_CONTEXT_OVERFLOW_MARKERS = (
    "maximum context length",  # OpenAI, vLLM, DeepSeek and other compatible services
    "context_length_exceeded",  # OpenAI error code
    "prompt is too long",  # Anthropic
    "exceed context limit",  # Anthropic: input length and max_tokens exceed context limit
    "context window",
    "too many tokens",
    "input is too long",
)
# Statuses providers use for a request that is larger than the model accepts.
_CONTEXT_OVERFLOW_STATUSES = frozenset({400, 413, 422})


def is_context_overflow_error(error: BaseException) -> bool:
    """Whether a model request failed because its input exceeds the context window.

    Stricter than the summary check above, because the agent compacts the
    whole conversation when this is true: a rate limit ("429 Too Many
    Requests: too many tokens per minute") must not look like an overflow.
    """
    status = getattr(error, "status_code", None)
    if isinstance(status, int) and status not in _CONTEXT_OVERFLOW_STATUSES:
        return False
    message = str(error).lower()
    if "rate limit" in message or "per minute" in message:
        return False
    return any(marker in message for marker in _CONTEXT_OVERFLOW_MARKERS)


def _prefix_too_small_to_compact(prefix: list[Message]) -> bool:
    """当摘要 `prefix` 能回收的空间太少、不值得做时返回 True。"""
    if not prefix:
        return True
    return estimate_tokens(prefix) < MIN_SUMMARIZE_PREFIX_TOKENS


# ---------------------------------------------------------------------------
# 熔断器
# ---------------------------------------------------------------------------


@dataclass
class CompactCircuitBreaker:
    max_failures: int = 3
    consecutive_failures: int = field(default=0, init=False)

    def record_failure(self) -> None:
        self.consecutive_failures += 1

    def record_success(self) -> None:
        self.consecutive_failures = 0


    def is_open(self) -> bool:
        return self.consecutive_failures >= self.max_failures


# ---------------------------------------------------------------------------
# Auto-compact 编排器
# ---------------------------------------------------------------------------

async def auto_compact(
    conversation: ConversationManager,
    model: Any,
    context_window: int,
    session_dir: Path,
    protocol: str = "anthropic",
    manual: bool = False,
    breaker: CompactCircuitBreaker | None = None,
    recovery: RecoveryState | None = None,
    tool_schemas: list[Mapping[str, Any]] | None = None,
    transcript_path: str = "",
    focus: str = "",
    compact_ratio: float = 0.0,
) -> CompactEvent | str | None:
    threshold = compute_compact_threshold(
        context_window, manual=manual, ratio=compact_ratio
    )

    # 以真实 API 用量为锚点做阈值判断：current_tokens() 返回上次计费基准
    # （input + cache_read + cache_creation + output）加上锚点之后新增消息的
    # 字符估算。冷启动或刚压缩清空锚点时，退化为对整个 history 做字符估算。
    current = conversation.current_tokens()

    if not manual and current < threshold:
        return None

    if not manual and breaker is not None and breaker.is_open():
        return "自动压缩已熔断（连续失败 3 次），请手动处理或使用 /compact"

    before_tokens = current

    # 决定保留多少尾部消息原文。只有前缀 messages[:keep_start] 会被摘要；
    # messages[keep_start:] 原样保留，让模型看到近期原文而非靠有损摘要复述。
    keep_start = _compute_keep_start_index(conversation.history)
    to_summarize = conversation.history[:keep_start]
    keep_tail = conversation.history[keep_start:]

    # 待摘要的前缀太小时退化为不压缩——要么全部消息都落在保留窗口内
    # （keep_start <= 0），要么摘要回收的 token 还不够摘要本身的开销。
    if keep_start <= 0 or _prefix_too_small_to_compact(to_summarize):
        return None

    summary_prompt = SUMMARY_PROMPT
    normalized_focus = focus.strip()
    if normalized_focus:
        summary_prompt += (
            "\n\n用户为本次手动压缩指定了以下保留重点。"
            "请在保留上述必需部分的同时，优先保留与该重点相关的细节：\n"
            + normalized_focus
        )

    from birdcode.langgraph_runtime.text_call import TextCompletion, complete_text

    summary_history = [Message(role="user", content=summary_prompt)]
    # 只摘要前缀；保留的尾部在下面重建时原样拼回。
    summary_history.extend(to_summarize)
    summary_history.append(
        Message(role="user", content="请根据以上对话生成结构化摘要。记住：不要调用任何工具。")
    )

    max_retries = 3
    completion: TextCompletion | None = None

    for attempt in range(max_retries):
        try:
            completion = await complete_text(
                model, summary_history, system=summary_prompt
            )
            break

        except Exception as e:
            if _is_prompt_too_long_error(e):
                groups = _group_messages_by_turn(summary_history[1:-1])
                drop_count = max(1, len(groups) // 5)
                remaining = groups[drop_count:]
                summary_history = (
                    [summary_history[0]]
                    + [m for g in remaining for m in g]
                    + [summary_history[-1]]
                )
                continue
            if breaker is not None:
                breaker.record_failure()
            return f"摘要生成失败: {e}"

    if completion is None:
        if breaker is not None:
            breaker.record_failure()
        return "摘要生成失败：多次重试后仍超出上下文限制"

    summary = extract_summary(completion.text).strip()
    if completion.truncated:
        if breaker is not None:
            breaker.record_failure()
        return "摘要生成失败：输出被截断，原历史已保留"
    if not summary:
        if breaker is not None:
            breaker.record_failure()
        return "摘要生成失败：摘要为空，原历史已保留"
    if not completion.complete:
        if breaker is not None:
            breaker.record_failure()
        return "摘要生成失败：响应未完整结束，原历史已保留"

    attachment = build_recovery_attachment(recovery, tool_schemas)
    # 被摘要的前缀原样落盘，摘要里给出路径；重试时丢掉的早期轮次也能从这里找回。
    if not transcript_path:
        written = write_compact_transcript(to_summarize, session_dir)
        transcript_path = str(written) if written is not None else ""
    # 用户原话由程序从完整前缀中摘录，不依赖模型复述，也不受重试裁剪影响。
    user_messages = render_user_messages(
        to_summarize, has_transcript=bool(transcript_path)
    )
    # 重建 = 摘要(user) + 尾部原文。
    new_messages = build_compact_messages(
        summary,
        attachment=attachment,
        has_keep_tail=bool(keep_tail),
        transcript_path=transcript_path,
        user_messages=user_messages,
    )
    new_messages = new_messages + list(keep_tail)

    # replace_history 替换为重建后的对话并将用量锚点清零
    # （baseline_tokens / anchor_count / last_input_tokens），这是必须的：
    # 旧的 anchor_count 对应压缩前的消息列表，现在已无意义，
    # 不清零会导致 current_tokens() 对增量的估算出错。
    # 下一次 API 响应会基于重建后的 history 重新锚定。
    conversation.replace_history(new_messages)

    if breaker is not None:
        breaker.record_success()

    # 将结构化的 boundary（摘要 + 保留的尾部原文）交给 session 层，
    # 由它持久化为一条 compact_boundary 记录。keep tail 就是拼回重建 history 的那段。
    return CompactEvent(
        before_tokens=before_tokens,
        boundary=CompactBoundary(summary=summary, keep=list(keep_tail)),
        after_tokens=conversation.current_tokens(),
        transcript_path=transcript_path,
    )
