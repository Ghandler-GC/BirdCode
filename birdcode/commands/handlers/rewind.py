from __future__ import annotations

import inspect
import time

from birdcode.commands.registry import Command, CommandType


def _request(conversation, index: int):
    history = conversation.history
    return history[index] if 0 <= index < len(history) else None


def _record_rewind(ctx, request) -> None:
    """Mark the transcript so long-term memory skips the discarded turns.

    The marker names the request by message id; the text is a fallback.
    """
    from birdcode.memory.session import make_rewind_marker

    session = getattr(ctx, "session", None)
    if session is None:
        return
    text = str(request.content) if request is not None else ""
    message_id = getattr(request, "message_id", None)
    try:
        session.append_record(make_rewind_marker(text, message_id=message_id))
    except (OSError, RuntimeError):
        ctx.ui.add_system_message("回退标记写入会话记录失败，被回退的内容仍可能被整理进长期记忆。")


async def _handle_rewind(ctx) -> None:
    try:
        await _rewind(ctx)
    except (OSError, RuntimeError, ValueError) as exc:
        ctx.ui.add_system_message(f"无法回退：{exc}")


async def _rewind(ctx) -> None:
    fh = getattr(ctx.agent, "file_history", None)
    if fh is None:
        ctx.ui.add_system_message("No checkpoints to rewind to.")
        return

    args = ctx.args.strip()
    if args == "info":
        info = fh.info()
        if inspect.isawaitable(info):
            info = await info
        ctx.ui.add_system_message(f"本对话：{info['checkpoints']} 个恢复点，上限 {info['limit']}，备份占用 {info['bytes']} 字节。")
        return
    if args.startswith("limit "):
        limit = int(args.split()[1])
        result = fh.set_limit(limit)
        if inspect.isawaitable(result):
            await result
        ctx.ui.add_system_message(f"本对话恢复点上限已设置为 {limit}。")
        return
    snapshots = fh.get_snapshots()
    if inspect.isawaitable(snapshots):
        snapshots = await snapshots
    if not snapshots:
        ctx.ui.add_system_message("No checkpoints to rewind to.")
        return

    lines = ["⟲ Rewind — select a checkpoint:\n"]
    for snap in snapshots:
        ago = int(time.time() - snap.timestamp)
        label = snap.user_text[:50] + "…" if len(snap.user_text) > 50 else snap.user_text
        lines.append(f"  [{snap.sequence}] {label} ({ago}s ago, {len(snap.backups)} file(s))")
        committed = getattr(snap, "committed_paths", {})
        if committed:
            lines.append("      已提交，不再回退：" + ", ".join(committed))
    lines.append("\nOptions after selecting:")
    lines.append("  1) Restore code and conversation")
    lines.append("  2) Restore conversation only")
    lines.append("  3) Restore code only")
    lines.append("\n/rewind info 查看占用；/rewind limit <数量> 设置本对话上限（默认 20）。")
    lines.append(f"\nUsage: /rewind <checkpoint> [option]  (e.g. /rewind {snapshots[-1].sequence} 1)")
    ctx.ui.add_system_message("\n".join(lines))

    args = ctx.args.strip()
    if not args:
        return

    parts = args.split()
    try:
        checkpoint = int(parts[0])
    except (ValueError, IndexError):
        ctx.ui.add_system_message("Invalid checkpoint number.")
        return

    idx = next((i for i, snap in enumerate(snapshots) if snap.sequence == checkpoint), -1)
    if idx < 0:
        ctx.ui.add_system_message(f"恢复点 {checkpoint} 已不存在，请使用列表中的编号。")
        return

    option = 1
    if len(parts) > 1:
        try:
            option = int(parts[1])
        except ValueError:
            ctx.ui.add_system_message("Invalid option. Use 1 (both), 2 (conversation), or 3 (code).")
            return

    snap = snapshots[idx]
    if option in (1, 2) and snap.modern:
        messages = ctx.conversation.history
        if (not 0 <= snap.message_index < len(messages)
                or messages[snap.message_index].role != "user"
                or str(messages[snap.message_index].content)[:120] != snap.user_text):
            ctx.ui.add_system_message("对话记录已变化，无法定位原请求。可以使用选项 3 仅回退文件。")
            return

    if option == 1:
        changed = fh.rewind(idx, expected_sequence=snap.sequence)
        if inspect.isawaitable(changed):
            changed = await changed
        rewound = _request(ctx.conversation, snap.message_index)
        await ctx.agent.rewind_conversation(ctx.conversation, snap.message_index)
        _record_rewind(ctx, rewound)
        ctx.ui.add_system_message(
            f"⟲ Rewound to checkpoint {checkpoint}. Restored {len(changed)} file(s) and conversation."
        )
    elif option == 2:
        rewound = _request(ctx.conversation, snap.message_index)
        await ctx.agent.rewind_conversation(ctx.conversation, snap.message_index)
        _record_rewind(ctx, rewound)
        ctx.ui.add_system_message(
            f"⟲ Rewound conversation to checkpoint {checkpoint}. Files unchanged."
        )
    elif option == 3:
        changed = fh.rewind(idx, expected_sequence=snap.sequence)
        if inspect.isawaitable(changed):
            changed = await changed
        ctx.ui.add_system_message(
            f"⟲ Restored {len(changed)} file(s) to checkpoint {checkpoint}. Conversation unchanged."
        )
    else:
        ctx.ui.add_system_message("Invalid option. Use 1 (both), 2 (conversation), or 3 (code).")


REWIND_COMMAND = Command(
    name="rewind",
    description="Rewind to a previous checkpoint",
    type=CommandType.LOCAL,
    handler=_handle_rewind,
    usage="/rewind [checkpoint_number] [option] | info | limit <1-1000>",
)
