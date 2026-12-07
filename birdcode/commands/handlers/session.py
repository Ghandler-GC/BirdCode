from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import replace
from datetime import datetime, timezone
from typing import cast

from birdcode.commands.registry import Command, CommandContext, CommandType
from birdcode.conversation import ConversationManager
from birdcode.memory.session import build_time_gap_message


def _local_time_text(moment: datetime) -> str:
    """Show a stored session time in this machine's time zone.

    Session metadata stores UTC; a time without a zone (older metadata) is
    UTC too, as in ``build_time_gap_message``.
    """
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.astimezone().strftime("%Y-%m-%d %H:%M")


_RESUME_LIST_LIMIT = 15


def _resume_candidates(sm, current) -> list:
    """Sessions offered by ``/session resume``, newest first.

    Computed afresh for both the listing and a later ``/resume <序号>``: the
    terminal builds a new command config for every command, so nothing the
    listing stores survives. The current session is left out because its own
    activity would reorder the list between the two commands, and sessions
    without messages are left out because there is nothing in them to resume.
    """
    current_id = getattr(current, "session_id", None)
    metas = [m for m in sm.list() if m.id != current_id and m.message_count > 0]
    return metas[:_RESUME_LIST_LIMIT]


async def handle_session(ctx: CommandContext) -> None:
    sm = ctx.session_manager
    if sm is None or ctx.agent is None:
        ctx.ui.add_system_message("会话管理器未初始化")
        return

    parts = ctx.args.split(None, 1)
    sub = parts[0] if parts else ""

    if sub == "":
        if ctx.session:
            m = ctx.session.meta
            ts = _local_time_text(m.last_active)
            ctx.ui.add_system_message(
                f"当前会话: {m.id}\n"
                f"  标题: {m.title or '(未命名)'}\n"
                f"  消息: {m.message_count} 条\n"
                f"  Token: {m.total_tokens:,}\n"
                f"  最后活跃: {ts}"
            )
        else:
            ctx.ui.add_system_message("当前没有活跃会话")
        return

    if sub == "list":
        metas = sm.list()
        if not metas:
            ctx.ui.add_system_message("没有已保存的会话。")
            return
        lines: list[str] = ["会话列表："]
        for m in metas[:10]:
            ts = _local_time_text(m.last_active)
            title = m.title or "(未命名)"
            lines.append(f"  {m.id}  {title}  [{m.message_count} msgs, {ts}]")
        ctx.ui.add_system_message("\n".join(lines))

    elif sub == "resume":
        session_id = parts[1].strip() if len(parts) > 1 else ""
        candidates = _resume_candidates(sm, ctx.session)
        if not session_id:
            if not candidates:
                ctx.ui.add_system_message("没有可恢复的会话。")
                return
            lines: list[str] = ["可恢复的会话（使用 /resume <序号> 或 /resume <id>）："]
            for i, m in enumerate(candidates, 1):
                ts = _local_time_text(m.last_active)
                title = m.title or "(未命名)"
                lines.append(f"  {i}. {m.id}  {title}  ({m.message_count} msgs, {ts})")
            ctx.ui.add_system_message("\n".join(lines))
            return
        if session_id.isdigit():
            idx = int(session_id) - 1
            if not 0 <= idx < len(candidates):
                ctx.ui.add_system_message(
                    f"没有序号 {session_id} 的会话，先输入 /resume 查看列表。"
                )
                return
            session_id = candidates[idx].id
        if ctx.session and ctx.session.session_id == session_id:
            ctx.ui.add_system_message("已经是当前会话。")
            return
        try:
            result = sm.resume(session_id)
        except TimeoutError:
            ctx.ui.add_system_message(f"会话正被其他进程使用: {session_id}")
            return
        if result is None:
            ctx.ui.add_system_message(f"会话未找到: {session_id}")
            return
        installed = False
        try:
            if not await ctx.agent.has_session(session_id):
                ctx.ui.add_system_message(
                    f"会话无法恢复: {session_id}（SQLite 历史记录不存在）"
                )
                return
            await ctx.agent.replace_session(
                session_id,
                input_tokens=result.session.meta.input_tokens,
                output_tokens=result.session.meta.output_tokens,
            )
            if ctx.session:
                ctx.session.close()
            ctx.config["set_session"](result.session)
            installed = True
        finally:
            if not installed:
                result.session.close()
        conv = await ctx.agent.restore_conversation()
        ctx.config["set_conversation"](conv)
        await ctx.config["render_restored"](conv.history)
        ctx.ui.add_system_message(
            f"会话已恢复: {session_id} ({result.session.meta.message_count} msgs)"
        )
        take_notices = getattr(ctx.agent, "take_recovery_notices", None)
        notices = cast(list[str], take_notices()) if callable(take_notices) else []
        if notices:
            ctx.ui.add_system_message(
                "上次进程中断时有未返回的工具调用，已按执行记录补全结果（未重新执行）：\n"
                + "\n".join(notices)
            )
        if await ctx.agent.has_pending_interrupt():
            resume_interrupted = ctx.config.get("resume_interrupted")
            if not callable(resume_interrupted):
                raise RuntimeError("当前界面无法恢复会话中未完成的审批")
            ctx.ui.add_system_message("检测到未完成的审批，正在恢复原请求")
            resume = cast(
                Callable[[ConversationManager], Awaitable[None]],
                resume_interrupted,
            )
            await resume(conv)
        time_gap_message = build_time_gap_message(result.last_active)
        if time_gap_message is not None:
            conv.history.append(time_gap_message)
            ctx.ui.add_system_message(time_gap_message.content)


    elif sub == "new":
        if ctx.session:
            ctx.session.close()
        new_session = sm.create()
        await ctx.agent.replace_session(new_session.session_id)
        ctx.config["set_session"](new_session)
        ctx.config["set_conversation"](ConversationManager())
        ctx.config["clear_chat"]()
        ctx.ui.add_system_message(f"新会话已创建: {new_session.session_id}")

    elif sub == "delete":
        session_id = parts[1].strip() if len(parts) > 1 else ""
        if not session_id:
            ctx.ui.add_system_message("用法: /session delete <id>")
            return
        if ctx.session and ctx.session.session_id == session_id:
            ctx.ui.add_system_message("不能删除当前活跃的会话。")
            return
        try:
            with sm.deletion_guard(session_id):
                deleted_graph = await ctx.agent.delete_session(session_id)
                deleted_catalog = sm._delete_owned(session_id)
        except TimeoutError:
            ctx.ui.add_system_message(f"会话正被其他进程使用，不能删除: {session_id}")
            return
        if deleted_catalog or deleted_graph:
            if ctx.memory_manager is not None:
                try:
                    ctx.memory_manager.forget_session(session_id)
                except OSError as exc:
                    ctx.ui.add_system_message(f"会话已删除，但长期记忆中的会话摘要删除失败：{exc}")
                    return
            ctx.ui.add_system_message(f"会话已删除: {session_id}")
        else:
            ctx.ui.add_system_message(f"会话未找到: {session_id}")


    else:
        ctx.ui.add_system_message(
            "用法: /session [list | resume <id> | new | delete <id>]"
        )


SESSION_COMMAND = Command(
    name="session",
    description="会话管理",
    usage="/session [list | resume <id> | new | delete <id>]",
    type=CommandType.LOCAL,
    handler=handle_session,
)


async def handle_resume(ctx: CommandContext) -> None:
    """``/resume [<id> | <序号>]`` is the same as ``/session resume``."""
    await handle_session(replace(ctx, args=f"resume {ctx.args}".strip()))


RESUME_COMMAND = Command(
    name="resume",
    description="恢复已保存的会话（同 /session resume）",
    usage="/resume [<id> | <序号>]",
    type=CommandType.LOCAL,
    handler=handle_resume,
)
