from __future__ import annotations

from birdcode.commands.registry import Command, CommandContext, CommandType
from birdcode.memory.store import PROJECT_SCOPE, SCOPES, SUMMARY_FILE, USER_SCOPE

_SCOPE_LABELS = {USER_SCOPE: "用户级（跨项目）", PROJECT_SCOPE: "项目级"}
_CLEAR_CONFIRM = "--yes"


def _overview(store) -> str:
    lines: list[str] = []
    for scope in SCOPES:
        paths = store.paths(scope)
        summary = store.read_file(scope, SUMMARY_FILE).strip()
        pending = len(store.list_pending(scope))
        lines.append(f"[{_SCOPE_LABELS[scope]}] {paths.root}")
        lines.append(summary if summary else "（暂无记忆）")
        if pending:
            lines.append(f"待整理：{pending} 批，会在之后启动时并入")
        if scope == PROJECT_SCOPE:
            recaps = len(store.list_session_summaries())
            if recaps:
                lines.append(f"会话摘要：{recaps} 份，需要时由 MemoryRead 查询")
        forgotten = store.load_usage(scope).get("forgotten") or []
        if forgotten:
            lines.append("最近因长期未用而删除：")
            for entry in forgotten[-5:]:
                lines.append(f"  {entry.get('date', '')} {entry.get('text', '')}")
        lines.append("")
    state = store.load_state()
    if state.get("last_error"):
        lines.append(f"上次后台整理失败：{state['last_error']}")
    lines.append("当前会话使用的是会话开始时读取的记忆；新整理的内容从下个会话开始生效。")
    return "\n".join(lines).rstrip()


async def handle_memory(ctx: CommandContext) -> None:
    store = ctx.memory_manager
    if store is None:
        ctx.ui.add_system_message("长期记忆未启用（只在交互模式下可用，可在个人配置中用 memory.enabled 关闭）")
        return

    parts = ctx.args.split()
    sub = parts[0] if parts else ""

    if sub in {"", "list"}:
        ctx.ui.add_system_message(_overview(store))
    elif sub == "clear":
        if parts[1:] != [_CLEAR_CONFIRM]:
            ctx.ui.add_system_message(
                "将删除当前项目和用户级的全部长期记忆（含待整理内容、会话摘要、使用记录和备份），无法恢复。"
                f"确认请输入 /memory clear {_CLEAR_CONFIRM}"
            )
            return
        store.clear()
        if ctx.agent is not None:
            ctx.agent.refresh_memory_snapshot()
        ctx.ui.add_system_message("长期记忆已清空，当前会话也不再使用旧记忆。")
    elif sub in {"edit", "path"}:
        ctx.ui.add_system_message(
            "长期记忆目录（MEMORY.md 为详细内容，memory_summary.md 为每次会话注入的摘要）：\n"
            f"  用户级: {store.paths(USER_SCOPE).root}\n"
            f"  项目级: {store.paths(PROJECT_SCOPE).root}\n"
            "手动修改从下个会话开始生效。"
        )
    else:
        ctx.ui.add_system_message(f"用法: /memory [list | path | clear {_CLEAR_CONFIRM}]")


MEMORY_COMMAND = Command(
    name="memory",
    description="长期记忆",
    usage=f"/memory [list | path | clear {_CLEAR_CONFIRM}]",
    type=CommandType.LOCAL,
    handler=handle_memory,
)
