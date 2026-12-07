from __future__ import annotations

from birdcode.commands.registry import Command, CommandContext, CommandType


async def handle_tools(ctx: CommandContext) -> None:
    show_details = getattr(ctx.ui, "show_tool_details", None)
    if show_details is None:
        ctx.ui.add_system_message("当前界面不支持工具详情查看")
        return
    show_details(ctx.args)


TOOLS_COMMAND = Command(
    name="tools",
    description="查看工具执行记录和原始输出",
    usage="/tools [序号|last]",
    type=CommandType.LOCAL_UI,
    handler=handle_tools,
)
