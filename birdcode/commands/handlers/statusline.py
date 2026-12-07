from __future__ import annotations

from birdcode.commands.registry import Command, CommandContext, CommandType


async def handle_statusline(ctx: CommandContext) -> None:
    configure = getattr(ctx.ui, "configure_statusline", None)
    if configure is None:
        ctx.ui.add_system_message("当前终端不支持交互式状态栏配置")
        return
    await configure()


STATUSLINE_COMMAND = Command(
    name="statusline",
    description="配置状态栏显示项",
    usage="/statusline",
    type=CommandType.LOCAL_UI,
    handler=handle_statusline,
)
