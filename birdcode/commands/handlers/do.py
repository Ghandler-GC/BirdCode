from __future__ import annotations

from birdcode.commands.registry import Command, CommandContext, CommandType


async def handle_do(ctx: CommandContext) -> None:
    """Leave plan mode through the same UI adapter used by ``/plan``."""
    ctx.ui.set_plan_mode(False)
    ctx.ui.add_system_message("已切换到执行模式")
    if ctx.args:
        ctx.ui.send_user_message(ctx.args)


DO_COMMAND = Command(
    name="do",
    aliases=["d"],
    description="切换到执行模式",
    usage="/do [任务描述]",
    type=CommandType.LOCAL_UI,
    handler=handle_do,
)
