from __future__ import annotations

from birdcode.commands.registry import Command, CommandContext, CommandType
from birdcode.tools.process import ListParams, OutputParams, StopParams


async def handle_processes(ctx: CommandContext) -> None:
    parts = ctx.args.split()
    action = parts[0] if parts else "list"
    try:
        if (action == "list" and len(parts) == 1) or not parts:
            name, params = "ProcessList", ListParams()
        elif action == "info" and len(parts) == 2:
            name, params = "ProcessList", ListParams(process_id=parts[1])
        elif action == "output" and len(parts) in {2, 3}:
            name, params = "ProcessOutput", OutputParams.model_validate({"process_id": parts[1], "stream": parts[2] if len(parts) == 3 else "stdout"})
        elif action == "stop" and len(parts) == 2:
            name, params = "ProcessStop", StopParams(process_id=parts[1])
        else:
            ctx.ui.add_system_message("用法：/processes [list|info <id>|output <id> [stdout|stderr]|stop <id>]")
            return
        tool = ctx.agent.registry.get(name) if ctx.agent else None
        if tool is None:
            ctx.ui.add_system_message("当前会话未启用进程管理")
            return
        # This local command is an explicit human action, not an Agent tool call.
        result = await tool.execute(params)
        ctx.ui.add_system_message(result.output)
    except ValueError as exc:
        ctx.ui.add_system_message(f"进程命令参数错误：{exc}")


PROCESSES_COMMAND = Command(
    name="processes", description="查询、读取输出或停止 Shell 后台任务与独立服务",
    usage="/processes [list|info <id>|output <id> [stdout|stderr]|stop <id>]",
    type=CommandType.LOCAL, handler=handle_processes,
)
