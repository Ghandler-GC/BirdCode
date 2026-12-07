"""Display Git changes through the Agent's normal authorized tool lifecycle."""
from __future__ import annotations

import uuid

from birdcode.commands.registry import Command, CommandType
from birdcode.tools.base import ToolCallComplete


async def handle_diff(ctx) -> None:
    if ctx.args.strip():
        ctx.ui.add_system_message("用法：/diff")
        return
    if ctx.agent is None:
        ctx.ui.add_system_message("Agent 尚未初始化。")
        return
    sections = (
        ("未暂存的修改", "git -c core.fsmonitor=false diff --no-ext-diff --no-textconv --ignore-submodules=all"),
        ("已暂存的修改", "git -c core.fsmonitor=false diff --cached --no-ext-diff --no-textconv --ignore-submodules=all"),
        ("未跟踪的文件", "git -c core.fsmonitor=false ls-files --others --exclude-standard"),
    )
    for label, command in sections:
        result = await ctx.agent._execute_tool_noninteractive(ToolCallComplete(
            tool_id=f"diff-{uuid.uuid4().hex}", tool_name="Bash", arguments={"command": command},
        ))
        ctx.ui.add_system_message(f"{label}\n{result.output or '无'}")
        if result.is_error:
            return


DIFF_COMMAND = Command(name="diff", description="查看 Git 修改和未跟踪文件",
                       type=CommandType.LOCAL, handler=handle_diff, usage="/diff")
