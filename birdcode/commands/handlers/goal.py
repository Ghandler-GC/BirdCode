from __future__ import annotations

import argparse
import shlex

from birdcode.commands.registry import Command, CommandContext, CommandType


async def handle_goal(ctx: CommandContext) -> None:
    store = ctx.agent.goal_store
    text = ctx.args.strip()
    if text in {"", "status"}:
        ctx.ui.add_system_message(store.describe())
        return
    if text in {"pause", "resume", "clear"}:
        try:
            getattr(store, text)()
        except ValueError as exc:
            ctx.ui.add_system_message(str(exc))
            return
        ctx.ui.add_system_message(store.describe())
        if text == "resume":
            ctx.ui.send_user_message("继续推进会话目标。")
        return
    parser = argparse.ArgumentParser(add_help=False, exit_on_error=False)
    defaults = getattr(ctx.agent, "goal_limits", None)
    parser.add_argument("--max-rounds", type=int, default=getattr(defaults, "max_rounds", 0))
    parser.add_argument("--token-budget", type=int, default=getattr(defaults, "token_budget", 0))
    parser.add_argument("text", nargs="+")
    try:
        args = parser.parse_args(shlex.split(text))
        goal = " ".join(args.text) if text.startswith("--") else text
        store.create(goal, max_rounds=args.max_rounds, token_budget=args.token_budget)
    except (ValueError, argparse.ArgumentError, SystemExit):
        ctx.ui.add_system_message("用法：/goal [--max-rounds N] [--token-budget N] <目标>，或 /goal pause|resume|clear|status")
        return
    ctx.ui.add_system_message(store.describe())
    ctx.ui.send_user_message(goal)


GOAL_COMMAND = Command(name="goal", description="设置或管理跨轮会话目标", type=CommandType.LOCAL,
                       handler=handle_goal, usage="/goal <目标> | pause|resume|clear|status")
