from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import cast

from birdcode.commands.registry import Command, CommandContext, CommandType
from birdcode.permissions import PermissionMode
from birdcode.permissions.modes import permission_mode_label
from birdcode.permissions.rules import InvalidRulesError, PermissionRulesChangedError
from birdcode.sandbox import SandboxUnavailableError


_MODE_NAMES = {m.value: m for m in PermissionMode}


def _change_mode(ctx: CommandContext, mode: PermissionMode, *, accept_changes: bool = False) -> None:
    previous = ctx.agent.permission_mode
    try:
        if accept_changes:
            ctx.agent.accept_permission_rule_changes()
        ctx.agent.set_permission_mode(mode)
    except PermissionRulesChangedError as exc:
        ctx.ui.add_system_message(
            f"{exc}\n确认这些变化后输入 /permissions mode {mode.value} --accept-rules"
        )
        return
    except (SandboxUnavailableError, ValueError) as exc:
        ctx.ui.add_system_message(f"权限模式未切换：{exc}")
        return
    changed = getattr(ctx.ui, "permission_mode_changed", None)
    if callable(changed):
        changed(previous, mode)
    ctx.ui.refresh_status()
    ctx.ui.add_system_message(f"权限模式已切换为: {permission_mode_label(mode)}")


async def handle_permission(ctx: CommandContext) -> None:
    if ctx.agent is None:
        ctx.ui.add_system_message("Agent 未初始化")
        return

    parts = ctx.args.split(None, 1)
    sub = parts[0] if parts else ""

    if sub == "":
        choose = getattr(ctx.ui, "choose_permission_mode", None)
        if callable(choose):
            selected = await cast(Callable[[], Awaitable[PermissionMode | None]], choose)()
            if isinstance(selected, PermissionMode):
                _change_mode(ctx, selected)
            return
        mode = ctx.agent.permission_mode
        checker = ctx.agent.permission_checker
        rule_count = 0
        if checker and checker.rule_engine:
            try:
                tiers = checker.rule_engine._load_tiers()
            except InvalidRulesError as error:
                ctx.ui.add_system_message(f"权限规则加载失败，已拒绝自动放行：{error}")
                return
            rule_count = sum(len(t) for t in tiers)
        ctx.ui.add_system_message(
            f"权限状态\n"
            f"  当前模式: {permission_mode_label(mode)}\n"
            f"  规则数量: {rule_count}"
        )

    elif sub == "mode":
        mode_str = parts[1].strip() if len(parts) > 1 else ""
        if not mode_str:
            modes = ", ".join(_MODE_NAMES.keys())
            ctx.ui.add_system_message(f"用法: /permissions mode <模式>\n可选: {modes}")
            return
        mode_args = mode_str.split()
        accept_changes = len(mode_args) == 2 and mode_args[1] == "--accept-rules"
        mode = _MODE_NAMES.get(mode_args[0]) if len(mode_args) == 1 or accept_changes else None
        if mode is None:
            modes = ", ".join(_MODE_NAMES.keys())
            ctx.ui.add_system_message(f"未知模式: {mode_str}\n可选: {modes}")
            return
        _change_mode(ctx, mode, accept_changes=accept_changes)

    elif sub == "rules":
        checker = ctx.agent.permission_checker
        if not checker or not checker.rule_engine:
            ctx.ui.add_system_message("规则引擎未初始化")
            return
        from birdcode.permissions.rules import format_policy_rule

        try:
            tiers = checker.rule_engine._load_tiers()
        except InvalidRulesError as error:
            ctx.ui.add_system_message(f"权限规则加载失败，已拒绝自动放行：{error}")
            return
        names = ["本地级", "项目级"]
        lines: list[str] = ["权限规则："]
        for name, rules in zip(names, tiers):
            if rules:
                lines.append(f"  [{name}]")
                for r in rules:
                    lines.append(f"    {format_policy_rule(r)}")
            else:
                lines.append(f"  [{name}] (无规则)")
        ctx.ui.add_system_message("\n".join(lines))

    elif sub == "add":
        rule_str = parts[1].strip() if len(parts) > 1 else ""
        if not rule_str:
            ctx.ui.add_system_message("用法: /permissions add <规则> <效果>")
            return
        from birdcode.permissions.rules import parse_rule
        rule_parts = rule_str.rsplit(None, 1)
        if len(rule_parts) < 2 or rule_parts[1] not in ("allow", "deny"):
            ctx.ui.add_system_message(
                "用法: /permissions add <Tool(pattern)> <allow|deny>\n"
                "示例: /permissions add Bash(git*) allow"
            )
            return
        try:
            rule = parse_rule(rule_parts[0], rule_parts[1])
        except ValueError as e:
            ctx.ui.add_system_message(str(e))
            return
        checker = ctx.agent.permission_checker
        if checker and checker.rule_engine:
            if not checker.rule_engine.append_local_rule(rule):
                ctx.ui.add_system_message("规则保存失败，请检查规则文件格式和锁占用后重试")
                return
            ctx.ui.add_system_message(f"规则已添加: {rule.tool_name}({rule.pattern}) → {rule.effect}")
        else:
            ctx.ui.add_system_message("规则引擎未初始化")


    elif sub == "reset":
        checker = ctx.agent.permission_checker
        if checker and checker.rule_engine and checker.rule_engine.clear_local_rules():
            ctx.ui.add_system_message("本地规则已清空")
        else:
            ctx.ui.add_system_message("无本地规则文件")

    else:
        ctx.ui.add_system_message(
            "用法: /permissions [mode <模式> | rules | add <规则> <效果> | reset]"
        )


PERMISSION_COMMAND = Command(
    name="permissions",
    aliases=["permission"],
    description="权限管理",
    usage="/permissions [mode <模式> | rules | add <规则> | reset]",
    type=CommandType.LOCAL,
    handler=handle_permission,
)
