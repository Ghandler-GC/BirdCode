from __future__ import annotations

from birdcode.commands.registry import Command, CommandContext, CommandType


async def handle_mcp(ctx: CommandContext) -> None:
    app = ctx.ui
    info = getattr(app, "_mcp_server_info", "")
    if not info:
        ctx.ui.add_system_message("No MCP servers connected")
        return

    lines = ["MCP 状态", "─────────────"]
    lines.append(info)

    mcp_mgr = getattr(app, "mcp_manager", None)
    if mcp_mgr and hasattr(mcp_mgr, "_clients"):
        for name, client in mcp_mgr._clients.items():
            status = mcp_mgr.server_status(name)
            tool_names = [
                t.name
                for t in ctx.agent.registry.list_tools()
                if getattr(t, "authorization_kind", "") == "mcp"
                and getattr(t, "mcp_identity", None) is not None
                and t.mcp_identity.server == name
            ]
            lines.append(
                f"\n  {name}: policy={status.policy}, "
                f"discovered={status.discovered_tools}, "
                f"registered={status.registered_tools}, "
                f"filtered={status.filtered_tools}"
            )
            lines.append(f"    sandbox: {status.sandbox}")
            if status.profile_matched_tools or status.profile_drifted_tools:
                lines.append(
                    "    local profile: "
                    f"matched={status.profile_matched_tools}, "
                    f"drifted={status.profile_drifted_tools}"
                )
            for tn in tool_names[:10]:
                short = tn.replace(f"mcp__{name}__", "")
                lines.append(f"    - {short}")
            if len(tool_names) > 10:
                lines.append(f"    … and {len(tool_names) - 10} more")

    ctx.ui.add_system_message("\n".join(lines))


MCP_COMMAND = Command(
    name="mcp",
    aliases=[],
    description="显示 MCP 服务器状态",
    usage="/mcp",
    type=CommandType.LOCAL,
    handler=handle_mcp,
)
