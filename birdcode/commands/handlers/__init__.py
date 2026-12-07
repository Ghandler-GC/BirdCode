from __future__ import annotations

from birdcode.commands.handlers.goal import GOAL_COMMAND
from birdcode.commands.handlers.clear import CLEAR_COMMAND
from birdcode.commands.handlers.diff import DIFF_COMMAND
from birdcode.commands.handlers.compact import COMPACT_COMMAND
from birdcode.commands.handlers.do import DO_COMMAND
from birdcode.commands.handlers.help import HELP_COMMAND
from birdcode.commands.handlers.mcp import MCP_COMMAND
from birdcode.commands.handlers.memory import MEMORY_COMMAND
from birdcode.commands.handlers.permission import PERMISSION_COMMAND
from birdcode.commands.handlers.plan import PLAN_COMMAND
from birdcode.commands.handlers.session import RESUME_COMMAND, SESSION_COMMAND
from birdcode.commands.handlers.skill import SKILL_COMMAND
from birdcode.commands.handlers.rewind import REWIND_COMMAND
from birdcode.commands.handlers.status import STATUS_COMMAND
from birdcode.commands.handlers.processes import PROCESSES_COMMAND
from birdcode.commands.handlers.tools import TOOLS_COMMAND
from birdcode.commands.registry import CommandRegistry


ALL_COMMANDS = [
    GOAL_COMMAND,
    HELP_COMMAND,
    COMPACT_COMMAND,
    CLEAR_COMMAND,
    DO_COMMAND,
    PLAN_COMMAND,
    SESSION_COMMAND,
    RESUME_COMMAND,
    MCP_COMMAND,
    MEMORY_COMMAND,
    PERMISSION_COMMAND,
    REWIND_COMMAND,
    DIFF_COMMAND,
    STATUS_COMMAND,
    PROCESSES_COMMAND,
    TOOLS_COMMAND,
    SKILL_COMMAND,
]


def register_all_commands(registry: CommandRegistry) -> None:
    for cmd in ALL_COMMANDS:
        registry.register_sync(cmd)
