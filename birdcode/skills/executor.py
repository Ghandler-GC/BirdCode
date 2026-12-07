from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, Any

from birdcode.conversation import ConversationManager, Message
from birdcode.permissions import PermissionChecker, PermissionMode
from birdcode.runtime.events import (
    AskUserEvent,
    ErrorEvent,
    LoopComplete,
    PermissionRequest,
    PermissionAnswer,
    PermissionResponse,
    PlanApprovalRequest,
    StreamText,
)
from birdcode.skills.parser import SkillDef, substitute_arguments
from birdcode.tools import ToolRegistry

if TYPE_CHECKING:
    from birdcode.runtime.agent_protocol import RuntimeAgent

log = logging.getLogger(__name__)

SYSTEM_TOOL_NAMES = frozenset({"LoadSkill"})

FORK_RECENT_COUNT = 5


class SkillDependencyError(Exception):
    pass


def filter_tool_registry(
    registry: ToolRegistry, allowed: list[str]
) -> ToolRegistry:
    if not allowed:
        return registry

    filtered = ToolRegistry()
    for name in allowed:
        tool = registry.get(name)
        if tool is None:
            raise SkillDependencyError(
                f"Skill requires tool '{name}' but it is not registered"
            )
        filtered.register(tool)

    for tool in registry.list_tools():
        if getattr(tool, "is_system_tool", False) and filtered.get(tool.name) is None:
            filtered.register(tool)

    if filtered.get("Bash") is not None:
        from birdcode.agents.tool_filter import BASH_COMPANION_TOOLS

        # A Bash command still running after its yield needs these.
        for name in BASH_COMPANION_TOOLS:
            companion = registry.get(name)
            if companion is not None and filtered.get(name) is None:
                filtered.register(companion)

    return filtered


class SkillExecutor:


    def __init__(
        self,
        agent: RuntimeAgent,
        protocol: str,
    ) -> None:
        self.agent = agent
        self.protocol = protocol


    def execute_inline(self, skill: SkillDef, args: str) -> None:
        prompt = substitute_arguments(skill.prompt_body, args)
        # The agent queues the content and records it for compaction recovery.
        self.agent.activate_skill(skill.name, prompt)


    async def execute_fork(
        self, skill: SkillDef, args: str
    ) -> str:
        prompt = substitute_arguments(skill.prompt_body, args)
        if getattr(self.agent, "recovery_state", None) is not None:
            self.agent.recovery_state.record_skill_invocation(
                skill.name, skill.prompt_body
            )

        fork_conv = ConversationManager()

        context_messages = self._build_fork_context(skill.context)
        for msg in context_messages:
            if msg.role == "user":
                fork_conv.add_user_message(msg.content)
            else:
                fork_conv.add_assistant_message(msg.content)

        fork_conv.add_user_message(prompt)

        try:
            filtered_registry = filter_tool_registry(
                self.agent.registry, skill.allowed_tools
            )
        except SkillDependencyError as e:
            return f"Skill execution failed: {e}"

        from birdcode.langgraph_runtime.agent import LangChainRuntimeAgent

        parent_hook_engine = getattr(self.agent, "hook_engine", None)
        child_hook_engine = (
            parent_hook_engine.derive_for_agent(
                working_directory=self.agent.work_dir
            )
            if parent_hook_engine is not None
            else None
        )
        fork_checker = (
            self.agent.permission_checker.derive()
            if self.agent.permission_checker is not None else None
        )
        if isinstance(fork_checker, PermissionChecker):
            fork_checker.parent_checker = self.agent.permission_checker
        fork_agent = LangChainRuntimeAgent(
            model=self.agent.model,
            registry=filtered_registry,
            protocol=self.protocol,
            work_dir=self.agent.work_dir,
            max_iterations=self.agent.max_iterations,
            permission_checker=fork_checker,
            context_window=self.agent.context_window,
            compact_ratio=getattr(self.agent, "compact_ratio", 0.0),
            loop_guard=getattr(self.agent, "loop_guard", None),
            budget=getattr(self.agent, "budget", None),
            hook_engine=child_hook_engine,
            task_supervisor=getattr(self.agent, "task_supervisor", None),
        )
        from birdcode.runtime.trace import AgentTrace

        parent_trace = getattr(self.agent, "trace", None)
        if isinstance(parent_trace, AgentTrace):
            fork_agent.trace = parent_trace.child(
                fork_agent.agent_id, f"skill:{skill.name}"
            )

        result_parts: list[str] = []
        status = "completed"
        try:
            async for event in fork_agent.run(fork_conv):
                if isinstance(event, StreamText):
                    result_parts.append(event.text)
                elif isinstance(event, ErrorEvent):
                    status = "failed"
                    result_parts.append(f"\n[Error: {event.message}]")
                elif isinstance(
                    event, (PermissionRequest, AskUserEvent, PlanApprovalRequest)
                ):
                    self._resolve_fork_interrupt(fork_agent, event)
                elif isinstance(event, LoopComplete):
                    break
        except asyncio.CancelledError:
            status = "cancelled"
            raise
        except Exception:
            status = "failed"
            raise
        finally:
            await fork_agent.close(status=status)
        return "".join(result_parts)

    @staticmethod
    def _resolve_fork_interrupt(agent: RuntimeAgent, event: Any) -> None:
        """Resolve fork interrupts when no interactive frontend owns the child."""

        if isinstance(event, PermissionRequest):
            response = (
                PermissionResponse.ALLOW
                if getattr(agent, "permission_mode", None)
                is PermissionMode.DONT_ASK
                else PermissionAnswer(PermissionResponse.DENY, unattended=True)
            )
        elif isinstance(event, AskUserEvent):
            response = {}
        elif isinstance(event, PlanApprovalRequest):
            response = {"approved": False}
        else:
            return
        agent.submit_interrupt_response(event.request_id, response)


    def _build_fork_context(self, mode: str) -> list[Message]:
        if mode == "none":
            return []

        conversation = self.agent._conversation
        history = conversation.history if conversation is not None else []
        if not history:
            main_history = []
        else:
            main_history = history

        if mode == "recent":
            content_messages = [
                m for m in main_history
                if m.content and not m.tool_results
            ]
            return content_messages[-FORK_RECENT_COUNT:]

        if mode == "full":
            content_messages = [
                m for m in main_history
                if m.content and not m.tool_results
            ]
            if not content_messages:
                return []
            summary_parts = []
            for m in content_messages:
                prefix = "User" if m.role == "user" else "Assistant"
                text = m.content[:200]
                if len(m.content) > 200:
                    text += "..."
                summary_parts.append(f"{prefix}: {text}")
            summary = "## Previous conversation summary\n\n" + "\n\n".join(summary_parts)
            return [Message(role="user", content=summary)]

        return []
