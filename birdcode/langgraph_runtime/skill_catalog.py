"""Skill list changes appended to the conversation.

The system prompt lists the Skills found when the session started and stays
fixed: changing it would invalidate the provider's cache for the whole
history. When Skills are added, removed or re-described later, the next model
call is preceded by a notice carrying the complete current list, which
replaces every earlier one. The list the model last saw is read back from the
history, so resumed, rewound and compacted conversations are compared with
what they actually contain.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from langchain_core.messages import BaseMessage, HumanMessage

from birdcode.langgraph_runtime.state import (
    RUNTIME_NOTIFICATION_MESSAGE_KEY,
    SKILL_CATALOG_MESSAGE_KEY,
)

SKILL_CATALOG_HEADING = "You can use the following Skills:"
_NOTICE_OPENING = "<system-reminder>\nThe available Skills changed."


def skill_catalog_lines(entries: Iterable[tuple[str, str]]) -> str:
    """One ``- name: description`` line per Skill, as the model sees the list."""
    return "\n".join(f"- {name}: {description}" for name, description in entries)


def skill_catalog_section(lines: str) -> str:
    """The system prompt section for ``lines``; empty when there are no Skills."""
    return f"{SKILL_CATALOG_HEADING}\n\n{lines}" if lines else ""


def skill_catalog_notice(lines: str) -> HumanMessage:
    """The notice replacing every earlier Skill list with ``lines``."""
    if lines:
        body = (
            " This complete list replaces every earlier list of Skills in this "
            f"conversation:\n\n{lines}"
        )
    else:
        body = " No Skills are available now; do not load Skills named in earlier lists."
    return HumanMessage(
        content=f"{_NOTICE_OPENING}{body}\n</system-reminder>",
        additional_kwargs={
            RUNTIME_NOTIFICATION_MESSAGE_KEY: True,
            SKILL_CATALOG_MESSAGE_KEY: lines,
        },
    )


def announced_skill_catalog(messages: Sequence[BaseMessage], initial: str) -> str | None:
    """The Skill list the model last saw in ``messages``.

    ``initial`` is the system prompt's list, in effect until a notice replaces
    it. Returns None when the latest notice lost its metadata (it was rebuilt
    from the saved conversation): its list is unknown, so the caller announces
    the current one again rather than leave a stale list as the latest.
    """
    for message in reversed(messages):
        if not isinstance(message, HumanMessage):
            continue
        lines = message.additional_kwargs.get(SKILL_CATALOG_MESSAGE_KEY)
        if isinstance(lines, str):
            return lines
        if isinstance(message.content, str) and message.content.startswith(_NOTICE_OPENING):
            return None
    return initial


__all__ = [
    "SKILL_CATALOG_HEADING",
    "announced_skill_catalog",
    "skill_catalog_lines",
    "skill_catalog_notice",
    "skill_catalog_section",
]
