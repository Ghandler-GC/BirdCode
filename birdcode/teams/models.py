from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from birdcode.locking import SidecarLock, state_file_lock

from birdcode.path_security import (
    absolute_path,
    secure_atomic_write_text,
    secure_read_text,
)
from birdcode.teams.progress import TeammateProgress


class BackendType(str, Enum):
    TMUX = "tmux"
    ITERM2 = "iterm2"
    IN_PROCESS = "in-process"


class TeammateState(str, Enum):
    STARTING = "starting"
    RUNNING = "running"
    IDLE = "idle"
    STOPPING = "stopping"
    STOPPED = "stopped"
    FAILED = "failed"
    ORPHANED = "orphaned"


_BUSY_STATES = {
    TeammateState.STARTING,
    TeammateState.RUNNING,
    TeammateState.STOPPING,
}
_REACHABLE_STATES = {
    TeammateState.STARTING,
    TeammateState.RUNNING,
    TeammateState.IDLE,
}


@dataclass
class TeammateInfo:
    name: str
    agent_id: str
    agent_type: str
    model: str
    worktree_path: str
    backend_type: str  # BackendType value
    state: TeammateState = TeammateState.STARTING
    is_active: bool | None = None
    session_id: str = ""
    # Where an in-process teammate's history lives, so the team can delete it.
    checkpoint_path: str = ""
    session_dir: str = ""
    backend_handle: str = ""
    current_turn_id: str = ""
    last_heartbeat: float | None = None
    progress: TeammateProgress | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.state, TeammateState):
            self.state = TeammateState(self.state)
        if self.is_active is True and self.state is TeammateState.STARTING:
            self.state = TeammateState.RUNNING
        elif self.is_active is False and self.state is TeammateState.STARTING:
            self.state = TeammateState.STOPPED
        self._sync_legacy_active()

    @property
    def is_busy(self) -> bool:
        return self.state in _BUSY_STATES

    @property
    def is_reachable(self) -> bool:
        return self.state in _REACHABLE_STATES

    def set_state(self, state: TeammateState) -> None:
        self.state = state
        self._sync_legacy_active()

    def _sync_legacy_active(self) -> None:
        self.is_active = self.is_busy

    def to_dict(self) -> dict:
        # Exclude progress (runtime-only, contains threading.Lock)
        return {
            "name": self.name,
            "agent_id": self.agent_id,
            "agent_type": self.agent_type,
            "model": self.model,
            "worktree_path": self.worktree_path,
            "backend_type": self.backend_type,
            "state": self.state.value,
            "is_active": self.is_active,
            "session_id": self.session_id,
            "checkpoint_path": self.checkpoint_path,
            "session_dir": self.session_dir,
            "backend_handle": self.backend_handle,
            "current_turn_id": self.current_turn_id,
            "last_heartbeat": self.last_heartbeat,
        }

    @classmethod
    def from_dict(cls, data: dict) -> TeammateInfo:
        values = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        if "state" not in values:
            values["state"] = (
                TeammateState.RUNNING
                if data.get("is_active") is not False
                else TeammateState.STOPPED
            )
        return cls(**values)


def _sanitize_name(name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]", "-", name.strip().lower())
    slug = re.sub(r"-+", "-", slug).strip("-")
    return slug or "team"


@dataclass
class AgentTeam:
    name: str
    lead_agent_id: str
    members: list[TeammateInfo] = field(default_factory=list)
    config_path: str = ""
    description: str = ""
    _ownership: SidecarLock | None = field(default=None, repr=False, compare=False)
    _read_only: bool = field(default=False, repr=False, compare=False)

    def get_member(self, name: str) -> TeammateInfo | None:
        for m in self.members:
            if m.name == name or m.agent_id == name:
                return m
        return None


    def add_member(self, member: TeammateInfo) -> None:
        self.members.append(member)

    def remove_member(self, name: str) -> bool:
        for i, m in enumerate(self.members):
            if m.name == name or m.agent_id == name:
                self.members.pop(i)
                return True
        return False


    def set_member_active(self, name: str, is_active: bool | None) -> bool:
        member = self.get_member(name)
        if member is None:
            return False
        state = (
            TeammateState.RUNNING
            if is_active is True
            else TeammateState.IDLE
            if is_active is False
            else TeammateState.ORPHANED
        )
        member.set_state(state)
        return True

    def set_member_state(self, name: str, state: TeammateState) -> bool:
        member = self.get_member(name)
        if member is None:
            return False
        member.set_state(state)
        return True

    def all_idle(self) -> bool:
        return all(not m.is_busy for m in self.members)


    def active_members(self) -> list[TeammateInfo]:
        return [m for m in self.members if m.is_busy]

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "lead_agent_id": self.lead_agent_id,
            "members": [m.to_dict() for m in self.members],
            "config_path": self.config_path,
            "description": self.description,
        }


    @classmethod
    def from_dict(cls, data: dict) -> AgentTeam:
        members = [TeammateInfo.from_dict(m) for m in data.get("members", [])]
        return cls(
            name=data["name"],
            lead_agent_id=data["lead_agent_id"],
            members=members,
            config_path=data.get("config_path", ""),
            description=data.get("description", ""),
        )

    def save(self) -> None:
        if self._read_only:
            raise PermissionError("Team configuration is read-only for this reader")
        path = absolute_path(self.config_path)
        if self._ownership is not None:
            self._ownership.assert_owned()
            self._save_owned(path)
        else:
            # Standalone creation also cooperates with any live TeamManager.
            with state_file_lock(path):
                self._save_owned(path)

    def _save_owned(self, path: Path) -> None:
        secure_atomic_write_text(
            path,
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False),
            root=_team_security_root(path),
        )

    @classmethod
    def load(cls, config_path: str, *, ownership: SidecarLock | None = None) -> AgentTeam:
        path = absolute_path(config_path)
        data = json.loads(secure_read_text(path, root=_team_security_root(path)))
        team = cls.from_dict(data)
        team.config_path = config_path
        team._ownership = ownership
        team._read_only = ownership is None
        return team


def resolve_team_dir(team_name: str) -> Path:
    slug = _sanitize_name(team_name)
    return Path.home() / ".birdcode" / "teams" / slug


def _team_security_root(path: Path) -> Path:
    candidate = absolute_path(path)
    parents = list(candidate.parents)
    for parent in parents:
        if parent.name == "teams" and parent.parent.name == ".birdcode":
            return parent.parent.parent
    return candidate.parent


def unique_team_name(team_name: str) -> str:
    slug = _sanitize_name(team_name)
    base_dir = Path.home() / ".birdcode" / "teams"
    if not (base_dir / slug).exists():
        return slug
    counter = 2
    while (base_dir / f"{slug}-{counter}").exists():
        counter += 1
    return f"{slug}-{counter}"
