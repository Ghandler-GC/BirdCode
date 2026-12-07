from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime


@dataclass
class Worktree:
    name: str
    path: str
    branch: str
    based_on: str
    head_commit: str
    physical_id: str = ""
    created: datetime = field(default_factory=datetime.now)

    @property
    def id(self) -> str:
        return self.physical_id or self.name

    @property
    def logical_name(self) -> str:
        return self.name
