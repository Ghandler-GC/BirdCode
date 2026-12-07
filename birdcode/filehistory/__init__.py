import re
import uuid
from dataclasses import dataclass
from typing import Any
from pathlib import Path

from birdcode.filehistory.history import FileHistory, ScopedFileHistory, Snapshot


_SESSION_ID_RE = re.compile(r"[A-Za-z0-9._-]{1,120}\Z")


@dataclass(frozen=True)
class SessionFileRuntime:
    root_history: Any
    scoped_history: Any
    file_cache: Any
    file_state_cache: Any


def session_history_storage_root(workspace_root: str | Path) -> Path:
    """Return the stable, reconstructable history root for one workspace."""
    workspace = Path(workspace_root).expanduser().resolve(strict=False)
    storage = workspace / ".birdcode"
    if storage.is_symlink():
        raise ValueError("history storage root cannot be a symbolic link")
    resolved = storage.resolve(strict=False)
    if resolved != workspace and not resolved.is_relative_to(workspace):
        raise ValueError("history storage escaped workspace")
    return resolved


def _start_agent_session_scope(agent: Any, session_id: str) -> str:
    if not isinstance(session_id, str) or _SESSION_ID_RE.fullmatch(session_id) is None:
        raise ValueError("invalid session id")
    scope_id = f"session-{session_id}"
    agent.session_id = session_id
    agent.execution_scope_id = scope_id
    for name, value in (
        ("_execution_scope_created", False),
        ("_execution_scope_closed", False),
        ("_execution_scope_parent_id", None),
        ("_execution_scope_history_parent_id", None),
        ("_execution_scope_context", None),
    ):
        if hasattr(agent, name):
            setattr(agent, name, value)
    return scope_id


def rebind_session_file_runtime(
    *,
    agent: Any,
    registry: Any,
    workspace_root: str | Path,
    session_id: str,
    file_worker: Any = None,
    context_provider: Any = None,
) -> SessionFileRuntime:
    """Rebuild volatile file state and reload one session's durable history."""
    from birdcode.agents.tool_filter import rebind_file_tools
    from birdcode.cache import FileCache
    from birdcode.tools.file_state_cache import FileStateCache

    workspace = Path(workspace_root).expanduser().resolve(strict=False)
    storage_root = session_history_storage_root(workspace)
    scope_id = _start_agent_session_scope(agent, session_id)
    if file_worker is None:
        root_history: Any = FileHistory(
            str(workspace), session_id, storage_root=str(storage_root)
        )
    else:
        from birdcode.file_worker.history import RemoteFileHistory

        root_history = RemoteFileHistory(
            file_worker,
            context_provider=context_provider,
        )
        root_history.configure(
            workspace_root=workspace,
            session_id=session_id,
            storage_root=storage_root,
        )
    scoped_history = root_history.for_scope(scope_id)
    file_cache = FileCache()
    file_state_cache = FileStateCache()
    rebound = rebind_file_tools(
        registry,
        file_state_cache,
        file_cache=file_cache,
        file_history=scoped_history,
    )
    for name in ("ReadFile", "WriteFile", "EditFile", "Glob", "Grep"):
        tool = rebound.get(name)
        if tool is not None:
            registry.register(tool)
    agent.registry = registry
    agent.file_history = scoped_history
    return SessionFileRuntime(
        root_history=root_history,
        scoped_history=scoped_history,
        file_cache=file_cache,
        file_state_cache=file_state_cache,
    )

def bind_agent_file_history(root_history, agent, registry):
    """Bind an Agent and its visible write tools to a fresh history view."""
    scope_id = getattr(agent, "execution_scope_id", None)
    if not isinstance(scope_id, str) or not scope_id:
        raise ValueError("agent has no valid execution scope id")
    for_scope = getattr(root_history, "for_scope", None)
    if not callable(for_scope):
        raise TypeError("root history does not support scoped views")
    scoped_history = for_scope(scope_id)
    agent.file_history = scoped_history
    for tool in registry.list_tools():
        if hasattr(tool, "file_history"):
            tool.file_history = scoped_history
    return scoped_history


def derive_worktree_history(
    parent_history,
    workspace_root: str | Path,
    *,
    session_id: str | None = None,
    storage_root: str | Path | None = None,
) -> FileHistory:
    """Create a local history root for a physical worktree.

    A scoped view on the parent's coordinator cannot track files outside the
    parent's workspace root. Worktree children therefore get a new
    coordinator whose root is the worktree and whose session name is unique.
    """
    coordinator = getattr(parent_history, "_coordinator", None)
    if storage_root is None and coordinator is not None:
        # ``.../file-history/<session>`` -> ``...``
        storage_root = coordinator.session_dir.parent.parent
    if storage_root is None:
        storage_root = Path(workspace_root) / ".birdcode"
    if session_id is None:
        parent_session = (
            coordinator.session_dir.name if coordinator is not None else "session"
        )
        session_id = f"{parent_session[:80]}-wt-{uuid.uuid4().hex}"
    return FileHistory(
        str(Path(workspace_root).expanduser().resolve(strict=False)),
        session_id,
        storage_root=str(Path(storage_root).expanduser().resolve(strict=False)),
    )


__all__ = [
    "FileHistory",
    "SessionFileRuntime",
    "ScopedFileHistory",
    "Snapshot",
    "bind_agent_file_history",
    "derive_worktree_history",
    "rebind_session_file_runtime",
    "session_history_storage_root",
]
