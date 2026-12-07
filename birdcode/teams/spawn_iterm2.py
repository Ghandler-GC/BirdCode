from __future__ import annotations

import logging
import subprocess
from dataclasses import dataclass

log = logging.getLogger(__name__)


@dataclass
class ITermPaneInfo:
    session_id: str


class ITermSpawnError(Exception):
    pass


def _run_it2(*args: str) -> str:
    result = subprocess.run(
        ["it2", *args],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    if result.returncode != 0:
        raise ITermSpawnError(f"it2 {' '.join(args)} failed: {result.stderr.strip()}")
    return result.stdout.strip()


def spawn_iterm2_teammate(
    team_name: str,
    teammate_name: str,
    launch_command: str,
) -> ITermPaneInfo:
    """Start an iTerm2 pane with an already-authorized command."""
    if not launch_command or "\x00" in launch_command:
        raise ITermSpawnError("launch_command must be a non-empty command")

    try:
        session_id = _run_it2("split-pane", "--command", launch_command)
    except ITermSpawnError as e:
        raise ITermSpawnError(f"Failed to spawn iTerm2 pane for {teammate_name}: {e}") from e

    log.info("Spawned iTerm2 teammate %s in session %s", teammate_name, session_id)
    return ITermPaneInfo(session_id=session_id)


def kill_session(session_id: str) -> None:
    if not session_id or "\x00" in session_id:
        raise ITermSpawnError("session_id must be a non-empty identifier")
    _run_it2("session", "close", "--force", session_id)
