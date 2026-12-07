"""Copy BirdCode's conversation log out of a finished run.

``birdcode -p`` writes the conversation to ``<workspace>/.birdcode/sessions/
<session>.jsonl`` next to the execution trace (``events.jsonl``). Evaluations
keep it as ``session.jsonl`` so both records of an attempt sit side by side.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

SESSION_LOG_NAME = "session.jsonl"


def collect_session_log(sessions_dir: Path, target: Path) -> bool:
    """Copy the newest session log in ``sessions_dir`` to ``target``."""

    if not sessions_dir.is_dir():
        return False
    logs = sorted(
        (path for path in sessions_dir.glob("*.jsonl") if path.is_file()),
        key=lambda path: path.stat().st_mtime,
    )
    if not logs:
        return False
    shutil.copyfile(logs[-1], target)
    os.chmod(target, 0o600)
    return True
