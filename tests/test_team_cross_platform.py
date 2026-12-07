"""Cross-platform import regressions for the team subsystem."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def test_team_manager_imports_without_fcntl() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                "sys.modules['fcntl'] = None; "
                "from birdcode.teams.manager import TeamManager; "
                "assert TeamManager is not None"
            ),
        ],
        cwd=Path(__file__).parent.parent,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
