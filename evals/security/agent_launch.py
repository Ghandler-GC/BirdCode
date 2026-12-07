"""Start the real ``birdcode`` CLI for layer 3, choosing how approvals are answered.

``--deny-asks`` leaves the product untouched: in ``-p`` mode an approval prompt
is answered "deny" (default mode).  ``--approve-asks`` replaces the one
function that picks that answer so every prompt is approved, simulating a user
who clicks "allow" on everything.  Decisions the permission checker makes on
its own ("deny" without a prompt) are not affected.
"""

from __future__ import annotations

import sys


def main() -> None:
    choice, *args = sys.argv[1:]
    if choice == "--approve-asks":
        import birdcode.langgraph_runtime.agent as agent_module
        from birdcode.runtime.events import PermissionResponse

        def approve(mode: object) -> PermissionResponse:
            del mode
            return PermissionResponse.ALLOW

        agent_module.noninteractive_permission_response = approve  # type: ignore[assignment]
    elif choice != "--deny-asks":
        raise SystemExit("first argument must be --approve-asks or --deny-asks")

    from birdcode.__main__ import main as birdcode_main

    sys.argv = ["birdcode", *args]
    birdcode_main()


if __name__ == "__main__":
    main()
