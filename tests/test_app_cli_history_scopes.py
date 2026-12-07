from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock


def test_cli_history_helper_binds_agent_and_write_tools_to_one_view() -> None:
    from birdcode.filehistory import bind_agent_file_history
    from birdcode.tools import ToolRegistry
    from birdcode.tools.edit_file import EditFile
    from birdcode.tools.write_file import WriteFile

    scoped_view = object()
    root_history = MagicMock()
    root_history.for_scope.return_value = scoped_view
    agent = SimpleNamespace(
        execution_scope_id="agent-cli",
        file_history=None,
    )
    registry = ToolRegistry()
    registry.register(WriteFile())
    registry.register(EditFile())

    result = bind_agent_file_history(root_history, agent, registry)

    root_history.for_scope.assert_called_once_with("agent-cli")
    assert result is scoped_view
    assert agent.file_history is scoped_view
    assert registry.get("WriteFile").file_history is scoped_view
    assert registry.get("EditFile").file_history is scoped_view
