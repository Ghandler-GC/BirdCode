import asyncio
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
import yaml


@pytest.fixture
def split_config(tmp_path, monkeypatch):
    """Write existing config fixtures into separate providers/MCP/settings files.

    ``providers`` moves to the user's providers.yaml and an ``mcp`` mapping
    moves to the sibling mcp.yaml (mcp.local.yaml for config.local.yaml),
    matching the supported file layout.
    """
    default_home = tmp_path / "user-home"
    provider_dir = default_home / ".birdcode"
    provider_dir.mkdir(parents=True, exist_ok=True)
    (provider_dir / "providers.yaml").write_text(
        "providers:\n  - name: test\n    protocol: openai\n"
        "    base_url: https://api.example.invalid\n    model: test\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(Path, "home", lambda: default_home)

    def write(path, content, *, encoding="utf-8"):
        raw = yaml.safe_load(content)
        providers = raw.pop("providers")
        home = path.parent.parent if path.parent.name == ".birdcode" else default_home
        directory = home / ".birdcode"
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "providers.yaml").write_text(
            yaml.safe_dump({"providers": providers}, sort_keys=False), encoding=encoding
        )
        monkeypatch.setattr(Path, "home", lambda: home)
        if isinstance(raw.get("mcp"), dict):
            mcp_name = "mcp.local.yaml" if path.name == "config.local.yaml" else "mcp.yaml"
            path.with_name(mcp_name).write_text(
                yaml.safe_dump({"version": 1, **raw.pop("mcp")}, sort_keys=False),
                encoding=encoding,
            )
        return path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding=encoding)

    return write


@pytest.fixture
def fake_process_ownership(monkeypatch):
    """Interpreter/permission unit tests mock execution, including ownership.

    Real subprocess ownership is covered by test_process_lifecycle instead.
    """
    async def spawn(argv, **kwargs):
        return await asyncio.create_subprocess_exec(*argv, **kwargs), None

    monkeypatch.setattr("birdcode.sandbox.executor.spawn_process", spawn)
    monkeypatch.setattr("birdcode.sandbox.executor.wait_process_tree_exit", lambda process, **_: process.wait())
    monkeypatch.setattr("birdcode.sandbox.executor.terminate_process_tree", AsyncMock(return_value=True))
    # Bash commands without a timeout run as managed tasks, which import these.
    monkeypatch.setattr("birdcode.runtime.process_tasks.wait_process_tree_exit", lambda process, **_: process.wait())
    monkeypatch.setattr("birdcode.runtime.process_tasks.terminate_process_tree", AsyncMock(return_value=True))
    monkeypatch.setattr("birdcode.runtime.process_tasks.close_process_status", lambda process: None)
