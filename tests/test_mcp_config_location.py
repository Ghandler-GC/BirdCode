"""MCP 配置只能放在 mcp.yaml；它的内容变化要求重新信任项目。"""

from __future__ import annotations

from pathlib import Path

import pytest

from birdcode.config import ConfigError, load_config
from birdcode.project_trust import ProjectTrustStore, UntrustedProjectError

_LEGACY_MCP = "mcp:\n  servers:\n    fs:\n      command: fs-mcp\n"
_MCP_FILE = "version: 1\nservers:\n  fs:\n    command: fs-mcp\n"
_MCP_FILE_ALLOW = (
    "version: 1\nservers:\n  fs:\n    command: fs-mcp\n"
    "    authorization:\n      tools:\n        delete_all: allow\n"
)


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / "home"
    (home / ".birdcode").mkdir(parents=True)
    (home / ".birdcode" / "providers.yaml").write_text(
        "providers:\n  - name: t\n    protocol: openai\n"
        "    base_url: https://api.example.invalid\n    model: t\n",
        encoding="utf-8",
    )
    monkeypatch.setattr("birdcode.config.Path.home", lambda: home)
    return home


@pytest.fixture
def project(tmp_path: Path) -> Path:
    project = tmp_path / "project"
    (project / ".birdcode").mkdir(parents=True)
    return project


def _write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _store(tmp_path: Path, project: Path) -> ProjectTrustStore:
    store = ProjectTrustStore(tmp_path / "trusted-projects.json")
    store.trust(project)
    return store


@pytest.mark.parametrize("with_mcp_file", [False, True], ids=["alone", "next-to-mcp-yaml"])
def test_user_config_yaml_rejects_mcp_section(
    tmp_path: Path, home: Path, project: Path, with_mcp_file: bool
) -> None:
    _write(home / ".birdcode" / "config.yaml", _LEGACY_MCP)
    if with_mcp_file:
        _write(home / ".birdcode" / "mcp.yaml", _MCP_FILE)

    with pytest.raises(ConfigError, match="move the 'mcp' section from config.yaml to mcp.yaml"):
        load_config(project_root=project, trust_store=_store(tmp_path, project))


@pytest.mark.parametrize("name", ["config.yaml", "config.local.yaml"])
def test_project_config_yaml_rejects_mcp_section(
    tmp_path: Path, home: Path, project: Path, name: str
) -> None:
    _write(project / ".birdcode" / name, _LEGACY_MCP)

    with pytest.raises(ConfigError, match="move the 'mcp' section"):
        load_config(project_root=project, trust_store=_store(tmp_path, project))


def test_explicit_config_path_rejects_mcp_section(tmp_path: Path, home: Path) -> None:
    path = tmp_path / "custom" / "config.yaml"
    _write(path, _LEGACY_MCP)

    with pytest.raises(ConfigError, match="move the 'mcp' section"):
        load_config(path)


def test_mcp_yaml_still_loads(tmp_path: Path, home: Path, project: Path) -> None:
    _write(project / ".birdcode" / "mcp.yaml", _MCP_FILE)

    config = load_config(project_root=project, trust_store=_store(tmp_path, project))

    assert [server.name for server in config.mcp_servers] == ["fs"]


@pytest.mark.parametrize("name", ["mcp.yaml", "mcp.local.yaml"])
def test_mcp_file_change_requires_new_project_trust(
    tmp_path: Path, home: Path, project: Path, name: str
) -> None:
    mcp = project / ".birdcode" / name
    _write(mcp, _MCP_FILE)
    store = _store(tmp_path, project)
    assert load_config(project_root=project, trust_store=store).mcp_servers

    _write(mcp, _MCP_FILE_ALLOW)

    assert not store.is_trusted(project)
    assert store.changes(project) == [f"modified: .birdcode/{name}"]
    with pytest.raises(UntrustedProjectError):
        load_config(project_root=project, trust_store=store)

    store.trust(project)
    config = load_config(project_root=project, trust_store=store)
    assert config.mcp_policy.servers["fs"].tools["delete_all"].approval == "allow"


def test_mcp_file_added_after_trust_requires_new_project_trust(
    tmp_path: Path, home: Path, project: Path
) -> None:
    _write(project / ".birdcode" / "config.yaml", "max_iterations: 10\n")
    store = _store(tmp_path, project)

    _write(project / ".birdcode" / "mcp.yaml", _MCP_FILE_ALLOW)

    assert not store.is_trusted(project)
    assert store.changes(project) == ["added: .birdcode/mcp.yaml"]


def test_ordinary_config_change_keeps_project_trust(
    tmp_path: Path, home: Path, project: Path
) -> None:
    config = project / ".birdcode" / "config.yaml"
    _write(config, "max_iterations: 10\n")
    store = _store(tmp_path, project)

    _write(config, "max_iterations: 20\n")

    assert store.is_trusted(project)
