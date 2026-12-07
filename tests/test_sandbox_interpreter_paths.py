"""The sandbox can start the Python that runs BirdCode wherever it is installed.

uv, pyenv and conda install Python outside /usr. A virtual environment's
``bin/python`` then points there, often through further symlinks (uv links
``cpython-3.12-...`` to ``cpython-3.12.16-...``). Every sandboxed Python
process (file worker, hooks, MCP servers, checks) fails to start unless the
real installation is mounted and each symlink on the way exists inside.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from birdcode.sandbox import BubblewrapBackend, SandboxPolicy


def _policy(tmp_path: Path) -> SandboxPolicy:
    workspace = tmp_path / "workspace"
    workspace.mkdir(exist_ok=True)
    return SandboxPolicy(workspace_roots=(workspace,), session_tmp=tmp_path / "session")


def _command(tmp_path: Path) -> tuple[str, ...]:
    return BubblewrapBackend("/usr/bin/bwrap").build_command(
        ["true"], policy=_policy(tmp_path), cwd=tmp_path
    )


def _read_only_mounts(command: tuple[str, ...]) -> set[str]:
    return {command[i + 1] for i, part in enumerate(command) if part == "--ro-bind"}


def _symlinks(command: tuple[str, ...]) -> list[tuple[str, str]]:
    return [
        (command[i + 1], command[i + 2]) for i, part in enumerate(command) if part == "--symlink"
    ]


def _use_python(monkeypatch, *, executable: Path, prefix: Path, base_prefix: Path) -> None:
    monkeypatch.setattr(sys, "executable", str(executable))
    monkeypatch.setattr(sys, "prefix", str(prefix))
    monkeypatch.setattr(sys, "base_prefix", str(base_prefix))


@pytest.fixture
def uv_python(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """The layout uv creates, below the home directory."""
    home = tmp_path / "home"
    pythons = home / ".local" / "share" / "uv" / "python"
    real = pythons / "cpython-3.12.16-linux-x86_64-gnu"
    (real / "bin").mkdir(parents=True)
    (real / "lib" / "python3.12").mkdir(parents=True)
    (real / "bin" / "python3.12").write_text("", encoding="utf-8")
    minor = pythons / "cpython-3.12-linux-x86_64-gnu"
    minor.symlink_to(real)
    venv = tmp_path / "project" / ".venv"
    (venv / "bin").mkdir(parents=True)
    (venv / "bin" / "python").symlink_to(minor / "bin" / "python3.12")
    monkeypatch.setenv("HOME", str(home))
    _use_python(monkeypatch, executable=venv / "bin" / "python", prefix=venv, base_prefix=real)
    return venv, minor, real


def test_the_real_installation_is_mounted_read_only(tmp_path: Path, uv_python) -> None:
    venv, _minor, real = uv_python

    mounts = _read_only_mounts(_command(tmp_path))

    assert str(venv) in mounts
    assert str(real) in mounts


def test_each_symlink_on_the_way_is_recreated(tmp_path: Path, uv_python) -> None:
    venv, minor, real = uv_python

    links = _symlinks(_command(tmp_path))

    assert (str(real), str(minor)) in links
    # The venv's own link is inside the mounted venv and needs nothing.
    assert all(link != str(venv / "bin" / "python") for _target, link in links)


def test_relative_links_keep_their_target(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    real = tmp_path / "opt" / "python-3.12.16"
    (real / "bin").mkdir(parents=True)
    (real / "bin" / "python3.12").write_text("", encoding="utf-8")
    shims = tmp_path / "shims"
    shims.mkdir()
    (shims / "python").symlink_to("../opt/python-3.12.16/bin/python3.12")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    _use_python(monkeypatch, executable=shims / "python", prefix=real, base_prefix=real)

    command = _command(tmp_path)

    assert ("../opt/python-3.12.16/bin/python3.12", str(shims / "python")) in _symlinks(command)
    assert str(real) in _read_only_mounts(command)


@pytest.mark.parametrize("where", ["home", "home/.local"])
def test_a_python_installed_over_the_home_directory_is_not_mounted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, where: str
) -> None:
    # Mounting it would show the whole home (or ~/.local/share) to every
    # sandboxed command; the sandboxed Python fails to start instead.
    home = tmp_path / "home"
    prefix = tmp_path / where
    (prefix / "bin").mkdir(parents=True)
    (prefix / "bin" / "python3.12").write_text("", encoding="utf-8")
    monkeypatch.setenv("HOME", str(home))
    _use_python(
        monkeypatch, executable=prefix / "bin" / "python3.12", prefix=prefix, base_prefix=prefix
    )

    mounts = _read_only_mounts(_command(tmp_path))

    assert str(home) not in mounts
    assert str(prefix) not in mounts
    assert not any(Path(mount).is_relative_to(home) for mount in mounts)


def test_an_ancestor_of_the_home_directory_is_not_mounted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prefix = tmp_path / "users"
    (prefix / "bin").mkdir(parents=True)
    (prefix / "bin" / "python3.12").write_text("", encoding="utf-8")
    monkeypatch.setenv("HOME", str(prefix / "someone"))
    _use_python(
        monkeypatch, executable=prefix / "bin" / "python3.12", prefix=prefix, base_prefix=prefix
    )

    assert str(prefix) not in _read_only_mounts(_command(tmp_path))


def test_a_system_python_needs_nothing_extra(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    _use_python(
        monkeypatch,
        executable=Path("/usr/bin/python3"),
        prefix=Path("/usr"),
        base_prefix=Path("/usr"),
    )

    assert _symlinks(_command(tmp_path)) == []
