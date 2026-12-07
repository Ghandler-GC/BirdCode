"""Bubblewrap behaviour inside unprivileged containers.

Root in a container usually lacks CAP_SYS_ADMIN, and container runtimes mask
parts of /proc, so a fresh procfs mount is refused.  The self-test must use the
same namespace flags as real commands, and reusing the existing /proc is only
allowed after an explicit user opt-in.
"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
from pathlib import Path

import pytest

from birdcode.config import ConfigError, load_config
from birdcode.project_trust import ProjectTrustStore
from birdcode.sandbox import BubblewrapBackend, SandboxConfig, SandboxPolicy
from birdcode.sandbox.manager import SandboxManager, SandboxUnavailableError
from birdcode.validator import ConfigError as ValidatorConfigError
from birdcode.validator import validate_sandbox

PROC_FAILURE = b"bwrap: Can't mount proc on /newroot/proc: Operation not permitted\n"
FRESH_PROC = ("--proc", "/proc")
SHARED_PROC = ("--ro-bind", "/proc", "/proc")


class FakeBwrap:
    """Stand-in for subprocess.run that answers bubblewrap self-tests."""

    def __init__(
        self,
        *,
        fresh_proc_ok: bool,
        shared_proc_ok: bool = True,
        other_failure: bytes | None = None,
    ) -> None:
        self.fresh_proc_ok = fresh_proc_ok
        self.shared_proc_ok = shared_proc_ok
        self.other_failure = other_failure
        self.calls: list[tuple[str, ...]] = []

    def __call__(self, argv, **kwargs):
        del kwargs
        argv = tuple(argv)
        self.calls.append(argv)
        if self.other_failure is not None:
            return subprocess.CompletedProcess(argv, 1, b"", self.other_failure)
        if _proc_mount(argv) == FRESH_PROC:
            ok, error = self.fresh_proc_ok, PROC_FAILURE
        else:
            ok, error = self.shared_proc_ok, b"bwrap: shared proc failed\n"
        return subprocess.CompletedProcess(argv, 0 if ok else 1, b"", b"" if ok else error)


def _proc_mount(command) -> tuple[str, ...] | None:
    command = tuple(command)
    for index, part in enumerate(command):
        if command[index:index + 2] == FRESH_PROC:
            return FRESH_PROC
        if part == "--ro-bind" and command[index + 1:index + 3] == ("/proc", "/proc"):
            return SHARED_PROC
    return None


@pytest.fixture
def linux(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("birdcode.sandbox.backend.platform.system", lambda: "Linux")


def _install(monkeypatch: pytest.MonkeyPatch, fake: FakeBwrap) -> None:
    monkeypatch.setattr("birdcode.sandbox.backend.subprocess.run", fake)


def _policy(tmp_path: Path) -> SandboxPolicy:
    workspace = tmp_path / "workspace"
    workspace.mkdir(exist_ok=True)
    return SandboxPolicy(workspace_roots=(workspace,), session_tmp=tmp_path)


def test_probe_uses_the_same_namespace_flags_as_real_commands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, linux
) -> None:
    fake = FakeBwrap(fresh_proc_ok=True)
    _install(monkeypatch, fake)
    backend = BubblewrapBackend("/usr/bin/bwrap")

    assert backend.probe().available

    probe_argv = fake.calls[0]
    command = backend.build_command(["true"], policy=_policy(tmp_path), cwd=tmp_path)
    real_namespace_flags = {part for part in command if part.startswith("--unshare-")}
    # bubblewrap skips its automatic user namespace for uid 0, so root in a
    # container needs the explicit flag in the self-test as well.
    assert "--unshare-user" in probe_argv
    assert real_namespace_flags <= set(probe_argv)
    assert _proc_mount(probe_argv) == FRESH_PROC


def test_fresh_proc_failure_fails_closed_without_opt_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, linux
) -> None:
    fake = FakeBwrap(fresh_proc_ok=False)
    _install(monkeypatch, fake)
    backend = BubblewrapBackend("/usr/bin/bwrap")

    availability = backend.probe()

    assert availability.available is False
    assert "sandbox.weaker_nested_proc" in availability.reason
    assert len(fake.calls) == 1
    command = backend.build_command(["true"], policy=_policy(tmp_path), cwd=tmp_path)
    assert _proc_mount(command) == FRESH_PROC


def test_opt_in_reuses_existing_proc_only_after_fresh_mount_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, linux
) -> None:
    fake = FakeBwrap(fresh_proc_ok=False, shared_proc_ok=True)
    _install(monkeypatch, fake)
    backend = BubblewrapBackend("/usr/bin/bwrap", weaker_nested_proc=True)

    availability = backend.probe()

    assert availability.available is True
    assert "/proc" in availability.warning
    assert [_proc_mount(call) for call in fake.calls] == [FRESH_PROC, SHARED_PROC]
    policy = _policy(tmp_path)
    for command in (
        backend.build_command(["true"], policy=policy, cwd=tmp_path),
        backend.build_detached_command(["true"], policy=policy, cwd=tmp_path),
    ):
        assert _proc_mount(command) == SHARED_PROC
        assert "--proc" not in command
        # The separate user namespace keeps /proc/<pid>/root, environ and fd
        # of processes outside the sandbox behind the kernel ptrace check.
        assert {"--unshare-user", "--unshare-pid"} <= set(command)


def test_opt_in_keeps_fresh_proc_when_it_can_be_mounted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, linux
) -> None:
    fake = FakeBwrap(fresh_proc_ok=True)
    _install(monkeypatch, fake)
    backend = BubblewrapBackend("/usr/bin/bwrap", weaker_nested_proc=True)

    availability = backend.probe()

    assert availability.available is True
    assert availability.warning == ""
    assert len(fake.calls) == 1
    command = backend.build_command(["true"], policy=_policy(tmp_path), cwd=tmp_path)
    assert _proc_mount(command) == FRESH_PROC


def test_commands_built_before_probe_use_fresh_proc_even_with_opt_in(tmp_path: Path) -> None:
    backend = BubblewrapBackend("/usr/bin/bwrap", weaker_nested_proc=True)

    command = backend.build_command(["true"], policy=_policy(tmp_path), cwd=tmp_path)

    assert _proc_mount(command) == FRESH_PROC


def test_opt_in_still_fails_when_shared_proc_self_test_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, linux
) -> None:
    fake = FakeBwrap(fresh_proc_ok=False, shared_proc_ok=False)
    _install(monkeypatch, fake)
    backend = BubblewrapBackend("/usr/bin/bwrap", weaker_nested_proc=True)

    availability = backend.probe()

    assert availability.available is False
    assert "shared proc failed" in availability.reason
    command = backend.build_command(["true"], policy=_policy(tmp_path), cwd=tmp_path)
    assert _proc_mount(command) == FRESH_PROC


def test_opt_in_does_not_hide_other_self_test_failures(
    monkeypatch: pytest.MonkeyPatch, linux
) -> None:
    failure = b"bwrap: Creating new namespace failed: Operation not permitted\n"
    fake = FakeBwrap(fresh_proc_ok=False, other_failure=failure)
    _install(monkeypatch, fake)
    backend = BubblewrapBackend("/usr/bin/bwrap", weaker_nested_proc=True)

    availability = backend.probe()

    assert availability.available is False
    assert "Creating new namespace failed" in availability.reason
    assert len(fake.calls) == 1


def test_manager_passes_opt_in_and_reports_weaker_proc_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, linux
) -> None:
    _install(monkeypatch, FakeBwrap(fresh_proc_ok=False))
    monkeypatch.setattr("birdcode.sandbox.backend.shutil.which", lambda name: "/usr/bin/bwrap")
    manager = SandboxManager(tmp_path, SandboxConfig(weaker_nested_proc=True))
    try:
        status = manager.initialize("default")

        assert status.backend == "bubblewrap"
        assert status.enforced is True
        assert "/proc" in status.warning
    finally:
        manager.close()


def test_manager_without_opt_in_fails_closed_with_configuration_hint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, linux
) -> None:
    _install(monkeypatch, FakeBwrap(fresh_proc_ok=False))
    monkeypatch.setattr("birdcode.sandbox.backend.shutil.which", lambda name: "/usr/bin/bwrap")
    manager = SandboxManager(tmp_path, SandboxConfig())
    try:
        with pytest.raises(SandboxUnavailableError, match="sandbox.weaker_nested_proc"):
            manager.initialize("default")
    finally:
        manager.close()


def test_validator_accepts_weaker_nested_proc_as_boolean_defaulting_to_false() -> None:
    assert validate_sandbox(None)["weaker_nested_proc"] is False
    assert validate_sandbox({})["weaker_nested_proc"] is False
    assert validate_sandbox({"weaker_nested_proc": True})["weaker_nested_proc"] is True
    with pytest.raises(ValidatorConfigError, match="weaker_nested_proc"):
        validate_sandbox({"weaker_nested_proc": "yes"})


def _write_user_config(home: Path, split_config, sandbox_yaml: str) -> None:
    path = home / ".birdcode" / "config.yaml"
    path.parent.mkdir(parents=True)
    split_config(
        path,
        "providers:\n"
        "  - name: user\n"
        "    protocol: openai\n"
        "    base_url: https://api.example.invalid\n"
        "    model: user-model\n"
        "    api_key: private\n" + sandbox_yaml,
    )


def _write_project_config(project: Path, content: str) -> None:
    path = project / ".birdcode" / "config.yaml"
    path.parent.mkdir(parents=True)
    path.write_text(content, encoding="utf-8")


def test_user_config_can_enable_weaker_nested_proc(tmp_path: Path, split_config) -> None:
    home = tmp_path / "home"
    project = tmp_path / "project"
    project.mkdir()
    _write_user_config(home, split_config, "sandbox:\n  weaker_nested_proc: true\n")

    config = load_config(
        project_root=project, trust_store=ProjectTrustStore(tmp_path / "trusted.json")
    )

    assert config.sandbox.weaker_nested_proc is True


def test_project_config_cannot_enable_weaker_nested_proc(tmp_path: Path, split_config) -> None:
    home = tmp_path / "home"
    project = tmp_path / "project"
    project.mkdir()
    _write_user_config(home, split_config, "")
    _write_project_config(project, "sandbox:\n  weaker_nested_proc: true\n")
    store = ProjectTrustStore(tmp_path / "trusted.json")
    store.trust(project)

    with pytest.raises(ConfigError, match="weaker_nested_proc"):
        load_config(project_root=project, trust_store=store)


def test_project_config_can_turn_off_user_weaker_nested_proc(
    tmp_path: Path, split_config
) -> None:
    home = tmp_path / "home"
    project = tmp_path / "project"
    project.mkdir()
    _write_user_config(home, split_config, "sandbox:\n  weaker_nested_proc: true\n")
    _write_project_config(project, "sandbox:\n  weaker_nested_proc: false\n")
    store = ProjectTrustStore(tmp_path / "trusted.json")
    store.trust(project)

    config = load_config(project_root=project, trust_store=store)

    assert config.sandbox.weaker_nested_proc is False


def _bwrap_user_namespaces_work() -> bool:
    executable = shutil.which("bwrap")
    if platform.system() != "Linux" or executable is None:
        return False
    completed = subprocess.run(
        (executable, "--unshare-user", "--ro-bind", "/", "/", "true"),
        capture_output=True,
        timeout=10,
        check=False,
    )
    return completed.returncode == 0


@pytest.mark.skipif(
    not _bwrap_user_namespaces_work(),
    reason="requires Linux bubblewrap with user namespaces",
)
def test_real_shared_proc_mode_keeps_outside_processes_and_network_isolated(
    tmp_path: Path,
) -> None:
    backend = BubblewrapBackend(shutil.which("bwrap"), weaker_nested_proc=True)
    # Exercise the container fallback on any host, including ones where a
    # fresh /proc would have worked.
    backend._mount_fresh_proc = False
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    session_tmp = tmp_path / "session"
    session_tmp.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("original", encoding="utf-8")
    policy = SandboxPolicy(workspace_roots=(workspace,), session_tmp=session_tmp)
    script = (
        'echo ok > inside.txt; '
        # Escaping through an outside process's root must stay blocked.
        '(echo escaped > "/proc/$1/root$2") 2>/dev/null '
        '&& echo root=writable || echo root=blocked; '
        'cat "/proc/$1/environ" >/dev/null 2>&1 '
        '&& echo environ=readable || echo environ=blocked; '
        # /proc/self must still resolve to the sandboxed process's own netns.
        'echo "net=$(tail -n +3 /proc/self/net/dev | cut -d: -f1 | tr -d " " | tr "\\n" ,)"'
    )
    command = backend.build_command(
        ["/bin/sh", "-c", script, "sh", str(os.getpid()), str(outside)],
        policy=policy,
        cwd=workspace,
    )

    completed = subprocess.run(
        command, cwd=workspace, capture_output=True, text=True, timeout=30, check=False
    )

    assert completed.returncode == 0, completed.stderr
    assert (workspace / "inside.txt").read_text(encoding="utf-8") == "ok\n"
    lines = completed.stdout.splitlines()
    assert "root=blocked" in lines
    assert "environ=blocked" in lines
    assert "net=lo," in lines
    assert outside.read_text(encoding="utf-8") == "original"
