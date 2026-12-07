from __future__ import annotations

import asyncio
from dataclasses import replace
import os
from pathlib import Path
import stat

import pytest

import birdcode.file_access as file_access
from birdcode.file_access import locked_file, read_snapshot
from birdcode.tools.edit_file import EditFile, Params as EditParams
from birdcode.tools.file_state_cache import FileStateCache
from birdcode.tools.write_file import WriteFile, Params as WriteParams


def update(path, kind, content, state=None):
    if kind == "edit":
        return asyncio.run(EditFile(file_state_cache=state).execute(
            EditParams(file_path=str(path), old_string="deny", new_string=content),
        ))
    return asyncio.run(WriteFile(file_state_cache=state).execute(
        WriteParams(file_path=str(path), content=content),
    ))


@pytest.mark.parametrize("kind", ["edit", "write"])
def test_hardlink_edit_replaces_only_the_requested_name(tmp_path, kind):
    protected = tmp_path / "permissions.local.yaml"
    protected.write_text("deny", encoding="utf-8")
    alias = tmp_path / "notes.txt"
    os.link(protected, alias)
    old_identity = (protected.stat().st_dev, protected.stat().st_ino)
    state = FileStateCache()
    state.update(str(alias))
    result = update(alias, kind, "allow", state)
    assert not result.is_error, result.output
    assert protected.read_text(encoding="utf-8") == "deny"
    assert alias.read_text(encoding="utf-8") == "allow"
    assert (alias.stat().st_dev, alias.stat().st_ino) != old_identity
    assert state.check(str(alias)) == (True, "")
    assert not update(alias, "write", "again", state).is_error


@pytest.mark.parametrize("kind", ["edit", "write"])
def test_publish_failure_never_falls_back_to_overwriting(tmp_path, monkeypatch, kind):
    target = tmp_path / "code.py"
    target.write_text("deny", encoding="utf-8")
    original = read_snapshot(target)

    def fail(source, destination):
        assert destination == target
        assert Path(source).read_bytes() == b"allow"
        assert target.read_bytes() == original.data
        raise PermissionError("replacement blocked")

    monkeypatch.setattr(file_access, "_publish_replacement", fail, raising=False)
    result = update(target, kind, "allow")
    assert result.is_error
    assert read_snapshot(target) == original
    assert list(tmp_path.iterdir()) == [target]


def test_new_file_is_invisible_until_complete_publication(tmp_path):
    target = tmp_path / "new.py"
    with locked_file(target, exclusive=True, create=True) as transaction:
        assert not target.exists()
        transaction.write("complete", expected=transaction.snapshot().version)
        assert target.read_text(encoding="utf-8") == "complete"
    assert list(tmp_path.iterdir()) == [target]


def test_external_creator_is_not_overwritten_at_publication(tmp_path):
    target = tmp_path / "new.py"
    with locked_file(target, exclusive=True, create=True) as transaction:
        version = transaction.snapshot().version
        target.write_text("other creator", encoding="utf-8")
        with pytest.raises((FileExistsError, file_access.FileConflictError)):
            transaction.write("wrong", expected=version)
    assert target.read_text(encoding="utf-8") == "other creator"
    assert list(tmp_path.iterdir()) == [target]


@pytest.mark.parametrize("kind", ["edit", "write"])
def test_partial_staging_failure_leaves_original_complete(tmp_path, monkeypatch, kind):
    target = tmp_path / "code.py"
    target.write_text("deny", encoding="utf-8")
    original = read_snapshot(target)

    def fail(handle, data):
        handle.write(data[:2])
        handle.flush()
        raise OSError("staging disk failure")

    monkeypatch.setattr(file_access, "_write_bytes", fail)
    assert update(target, kind, "allow").is_error
    assert read_snapshot(target) == original
    assert list(tmp_path.iterdir()) == [target]


def test_metadata_copy_failure_leaves_original_complete(tmp_path, monkeypatch):
    target = tmp_path / "code.py"
    target.write_text("deny", encoding="utf-8")
    original = read_snapshot(target)

    def fail(*args):
        raise PermissionError("metadata cannot be preserved")

    monkeypatch.setattr(file_access, "_copy_metadata", fail)
    assert update(target, "write", "allow").is_error
    assert read_snapshot(target) == original
    assert list(tmp_path.iterdir()) == [target]


@pytest.mark.parametrize("late_link", [False, True])
def test_single_file_mount_rejects_hardlink_before_writing(tmp_path, late_link):
    target = tmp_path / "plan.md"
    target.write_text("deny", encoding="utf-8")
    alias = tmp_path / "alias.md"
    if not late_link:
        os.link(target, alias)
    with locked_file(target, exclusive=True, preserve_identity=True) as transaction:
        version = transaction.snapshot().version
        if late_link:
            os.link(target, alias)
        with pytest.raises(file_access.FileConflictError, match="hard-linked"):
            transaction.write("allow", expected=version)
    assert target.read_bytes() == alias.read_bytes() == b"deny"


@pytest.mark.skipif(os.name != "nt", reason="native Windows DACL")
def test_windows_replacement_preserves_protected_access_list(tmp_path):
    import ctypes
    from ctypes import wintypes
    import subprocess

    target = tmp_path / "code.py"
    target.write_text("deny", encoding="utf-8")
    subprocess.run(["icacls", str(target), "/inheritance:d"], check=True, capture_output=True)
    security = getattr(ctypes, "WinDLL")("advapi32", use_last_error=True)
    function = security.GetFileSecurityW
    function.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, ctypes.c_void_p,
                         wintypes.DWORD, ctypes.POINTER(wintypes.DWORD)]
    function.restype = wintypes.BOOL
    get_dacl = security.GetSecurityDescriptorDacl
    get_dacl.argtypes = [ctypes.c_void_p, ctypes.POINTER(wintypes.BOOL),
                        ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(wintypes.BOOL)]
    get_dacl.restype = wintypes.BOOL

    def descriptor():
        needed = wintypes.DWORD()
        function(str(target), 4, None, 0, ctypes.byref(needed))
        buffer = ctypes.create_string_buffer(needed.value)
        assert function(str(target), 4, buffer, needed.value, ctypes.byref(needed))
        # AUTO_INHERITED bookkeeping can differ; compare the actual access
        # entries and the flag preventing inheritance from widening access.
        assert int.from_bytes(buffer.raw[2:4], "little") & 0x1000
        present, defaulted = wintypes.BOOL(), wintypes.BOOL()
        acl = ctypes.c_void_p()
        assert get_dacl(buffer, ctypes.byref(present), ctypes.byref(acl), ctypes.byref(defaulted))
        assert present.value and acl.value is not None
        size = ctypes.c_ushort.from_address(acl.value + 2).value
        return ctypes.string_at(acl.value, size)

    before = descriptor()
    assert not update(target, "edit", "allow").is_error
    assert target.read_text(encoding="utf-8") == "allow"
    assert descriptor() == before


@pytest.mark.skipif(os.name == "nt", reason="POSIX modes")
def test_replacement_preserves_executable_and_private_mode(tmp_path):
    target = tmp_path / "script.sh"
    target.write_text("deny", encoding="utf-8")
    target.chmod(0o750)
    assert not update(target, "edit", "allow").is_error
    assert stat.S_IMODE(target.stat().st_mode) == 0o750


@pytest.mark.skipif(os.name == "nt", reason="POSIX extended attributes")
def test_replacement_preserves_extended_attributes(tmp_path):
    target = tmp_path / "code.py"
    target.write_text("deny", encoding="utf-8")
    os.setxattr(target, "user.birdcode-test", b"kept")
    assert not update(target, "write", "allow").is_error
    assert os.getxattr(target, "user.birdcode-test") == b"kept"


@pytest.mark.asyncio
@pytest.mark.skipif(os.name == "nt", reason="real Bubblewrap requires Linux")
async def test_real_worker_cannot_modify_rules_through_existing_hardlink(tmp_path):
    from birdcode.file_worker import FileWorkerClient
    from birdcode.permissions import DangerousCommandDetector, PathSandbox, PermissionChecker, PermissionMode, RuleEngine
    from birdcode.sandbox import SandboxConfig, SandboxManager
    from birdcode.tools.base import ToolExecutionContext

    config = tmp_path / ".birdcode" / "permissions.local.yaml"
    config.parent.mkdir()
    original = "- rule: Bash(*)\n  effect: deny\n"
    config.write_text(original, encoding="utf-8")
    alias = tmp_path / "notes.txt"
    os.link(config, alias)
    manager = SandboxManager(tmp_path, SandboxConfig(enabled=True, required=True))
    manager.initialize()
    worker = FileWorkerClient(manager.backend)
    try:
        checker = PermissionChecker(DangerousCommandDetector(), PathSandbox(str(tmp_path)),
            RuleEngine(local_rules_path=config), mode=PermissionMode.ACCEPT_EDITS, sandbox_manager=manager)
        decision = checker.check(EditFile(), {"file_path": str(alias), "old_string": "deny", "new_string": "allow"})
        assert decision.effect == "allow"
        context = ToolExecutionContext(working_directory=str(tmp_path), sandbox_policy=manager.policy_for("acceptEdits"), execution_scope_id="main")
        await worker.create_scope(context, scope_id="main")
        read = await worker.execute("ReadFile", {"file_path": str(alias)}, context)
        assert not read.is_error, read.output
        result = await worker.execute("EditFile", {"file_path": str(alias), "old_string": "deny", "new_string": "allow"}, context)
        assert not result.is_error, result.output
        assert config.read_text(encoding="utf-8") == original
        assert "effect: allow" in alias.read_text(encoding="utf-8")
        assert RuleEngine(local_rules_path=config).evaluate("Bash", "anything") == "deny"
    finally:
        await worker.close()
        manager.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["plan", "hook"])
@pytest.mark.skipif(os.name == "nt", reason="real Bubblewrap requires Linux")
async def test_real_worker_single_file_mount_cannot_write_a_hardlink(tmp_path, kind):
    from birdcode.file_worker import FileWorkerClient
    from birdcode.permissions import DangerousCommandDetector, PathSandbox, PermissionChecker, PermissionMode, RuleEngine
    from birdcode.sandbox import SandboxConfig, SandboxManager

    config = tmp_path / ".birdcode" / "permissions.local.yaml"
    config.parent.mkdir()
    config.write_text("deny", encoding="utf-8")
    target = config.parent / ("plans/plan.md" if kind == "plan" else "hooks/hooks.yaml")
    target.parent.mkdir()
    os.link(config, target)
    manager = SandboxManager(tmp_path, SandboxConfig(enabled=True, required=True))
    manager.initialize()
    worker = FileWorkerClient(manager.backend)
    try:
        checker = PermissionChecker(DangerousCommandDetector(), PathSandbox(str(tmp_path)),
            RuleEngine(), mode=PermissionMode.PLAN if kind == "plan" else PermissionMode.DEFAULT,
            sandbox_manager=manager)
        if kind == "plan":
            checker.plan_file_path = str(target)
        decision = checker.check(WriteFile(), {"file_path": str(target), "content": "allow"})
        assert decision.effect == ("allow" if kind == "plan" else "ask")
        assert decision.execution_context is not None
        context = replace(decision.execution_context, execution_scope_id="main")
        await worker.create_scope(context, scope_id="main")
        assert not (await worker.execute("ReadFile", {"file_path": str(target)}, context)).is_error
        result = await worker.execute("WriteFile", {"file_path": str(target), "content": "allow"}, context)
        assert result.is_error and "hard-linked" in result.output
        assert target.read_bytes() == config.read_bytes() == b"deny"
    finally:
        await worker.close()
        manager.close()
