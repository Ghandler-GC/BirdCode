from __future__ import annotations

import logging
import os
import platform
import shutil
import subprocess
import sys
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from birdcode.permissions.protected import is_exact_project_hook_config_path
from birdcode.sandbox.policy import SandboxMode, SandboxPolicy

_SYSTEM_RUNTIME_PATHS = (
    Path("/usr"),
    Path("/bin"),
    Path("/sbin"),
    Path("/lib"),
    Path("/lib64"),
    Path("/etc/ld.so.cache"),
    Path("/etc/passwd"),
    Path("/etc/group"),
    Path("/etc/nsswitch.conf"),
    Path("/etc/alternatives"),
    Path("/etc/localtime"),
    Path("/etc/ssl/certs"),
)


# Per-user data directories that hold more than a Python installation.
_SHARED_HOME_DIRECTORIES = (".local", ".config")
_MAX_LINK_HOPS = 40

log = logging.getLogger(__name__)


_SELF_TEST_SCRIPT = "test -c /dev/null && : >/dev/null"

_WEAKER_NESTED_PROC_HINT = (
    "set sandbox.weaker_nested_proc: true in ~/.birdcode/config.yaml to reuse the "
    "existing /proc read-only instead; sandboxed commands can then see other "
    "processes and their command lines"
)

_WEAKER_NESTED_PROC_WARNING = (
    "bubblewrap is reusing the existing /proc read-only (sandbox.weaker_nested_proc): "
    "sandboxed commands can see other processes and their command lines"
)


@dataclass(frozen=True)
class BackendAvailability:
    available: bool
    reason: str = ""
    warning: str = ""


class SandboxBackend(ABC):
    name = "unknown"
    enforced = True

    @abstractmethod
    def probe(self) -> BackendAvailability: ...

    @abstractmethod
    def build_command(
        self,
        argv: Sequence[str],
        *,
        policy: SandboxPolicy,
        cwd: str | Path,
    ) -> tuple[str, ...]: ...

    def build_detached_command(
        self,
        argv: Sequence[str],
        *,
        policy: SandboxPolicy,
        cwd: str | Path,
    ) -> tuple[str, ...]:
        return self.build_command(argv, policy=policy, cwd=cwd)


class UnsandboxedBackend(SandboxBackend):
    name = "unsandboxed"
    enforced = False

    def __init__(self, reason: str = "sandbox disabled") -> None:
        self.reason = reason

    def probe(self) -> BackendAvailability:
        return BackendAvailability(True, self.reason)

    def build_command(
        self,
        argv: Sequence[str],
        *,
        policy: SandboxPolicy,
        cwd: str | Path,
    ) -> tuple[str, ...]:
        del policy, cwd
        return tuple(argv)


class InheritedSandboxBackend(SandboxBackend):
    """Retired controller boundary; tools need their own real isolation."""

    name = "inherited"
    enforced = False

    def probe(self) -> BackendAvailability:
        return BackendAvailability(False, "inherited controller sandbox cannot isolate tools")

    def build_command(
        self,
        argv: Sequence[str],
        *,
        policy: SandboxPolicy,
        cwd: str | Path,
    ) -> tuple[str, ...]:
        del argv, policy, cwd
        raise RuntimeError("inherited controller sandbox cannot isolate tools")


class UnavailableBackend(SandboxBackend):
    enforced = False

    def __init__(self, name: str, reason: str) -> None:
        self.name = name
        self.reason = reason

    def probe(self) -> BackendAvailability:
        return BackendAvailability(False, self.reason)

    def build_command(
        self,
        argv: Sequence[str],
        *,
        policy: SandboxPolicy,
        cwd: str | Path,
    ) -> tuple[str, ...]:
        del argv, policy, cwd
        raise RuntimeError(self.reason)


class BubblewrapBackend(SandboxBackend):
    name = "bubblewrap"

    def __init__(
        self,
        executable: str | None = None,
        *,
        weaker_nested_proc: bool = False,
    ) -> None:
        self.executable = executable or shutil.which("bwrap") or ""
        self.weaker_nested_proc = weaker_nested_proc
        # Only a probe that saw the fresh mount fail, with the user opt-in,
        # may switch commands to the shared /proc.
        self._mount_fresh_proc = True

    def probe(self) -> BackendAvailability:
        if platform.system() != "Linux":
            return BackendAvailability(False, "bubblewrap requires Linux or WSL2")
        if not self.executable:
            return BackendAvailability(False, "bubblewrap executable was not found")
        self._mount_fresh_proc = True
        ok, detail = self._self_test(fresh_proc=True)
        if ok:
            return BackendAvailability(True, self.executable)
        if not _is_proc_mount_failure(detail):
            return BackendAvailability(False, f"bubblewrap self-test failed: {detail}")
        if not self.weaker_nested_proc:
            return BackendAvailability(
                False,
                "bubblewrap self-test failed: cannot mount a fresh /proc, which is "
                f"common in unprivileged containers ({detail}); "
                f"{_WEAKER_NESTED_PROC_HINT}",
            )
        ok, shared_detail = self._self_test(fresh_proc=False)
        if not ok:
            return BackendAvailability(
                False,
                "bubblewrap self-test failed: cannot mount a fresh /proc "
                f"({detail}), and reusing the existing /proc also failed "
                f"({shared_detail})",
            )
        self._mount_fresh_proc = False
        return BackendAvailability(
            True, self.executable, warning=_WEAKER_NESTED_PROC_WARNING
        )

    def _self_test(self, *, fresh_proc: bool) -> tuple[bool, str]:
        """Start the same namespaces and /proc as real commands, then exit."""
        argv = (
            self.executable,
            *_namespace_args(unshare_net=True),
            "--ro-bind", "/", "/",
            *_proc_args(fresh=fresh_proc),
            "--dev", "/dev",
            "--",
            "/bin/sh", "-c", _SELF_TEST_SCRIPT,
        )
        try:
            completed = subprocess.run(argv, capture_output=True, timeout=5, check=False)
        except (OSError, subprocess.SubprocessError) as e:
            return False, str(e)
        if completed.returncode != 0:
            detail = completed.stderr.decode(errors="replace").strip()
            return False, detail or str(completed.returncode)
        return True, ""

    def build_command(
        self,
        argv: Sequence[str],
        *,
        policy: SandboxPolicy,
        cwd: str | Path,
    ) -> tuple[str, ...]:
        if policy.mode is SandboxMode.FULL_ACCESS:
            return tuple(argv)
        if not self.executable:
            raise RuntimeError("bubblewrap executable was not found")

        command: list[str] = [
            self.executable,
            *_namespace_args(unshare_net=not policy.network_access),
        ]

        additional_writable_paths = _validate_additional_writable_paths(policy)

        # 从空文件系统开始，只暴露运行时和本次任务明确需要的路径。
        runtime_paths = _runtime_paths()
        for path in runtime_paths:
            value = str(path)
            command.extend(("--ro-bind", value, value))
        # Recreate the symlinks from sys.executable to the real interpreter
        # that no runtime mount already shows, so the sandboxed Python starts
        # and resolves the same prefix as on the host.
        for link, target in _interpreter_links(runtime_paths):
            command.extend(("--symlink", target, str(link)))
        command.extend(_proc_args(fresh=self._mount_fresh_proc))
        command.extend(("--dev", "/dev"))
        command.extend(("--tmpfs", "/tmp"))

        for root in (*policy.workspace_roots, *policy.git_readable_paths):
            if root.exists():
                value = str(root)
                command.extend(("--ro-bind", value, value))
        for root in policy.writable_roots:
            if root.exists():
                value = str(root)
                command.extend(("--bind", value, value))

        visible_roots = (
            *policy.workspace_roots,
            *policy.git_readable_paths,
            *policy.writable_roots,
        )

        # workspace 变为可写后，再把 Agent 自身策略覆盖回只读。
        for path in policy.protected_paths:
            if path.exists() and _is_inside_any(path, visible_roots):
                value = str(path)
                command.extend(("--ro-bind", value, value))

        # Protect not-yet-created control trees too.  Fold descendants into
        # their already protected ancestor so a readonly parent is not
        # followed by an attempt to create a child below that mount.
        for path in _fold_protected_directories(policy.protected_directories):
            if not _is_inside_any(path, visible_roots):
                continue
            value = str(path)
            if path.exists():
                command.extend(("--ro-bind", value, value))
                continue
            command.extend(("--tmpfs", value, "--remount-ro", value))

        # Plan and other narrowly authorized writes must be rebound after all
        # broad and exact protections, otherwise a protected parent wins.
        for path in additional_writable_paths:
            if not path.exists():
                continue
            value = str(path)
            command.extend(("--bind", value, value))

        # An independent service's dedicated temp may be below a readonly
        # user control tree. Reopen only that authorized directory, preserving
        # the readonly ancestor and all credential/control-file protections.
        if policy.session_tmp.exists() and any(
            policy.session_tmp.is_relative_to(path) for path in policy.protected_directories
        ):
            value = str(policy.session_tmp)
            command.extend(("--bind", value, value))

        # 对工作区内部的敏感资源继续显式遮蔽。
        for path in policy.deny_read:
            if not path.exists() or not _is_inside_any(path, visible_roots):
                continue
            value = str(path)
            if path.is_dir():
                command.extend(("--tmpfs", value))
            else:
                command.extend(("--ro-bind", "/dev/null", value))

        # Hide the entire persistent runtime parent, including services created
        # later, then expose only this task's already-authorized dedicated temp.
        # Reapply denies inside that temp so the exception cannot expose a
        # specifically denied file. An exact deny of the temp itself still wins.
        hidden_ancestors = [
            path for path in policy.deny_read
            if path.is_dir() and path != policy.session_tmp
            and policy.session_tmp.is_relative_to(path)
            and _is_inside_any(path, visible_roots)
        ]
        if hidden_ancestors and policy.session_tmp not in policy.deny_read:
            value = str(policy.session_tmp)
            command.extend(("--bind", value, value))
            for path in hidden_ancestors:
                command.extend(("--remount-ro", str(path)))
            for path in policy.deny_read:
                if not path.exists() or not path.is_relative_to(policy.session_tmp):
                    continue
                value = str(path)
                if path.is_dir():
                    command.extend(("--tmpfs", value))
                else:
                    command.extend(("--ro-bind", "/dev/null", value))

        # Mount-point scaffolding must not become a writable shadow filesystem.
        command.extend(("--remount-ro", "/tmp", "--remount-ro", "/"))
        command.extend(("--chdir", str(Path(cwd).resolve(strict=False)), "--"))
        command.extend(str(part) for part in argv)
        return tuple(command)

    def build_detached_command(
        self,
        argv: Sequence[str],
        *,
        policy: SandboxPolicy,
        cwd: str | Path,
    ) -> tuple[str, ...]:
        command = list(self.build_command(argv, policy=policy, cwd=cwd))
        with_parent = command.index("--die-with-parent") if "--die-with-parent" in command else -1
        if with_parent >= 0:
            command.pop(with_parent)
        return tuple(command)


def _namespace_args(*, unshare_net: bool) -> tuple[str, ...]:
    """Namespace flags shared by the self-test and every real command."""
    args = (
        "--die-with-parent",
        "--new-session",
        # Request the user namespace explicitly: bubblewrap skips its automatic
        # one for uid 0, and root in an unprivileged container lacks the
        # CAP_SYS_ADMIN needed to create the other namespaces without it.
        # It also keeps outside processes' /proc/<pid>/root, environ and fd
        # behind the kernel's cross-namespace ptrace check.
        "--unshare-user",
        "--unshare-pid",
        "--unshare-uts",
        "--unshare-ipc",
        "--unshare-cgroup-try",
    )
    return (*args, "--unshare-net") if unshare_net else args


def _proc_args(*, fresh: bool) -> tuple[str, ...]:
    if fresh:
        return ("--proc", "/proc")
    # Recursive read-only bind keeps the container runtime's /proc masks.
    return ("--ro-bind", "/proc", "/proc")


def _is_proc_mount_failure(detail: str) -> bool:
    return "Can't mount proc" in detail


def _runtime_paths() -> tuple[Path, ...]:
    """Return host runtime roots that are required to start sandboxed commands.

    Besides the system directories this is the running Python: its virtual
    environment (``sys.prefix``) and the real installation behind it
    (``sys.base_prefix``), which uv, pyenv and conda place outside /usr. An
    installation that would expose the home directory is left out; the
    sandboxed Python then fails to start instead of seeing the whole home.
    """
    package_root = Path(__file__).resolve().parents[1]
    interpreter_roots = [
        root
        for root in (Path(sys.prefix), Path(os.path.realpath(sys.base_prefix)))
        if _may_mount_interpreter_root(root)
    ]
    candidates = (*_SYSTEM_RUNTIME_PATHS, *interpreter_roots, package_root)
    selected: list[Path] = []
    for path in candidates:
        if not path.exists() or path in selected:
            continue
        selected.append(path)
    return tuple(selected)


def _may_mount_interpreter_root(root: Path) -> bool:
    resolved = Path(os.path.realpath(root))
    if resolved == Path(resolved.anchor):
        reason = "it is the filesystem root"
    else:
        try:
            home = Path(os.path.realpath(Path.home()))
        except (RuntimeError, KeyError):
            return True
        if home == resolved or home.is_relative_to(resolved):
            reason = "it contains the home directory"
        elif any(resolved == home / name for name in _SHARED_HOME_DIRECTORIES):
            reason = "it holds other per-user data"
        else:
            return True
    log.warning(
        "Not mounting the Python installation %s into the sandbox: %s; "
        "sandboxed Python processes cannot start",
        root,
        reason,
    )
    return False


def _interpreter_links(mounted: Sequence[Path]) -> tuple[tuple[Path, str], ...]:
    """Symlinks between ``sys.executable`` and the real interpreter.

    Each hop is followed one symlinked path component at a time. Links inside
    a mounted root are already visible there and are skipped; the others are
    returned as ``(link, target)`` with the target exactly as on the host.
    """
    links: list[tuple[Path, str]] = []
    path = Path(os.path.abspath(sys.executable))
    for _ in range(_MAX_LINK_HOPS):
        hop = _first_symlink(path)
        if hop is None:
            break
        link, rest = hop
        target = os.readlink(link)
        if not any(link == root or link.is_relative_to(root) for root in mounted):
            links.append((link, target))
        path = Path(os.path.normpath(os.path.join(link.parent, target, *rest)))
    return tuple(links)


def _first_symlink(path: Path) -> tuple[Path, tuple[str, ...]] | None:
    """The first symlinked component of ``path`` and the parts after it."""
    current = Path(path.anchor)
    parts = path.parts[1:]
    for index, part in enumerate(parts):
        current = current / part
        if current.is_symlink():
            return current, parts[index + 1:]
    return None


def _is_inside_any(path: Path, roots: Sequence[Path]) -> bool:
    resolved = path.resolve(strict=False)
    return any(
        resolved == root.resolve(strict=False)
        or resolved.is_relative_to(root.resolve(strict=False))
        for root in roots
    )


def _fold_protected_directories(
    paths: Sequence[Path],
) -> tuple[Path, ...]:
    """Keep only the shortest protected directory for each subtree."""

    ordered = sorted(
        {Path(path).resolve(strict=False) for path in paths},
        key=lambda path: (len(path.parts), str(path)),
    )
    folded: list[Path] = []
    for path in ordered:
        if any(path == parent or path.is_relative_to(parent) for parent in folded):
            continue
        folded.append(path)
    return tuple(folded)


def _validate_additional_writable_paths(
    policy: SandboxPolicy,
) -> tuple[Path, ...]:
    """Reject bind paths that could shadow or enter strict protections."""

    protected_paths = tuple(
        Path(path).expanduser().resolve(strict=False)
        for path in policy.protected_paths
    )
    protected_directories = tuple(
        Path(path).expanduser().resolve(strict=False)
        for path in policy.protected_directories
    )
    additional: list[Path] = []
    for raw_path in policy.additional_writable_paths:
        path = Path(raw_path).expanduser().resolve(strict=False)
        for protected in protected_paths:
            if _is_same_or_descendant(path, protected) or _is_same_or_descendant(
                protected, path
            ):
                if (
                    _is_same_or_descendant(path, protected)
                    and path != protected
                    and path.parent == protected
                    and any(
                        is_exact_project_hook_config_path(root, path)
                        for root in policy.workspace_roots
                    )
                ):
                    continue
                raise ValueError(
                    f"additional writable path conflicts with protected path: {path}"
                )
        for protected in protected_directories:
            if path == protected or _is_same_or_descendant(protected, path):
                raise ValueError(
                    "additional writable path conflicts with protected directory: "
                    f"{path}"
                )
        additional.append(path)
    return tuple(additional)


def _is_same_or_descendant(path: Path, parent: Path) -> bool:
    return path == parent or path.is_relative_to(parent)


def select_backend(*, weaker_nested_proc: bool = False) -> SandboxBackend:
    system = platform.system()
    if system == "Linux":
        return BubblewrapBackend(weaker_nested_proc=weaker_nested_proc)
    if system == "Windows":
        return UnavailableBackend(
            "windows",
            "native Windows restricted-token/ACL sandbox is not implemented",
        )
    if system == "Darwin":
        return UnavailableBackend(
            "macos",
            "macOS Seatbelt sandbox backend is not implemented",
        )
    return UnavailableBackend(system.lower() or "unknown", "unsupported platform")
