"""Persist explicit trust for project-controlled executable configuration."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from birdcode.locking import state_file_lock
from birdcode.path_security import (
    absolute_path,
    ensure_no_link_components,
    is_link_like,
    secure_atomic_write_text,
    secure_read_bytes,
    secure_read_text,
)


class UntrustedProjectError(RuntimeError):
    """Raised before project-controlled configuration is interpreted."""


@dataclass(frozen=True)
class ProjectTrustRecord:
    manifest_hash: str
    files: dict[str, str]
    has_file_baseline: bool = False


_TRUST_SURFACES = (
    ".birdcode/config.yaml",
    ".birdcode/config.local.yaml",
    ".birdcode/rules.yaml",
    ".birdcode/rules.local.yaml",
    ".birdcode/permissions.yaml",
    ".birdcode/permissions.local.yaml",
    ".birdcode/mcp.yaml",
    ".birdcode/mcp.local.yaml",
)
_TRUST_GLOBS = (
    ".birdcode/rules/*.rules",
)


def _is_permission_rule_surface(name: str) -> bool:
    """Surfaces whose content grants permissions; any change revokes trust.

    MCP files can auto-allow tools or relax a server's approval policy, which
    is as powerful as a permission rule.  config.yaml no longer carries MCP
    settings, so its other changes keep the existing trust decision.
    """
    return name in {
        ".birdcode/rules.yaml", ".birdcode/rules.local.yaml",
        ".birdcode/permissions.yaml", ".birdcode/permissions.local.yaml",
        ".birdcode/mcp.yaml", ".birdcode/mcp.local.yaml",
    } or (name.startswith(".birdcode/rules/") and name.endswith(".rules"))


def _canonical_project(project_root: str | Path) -> Path:
    return Path(project_root).expanduser().resolve(strict=True)


def _trust_files(root: Path) -> list[Path]:
    candidates = {root / relative for relative in _TRUST_SURFACES}
    if root == Path.home().expanduser().resolve():
        candidates.difference_update(
            {root / ".birdcode" / "config.yaml", root / ".birdcode" / "mcp.yaml"}
        )
    for pattern in _TRUST_GLOBS:
        candidates.update(root.glob(pattern))
    trusted: list[Path] = []
    for path in candidates:
        try:
            ensure_no_link_components(path, root=root, allow_missing=False)
            if not is_link_like(path) and path.is_file():
                trusted.append(path)
        except OSError:
            continue
    return sorted(trusted, key=str)


def project_requires_trust(project_root: str | Path) -> bool:
    return bool(_trust_files(_canonical_project(project_root)))


def project_trust_inventory(project_root: str | Path) -> dict[str, str]:
    """Return a content hash for every project-controlled trust surface."""
    root = _canonical_project(project_root)
    inventory: dict[str, str] = {}
    for path in _trust_files(root):
        relative = path.relative_to(root).as_posix()
        inventory[relative] = hashlib.sha256(
            secure_read_bytes(path, root=root)
        ).hexdigest()
    return inventory


def project_trust_manifest(project_root: str | Path) -> str:
    """Hash every project surface that can alter execution or authorization."""
    root = _canonical_project(project_root)

    digest = hashlib.sha256()
    for path in _trust_files(root):
        relative = path.relative_to(root).as_posix().encode("utf-8")
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        data = secure_read_bytes(path, root=root)
        digest.update(len(data).to_bytes(8, "big"))
        digest.update(data)
    return digest.hexdigest()


class ProjectTrustStore:
    """User-owned trust database kept outside the project repository."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = absolute_path(
            path or (Path.home() / ".birdcode" / "trusted-projects.json")
        )
        self._root = absolute_path(Path.home() if path is None else self.path.parent)

    def _load(self) -> dict[str, ProjectTrustRecord]:
        try:
            raw = json.loads(secure_read_text(self.path, root=self._root))
        except (OSError, json.JSONDecodeError):
            return {}
        projects = raw.get("projects", {}) if isinstance(raw, dict) else {}
        if not isinstance(projects, dict):
            return {}
        records: dict[str, ProjectTrustRecord] = {}
        for key, value in projects.items():
            if not isinstance(key, str):
                continue
            if isinstance(value, str):
                # Read the original format so existing trust records remain
                # usable after the format upgrade; they have no file baseline
                # available for per-file drift diagnostics.
                records[key] = ProjectTrustRecord(value, {}, has_file_baseline=False)
                continue
            if not isinstance(value, dict):
                continue
            manifest_hash = value.get("manifest_hash")
            files = value.get("files", {})
            if not isinstance(manifest_hash, str) or not isinstance(files, dict):
                continue
            normalized_files = {
                str(path): str(file_hash)
                for path, file_hash in files.items()
                if isinstance(path, str) and isinstance(file_hash, str)
            }
            records[key] = ProjectTrustRecord(
                manifest_hash, normalized_files, has_file_baseline=True
            )
        return records

    def _record(self, project_root: str | Path) -> ProjectTrustRecord | None:
        root = _canonical_project(project_root)
        return self._load().get(os.path.normcase(str(root)))

    def is_trusted(self, project_root: str | Path) -> bool:
        root = _canonical_project(project_root)
        record = self._load().get(os.path.normcase(str(root)))
        if record is None:
            return False
        current_rules = {
            name: value for name, value in project_trust_inventory(root).items()
            if _is_permission_rule_surface(name)
        }
        previous_rules = {
            name: value for name, value in record.files.items()
            if _is_permission_rule_surface(name)
        }
        # Config identity trust is retained. Permission rules and MCP files
        # require approval for their actual contents, including after a
        # full-access session.
        return current_rules == previous_rules

    def changes(self, project_root: str | Path) -> list[str]:
        """Describe trust-surface changes since the project was approved."""
        root = _canonical_project(project_root)
        current = project_trust_inventory(root)
        record = self._record(root)
        if record is None:
            return sorted(current)
        if not record.has_file_baseline:
            return ["baseline unavailable: legacy trust record has no file snapshot"]

        added = sorted(set(current) - set(record.files))
        modified = sorted(
            path
            for path in set(current) & set(record.files)
            if current[path] != record.files[path]
        )
        removed = sorted(set(record.files) - set(current))
        return (
            [f"added: {path}" for path in added]
            + [f"modified: {path}" for path in modified]
            + [f"removed: {path}" for path in removed]
        )

    def trust(self, project_root: str | Path) -> None:
        root = _canonical_project(project_root)
        record = ProjectTrustRecord(
            project_trust_manifest(root),
            project_trust_inventory(root),
            has_file_baseline=True,
        )
        with state_file_lock(self.path):
            projects = self._load()
            projects[os.path.normcase(str(root))] = record
            payload = json.dumps(
                {
                    "version": 2,
                    "projects": {
                        path: {
                            "manifest_hash": record.manifest_hash,
                            "files": record.files,
                        }
                        for path, record in projects.items()
                    },
                },
                indent=2,
                sort_keys=True,
            )
            secure_atomic_write_text(self.path, payload, root=self._root)


def ensure_project_trusted(
    project_root: str | Path,
    *,
    store: ProjectTrustStore | None = None,
    input_fn: Callable[[str], str] | None = None,
    output_fn: Callable[[str], object] | None = None,
) -> bool:
    """Prompt before project-controlled configuration is interpreted.

    Returns whether a new trust decision was recorded. EOF and any answer other
    than an explicit yes are treated as denial.
    """
    root = _canonical_project(project_root)
    active_store = store or ProjectTrustStore()
    if not project_requires_trust(root) or active_store.is_trusted(root):
        return False

    write = output_fn or print
    changes = active_store.changes(root)
    write("检测到项目中以下配置或规则文件需要信任：")
    for change in changes:
        write(f"- {change}")
    write("这些文件可能影响工具权限或命令执行。")

    read = input_fn or input
    try:
        answer = read("是否信任当前项目？[y/N]: ")
    except (EOFError, KeyboardInterrupt):
        answer = ""
    if answer.strip().lower() not in {"y", "yes", "是", "确认"}:
        raise UntrustedProjectError("Project trust was not granted.")

    active_store.trust(root)
    return True
