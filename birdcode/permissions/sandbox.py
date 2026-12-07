from __future__ import annotations

import os
import re
from pathlib import Path


class PathAccessPolicy:
    def __init__(
        self,
        project_root: str,
        extra_allowed: list[str] | None = None,
    ) -> None:
        root = Path(project_root).resolve()
        self._allowed_roots: list[Path] = [root]
        if extra_allowed:
            for p in extra_allowed:
                self._allowed_roots.append(Path(p).resolve())

    @property
    def project_root(self) -> Path:
        return self._allowed_roots[0]

    def _absolute_path(self, path: str, dialect: str | None = None) -> Path:
        if os.name == "nt" and dialect == "bash":
            match = re.match(r"^/([A-Za-z])(?:/(.*))?$", path)
            if match:
                suffix = match.group(2) or ""
                path = f"{match.group(1)}:/{suffix}"
        candidate = Path(path).expanduser()
        if not candidate.is_absolute():
            candidate = self.project_root / candidate
        return candidate.absolute()

    def check(self, path: str, dialect: str | None = None) -> tuple[bool, str]:
        abs_path = self._absolute_path(path, dialect)

        try:
            real_path = abs_path.resolve(strict=False)
        except (OSError, RuntimeError):
            return False, f"无法解析路径: {path}"

        for root in self._allowed_roots:
            try:
                real_path.relative_to(root)
                return True, ""
            except ValueError:
                continue

        return False, f"路径 {path} 超出沙箱范围"

    def is_sensitive(self, path: str, dialect: str | None = None) -> bool:
        p = self._absolute_path(path, dialect)
        if self._is_sensitive_path(p):
            return True
        try:
            resolved = p.resolve(strict=False)
        except (OSError, RuntimeError):
            return True
        return self._is_sensitive_path(resolved)

    @staticmethod
    def _is_sensitive_path(p: Path) -> bool:
        names = {part.lower() for part in p.parts}
        basename = p.name.lower()
        if basename == ".env" or basename.startswith(".env."):
            return True
        if basename in {"id_rsa", "id_ed25519", ".npmrc", ".pypirc", "credentials"}:
            return True
        if p.suffix.lower() in {".key", ".pem", ".p12", ".pfx"}:
            return True
        return bool(names & {".ssh", ".aws", ".kube", ".gnupg"})


# 向后兼容已有插件与配置；新代码应使用能准确表达职责的名称。
PathSandbox = PathAccessPolicy
