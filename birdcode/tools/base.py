from __future__ import annotations

import hashlib
import json
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Generic, Literal, TypeVar

from pydantic import BaseModel

if TYPE_CHECKING:
    from birdcode.runtime.tool_journal import RecoveredResult
    from birdcode.sandbox import SandboxPolicy

SKIP_DIRS = {".git", ".venv", "node_modules", "__pycache__", ".tox", ".mypy_cache"}

MAX_OUTPUT_CHARS = 10000

ToolCategory = Literal["read", "write", "command"]
ActivityCallback = Callable[[str], Awaitable[None] | None]
ParamsT = TypeVar("ParamsT", bound=BaseModel)


FileIdentity = tuple[int | None, int | None]


@dataclass(frozen=True)
class FileIdentityChange:
    """A file tool replaced or created ``path`` itself.

    BirdCode writes by publishing a new file, which gives the path a new
    (device, inode). ``before`` is the identity the tool opened, or
    ``(None, None)`` when it created the file; ``after`` is the identity the
    write verified after publishing.
    """

    path: str
    before: FileIdentity
    after: tuple[int, int]


@dataclass
class ToolResult:
    output: str
    is_error: bool = False
    # Process exit code of a command tool; None for tools that run no process.
    exit_code: int | None = None
    # "unknown" when the tool cannot tell whether it finished (a command that
    # timed out and was killed); None means is_error says it all.
    outcome: str | None = None
    # Files whose identity this call changed by writing them itself.
    identity_changes: tuple[FileIdentityChange, ...] = ()


@dataclass(frozen=True)
class ToolExecutionContext:
    """权限检查完成后传给工具的不可变执行快照。"""

    environment: tuple[tuple[str, str], ...] = ()
    working_directory: str = ""
    sandbox_policy: SandboxPolicy | None = None
    execution_scope_id: str | None = None
    activity_callback: ActivityCallback | None = None
    authorized_paths: tuple[tuple[str, str, int | None, int | None], ...] = ()

    @classmethod
    def from_environment(
        cls,
        environment: Mapping[str, str],
        *,
        working_directory: str = "",
        sandbox_policy: SandboxPolicy | None = None,
        execution_scope_id: str | None = None,
        activity_callback: ActivityCallback | None = None,
    ) -> ToolExecutionContext:
        return cls(
            environment=tuple(environment.items()),
            working_directory=working_directory,
            sandbox_policy=sandbox_policy,
            execution_scope_id=execution_scope_id,
            activity_callback=activity_callback,
        )

    def environment_dict(self) -> dict[str, str]:
        return dict(self.environment)

    def requires_file_identity(self, path: Path) -> bool:
        """Exact writable file mounts cannot publish a replacement directory entry."""
        policy = self.sandbox_policy
        if policy is None or policy.mode.value == "full-access":
            return False
        candidate = path.resolve(strict=False)
        return any(candidate == root.resolve(strict=False) and root.is_file()
                   for root in policy.writable_roots)

    def resolve_path(self, path: str | Path) -> Path:
        for raw, resolved, device, inode in self.authorized_paths:
            if str(path) not in {raw, resolved}:
                continue
            candidate = Path(resolved)
            current = self._unbound_path(path)
            if current != candidate:
                raise PermissionError("Authorized file target changed; request new approval")
            observed = self._path_identity(candidate)
            if observed != (device, inode):
                raise PermissionError("Authorized file identity changed; request new approval")
            return candidate
        return self._unbound_path(path)

    def _unbound_path(self, path: str | Path) -> Path:
        candidate = Path(path).expanduser()
        if not candidate.is_absolute() and self.working_directory:
            candidate = Path(self.working_directory) / candidate
        return candidate.resolve(strict=False)

    @staticmethod
    def _path_identity(path: Path) -> tuple[int | None, int | None]:
        try:
            info = path.stat(follow_symlinks=False)
        except FileNotFoundError:
            return None, None
        return info.st_dev, info.st_ino

    def bind_paths(self, paths: list[str]) -> ToolExecutionContext:
        bindings = []
        for raw in paths:
            target = self._unbound_path(raw)
            device, inode = self._path_identity(target)
            bindings.append((raw, str(target), device, inode))
        return replace(self, authorized_paths=tuple(bindings))

    def authorized_identity(self, path: Path) -> tuple[int | None, int | None] | None:
        for _raw, resolved, device, inode in self.authorized_paths:
            if str(path) == resolved:
                return device, inode
        return None

    def after_own_writes(self, changes: list[FileIdentityChange]) -> ToolExecutionContext:
        """The bindings as they are once ``changes`` happened, in order.

        ``changes`` must be BirdCode's own writes made after this context was
        authorized. A binding follows a change only when it is exactly the
        identity that write replaced; anything else touching the file leaves
        the binding stale, so the recheck still refuses it.
        """
        if not changes or not self.authorized_paths:
            return self
        bindings = []
        for raw, resolved, device, inode in self.authorized_paths:
            identity: FileIdentity = (device, inode)
            for change in changes:
                if change.path == resolved and change.before == identity:
                    identity = change.after
            bindings.append((raw, resolved, *identity))
        return replace(self, authorized_paths=tuple(bindings))

    def with_path_bindings(self, data: object) -> ToolExecutionContext:
        if not isinstance(data, (list, tuple)):
            raise ValueError("invalid authorized path bindings")
        paths = []
        for row in data:
            if not isinstance(row, (list, tuple)) or len(row) != 4:
                raise ValueError("invalid authorized path binding")
            raw, resolved, device, inode = row
            if not isinstance(raw, str) or not isinstance(resolved, str) or not Path(resolved).is_absolute():
                raise ValueError("invalid authorized path spelling")
            if not ((device is None and inode is None) or
                    (type(device) is int and type(inode) is int)):
                raise ValueError("invalid authorized file identity")
            paths.append((raw, resolved, device, inode))
        return replace(self, authorized_paths=tuple(paths))

    @staticmethod
    def _canonical_boundary_paths(values: object) -> tuple[str, ...]:
        if values is None:
            return ()
        if isinstance(values, (str, Path)):
            values = (values,)
        try:
            return tuple(
                str(Path(value).expanduser().resolve(strict=False))
                for value in values  # type: ignore[union-attr]
            )
        except (TypeError, OSError, RuntimeError, ValueError):
            return ()

    @property
    def execution_boundary_key(self) -> str | None:
        """Return a host-derived key for the file-cache execution boundary.

        The per-run scope identifier is intentionally excluded: parent and
        forked agents in the same sandbox boundary may share read results.
        Conversely, callers without a working directory do not get a cache
        namespace that could accidentally be shared across boundaries.
        """
        if not self.working_directory:
            return None
        try:
            working_directory = str(
                Path(self.working_directory).expanduser().resolve(strict=False)
            )
        except (OSError, RuntimeError, ValueError):
            return None

        policy = self.sandbox_policy
        if policy is None:
            policy_payload: dict[str, object] | None = None
        else:
            mode = getattr(policy, "mode", None)
            policy_payload = {
                "workspace_roots": self._canonical_boundary_paths(
                    getattr(policy, "workspace_roots", ())
                ),
                "writable_roots": self._canonical_boundary_paths(
                    getattr(policy, "writable_roots", ())
                ),
                "session_tmp": self._canonical_boundary_paths(
                    getattr(policy, "session_tmp", None)
                ),
                "protected_paths": self._canonical_boundary_paths(
                    getattr(policy, "protected_paths", ())
                ),
                "protected_directories": self._canonical_boundary_paths(
                    getattr(policy, "protected_directories", ())
                ),
                "deny_read": self._canonical_boundary_paths(
                    getattr(policy, "deny_read", ())
                ),
                "git_readable_paths": self._canonical_boundary_paths(
                    getattr(policy, "git_readable_paths", ())
                ),
                "git_writable_paths": self._canonical_boundary_paths(
                    getattr(policy, "git_writable_paths", ())
                ),
                "git_maintenance_disabled": bool(
                    getattr(policy, "git_maintenance_disabled", False)
                ),
                "additional_writable_paths": self._canonical_boundary_paths(
                    getattr(policy, "additional_writable_paths", ())
                ),
                "network_access": bool(getattr(policy, "network_access", False)),
                "mode": getattr(mode, "value", mode),
            }

        payload = {
            "working_directory": working_directory,
            "sandbox_policy": policy_payload,
        }
        encoded = json.dumps(
            payload, sort_keys=True, separators=(",", ":"), default=str
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()


class Tool(ABC, Generic[ParamsT]):
    name: str
    description: str
    params_model: type[ParamsT]
    category: ToolCategory = "read"
    is_concurrency_safe: bool = False
    is_system_tool: bool = False
    should_defer: bool = False
    authorization_kind: str = "generic"

    @property
    def is_read_only(self) -> bool:
        return self.category == "read"


    def get_schema(self) -> dict[str, Any]:
        schema = self.params_model.model_json_schema()
        schema.pop("title", None)
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": schema,
        }

    @abstractmethod
    async def execute(self, params: ParamsT) -> ToolResult: ...

    async def execute_authorized(
        self,
        params: ParamsT,
        context: ToolExecutionContext | None = None,
    ) -> ToolResult:
        del context
        return await self.execute(params)

    async def recover_operation(
        self,
        idempotency_key: str,
        effect_ref: Mapping[str, Any] | None,
    ) -> RecoveredResult | None:
        """Ask the receiver what an interrupted call of this tool did.

        Called after a restart for a call whose outcome the journal does not
        know. *effect_ref* is what the call recorded before its effect (None if
        it recorded nothing). Return the actual outcome when the receiver can
        prove it, or None to keep reporting the outcome as unknown. It must not
        repeat the operation.
        """

        del idempotency_key, effect_ref
        return None


# --- 流式事件 ---


@dataclass
class TextDelta:
    text: str


@dataclass
class ToolCallStart:
    tool_name: str
    tool_id: str


@dataclass
class ToolCallDelta:
    text: str


@dataclass
class ToolCallComplete:
    tool_id: str
    tool_name: str
    arguments: dict[str, Any]


@dataclass
class ThinkingDelta:
    text: str


@dataclass
class ThinkingComplete:
    thinking: str
    signature: str


@dataclass
class StreamEnd:
    stop_reason: str
    input_tokens: int = 0
    output_tokens: int = 0
    # API 返回的 prompt cache 用量。Anthropic 把缓存前缀 token 分为
    # "read"（cache 命中，按 10% 计费）和 "creation"（cache 写入）。
    # input_tokens 已排除这两部分，因此实际 prompt 大小 =
    # input + cache_read + cache_creation。OpenAI 系列只暴露
    # cache_read（通过 *_tokens_details.cached_tokens），没有 creation
    # 计数，所以 cache_creation 在那边始终为 0。
    cache_read: int = 0
    cache_creation: int = 0


StreamEvent = TextDelta | ThinkingDelta | ThinkingComplete | ToolCallStart | ToolCallDelta | ToolCallComplete | StreamEnd
