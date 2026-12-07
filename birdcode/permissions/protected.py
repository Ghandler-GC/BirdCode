"""Hard protection for project and user BirdCode control files.

These checks are intentionally independent from the user-configurable rule
engine.  A policy file may be read by a tool, but a tool call must never be
able to rewrite, remove, or replace it.  The only writer is the permission
subsystem after an explicit ``ALLOW_ALWAYS`` response.
"""

from __future__ import annotations

import os
import re
import shlex
from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from birdcode.shell_analysis import ShellAnalysis


_PROJECT_CONTROL_FILES = (
    "config.yaml",
    "config.local.yaml",
    "permissions.yaml",
    "permissions.local.yaml",
    "rules.yaml",
    "rules.local.yaml",
    "mcp.yaml",
    "mcp.local.yaml",
)
_USER_CONTROL_FILES = (
    "config.yaml",
    "providers.yaml",
    "rules.yaml",
    "rules.local.yaml",
    "permissions.yaml",
    "permissions.local.yaml",
    "mcp.yaml",
    "mcp-state.yaml",
    "mcp-state.yaml.lock",
    "mcp-trust.yaml",
    "mcp-rules.yaml",
    "hook-state.yaml",
    "hook-state.yaml.lock",
)
_RULE_MARKER = re.compile(
    r"(?:^|[\s'\"=;|&()<>/\\])\.birdcode[/\\](?:"
    r"(?:config(?:\.local)?\.yaml|"
    r"providers\.yaml|"
    r"permissions(?:\.local)?\.yaml|"
    r"rules(?:\.local)?\.yaml|"
    r"mcp(?:\.local)?\.yaml|"
    r"mcp-state\.yaml|mcp-trust\.yaml|mcp-rules\.yaml|"
    r"hook-state\.yaml(?:\.lock)?)"
    r"(?=$|[\s'\"=;|&()<>/\\])|"
    r"rules(?:[/\\]|$))",
    re.IGNORECASE,
)
_CONTROL_BASENAME_MARKER = re.compile(
    r"(?:^|[\s'\"=;|&()<>/\\])(?:"
    r"config(?:\.local)?\.yaml|"
    r"providers\.yaml|"
    r"permissions(?:\.local)?\.yaml|"
    r"rules(?:\.local)?\.yaml|"
    r"mcp(?:\.local)?\.yaml|"
    r"mcp-state\.yaml|mcp-trust\.yaml|mcp-rules\.yaml|"
    r"hook-state\.yaml(?:\.lock)?)"
    r"(?:$|[\s'\"=;|&()<>/\\])",
    re.IGNORECASE,
)


def _path_key(path: Path) -> str:
    # ``normpath`` handles traversal before the case-insensitive comparison.
    # ``casefold`` also protects case-insensitive project filesystems when
    # tests run on a case-sensitive host.
    return os.path.normcase(os.path.normpath(str(path))).casefold()


def _is_same_or_descendant(path: Path, parent: Path) -> bool:
    path_key = _path_key(path)
    parent_key = _path_key(parent).rstrip("/\\")
    return path_key == parent_key or path_key.startswith(parent_key + os.sep)


def protected_control_paths(
    project_root: str | Path,
    *,
    user_home: str | Path | None = None,
) -> tuple[Path, ...]:
    """Return project and user MCP/policy paths protected by the runtime.

    The project paths are intentionally kept separate from the user paths:
    project configuration participates in project trust, while user MCP state
    remains a local control surface.  The caller may still add other runtime
    surfaces (for example ``config.yaml``) to the returned policy.
    """

    root = Path(project_root).expanduser().resolve(strict=False)
    home = Path(user_home or Path.home()).expanduser().resolve(strict=False)
    project_birdcode = root / ".birdcode"
    user_birdcode = home / ".birdcode"
    return (
        *(project_birdcode / name for name in _PROJECT_CONTROL_FILES),
        project_birdcode / "rules",
        *(user_birdcode / name for name in _USER_CONTROL_FILES),
    )


def _candidate_path(project_root: Path, value: str | Path) -> Path:
    candidate = Path(str(value).strip("'\"")).expanduser()
    if not candidate.is_absolute():
        candidate = project_root / candidate
    return candidate.resolve(strict=False)


def project_hook_config_path(project_root: str | Path) -> Path:
    root = Path(project_root).expanduser().resolve(strict=False)
    return root / ".birdcode" / "hooks" / "hooks.yaml"


def is_exact_project_hook_config_path(
    project_root: str | Path, value: str | Path
) -> bool:
    """Allow only the literal project Hook config as a narrow write exception."""

    root = Path(project_root).expanduser().resolve(strict=False)
    expected = project_hook_config_path(root)
    raw_candidate = Path(str(value).strip("'\"")).expanduser()
    if not raw_candidate.is_absolute():
        raw_candidate = root / raw_candidate
    if _path_key(raw_candidate.absolute()) != _path_key(expected):
        return False
    # A symlinked control directory/file could redirect the exception outside
    # the project, so only the ordinary lexical path is eligible.
    if any(
        part.is_symlink()
        for part in (expected.parent.parent, expected.parent, expected)
    ):
        return False
    return _path_key(_candidate_path(root, value)) == _path_key(expected)


def is_protected_rule_path(project_root: str | Path, value: str | Path) -> bool:
    """Return whether *value* names a BirdCode control file or rules path."""

    root = Path(project_root).expanduser().resolve(strict=False)
    raw_candidate = Path(str(value).strip("'\"")).expanduser()
    if not raw_candidate.is_absolute():
        raw_candidate = root / raw_candidate
    raw_candidate = raw_candidate.absolute()
    controls = protected_control_paths(root)
    candidate = _candidate_path(root, value)
    for control in controls:
        if _path_key(raw_candidate) == _path_key(control):
            return True
        if _path_key(candidate) == _path_key(control.resolve(strict=False)):
            return True

    rules_dir = root / ".birdcode" / "rules"
    resolved_rules_dir = rules_dir.resolve(strict=False)
    for path in (raw_candidate, candidate):
        if not _is_same_or_descendant(path, rules_dir) and not _is_same_or_descendant(
            path, resolved_rules_dir
        ):
            continue
        if _path_key(path) in {
            _path_key(rules_dir),
            _path_key(resolved_rules_dir),
        }:
            return True
        if path.suffix.casefold() == ".rules":
            return True
    return False


def _static_tokens(analysis: ShellAnalysis | None) -> Iterable[str]:
    if analysis is None or analysis.ast is None:
        return ()
    tokens: list[str] = []
    for command in analysis.ast.commands:
        tokens.extend(command.argv)
    for redirection in analysis.ast.redirections:
        tokens.extend(_redirection_targets(redirection))
    return tokens


_REDIRECTION = re.compile(r"^(?:\d+)?(?:>>?|<<<?|<>|>&|<&)(.*)$")


def _redirection_targets(redirection: str) -> tuple[str, ...]:
    """Extract literal-looking targets from the parser's redirection text."""

    match = _REDIRECTION.match(redirection.strip())
    if match is None:
        return ()
    target = match.group(1).strip()
    if not target or target.startswith("&"):
        return ()
    try:
        return tuple(shlex.split(target, posix=True))
    except ValueError:
        # A malformed quote is already non-read-only; retaining the raw tail
        # still lets the control-path check fail closed when it is explicit.
        return (target.strip("'\""),)


def shell_may_modify_protected_rules(
    command: str,
    analysis: ShellAnalysis | None,
    project_root: str | Path,
    *,
    control_roots: Iterable[str | Path] | None = None,
    working_root: str | Path | None = None,
    dynamic_targets_enforced_by_sandbox: bool = False,
) -> bool:
    """Conservatively detect a Bash/PowerShell write to policy files.

    A statically proven read-only AST is allowed to inspect policy files.  Any
    non-read-only command that references a protected path is denied before
    configurable rules or permission modes are evaluated.  Parse failures and
    dynamic commands are fail-closed when the source contains a policy marker.

    ``dynamic_targets_enforced_by_sandbox`` is only for an enforced OS sandbox
    that mounts every control path read-only.  Statically visible control
    paths are still denied; only targets that resolve at run time are left to
    the sandbox mount.
    """

    from birdcode.shell_analysis import ShellRisk

    if analysis is not None and analysis.risk is ShellRisk.READ_ONLY:
        return False

    # A dynamic redirection target can resolve to a protected control file
    # after authorization.  Because the target resource cannot be proven,
    # fail closed even in bypass mode; the OS sandbox remains the backstop for
    # opaque programs whose side effects cannot be represented by Shell AST.
    if (
        not dynamic_targets_enforced_by_sandbox
        and analysis is not None
        and analysis.ast is not None
    ):
        for redirection in analysis.ast.redirections:
            if any(marker in redirection for marker in ("$", "`", "$(", "${")):
                return True

    root = Path(project_root).expanduser().resolve(strict=False)
    roots = tuple(
        Path(candidate).expanduser().resolve(strict=False)
        for candidate in (control_roots or (root,))
    )
    cwd = Path(working_root or root).expanduser().resolve(strict=False)
    for token in _static_tokens(analysis):
        # Check every static token, not only slash-containing strings: an
        # existing symlink such as ``policy`` may resolve to a protected file.
        candidate = Path(str(token).strip("'\"")).expanduser()
        if not candidate.is_absolute():
            candidate = cwd / candidate
        if any(
            is_protected_rule_path(control_root, candidate)
            for control_root in roots
        ):
            return True

    # This catches absolute paths, quoted paths, path traversal, and inline
    # shell source even when the parser could not expose a static argv token.
    if _RULE_MARKER.search(command):
        return True
    # ``cd .birdcode; ... > mcp.yaml`` and equivalent shell forms split the
    # directory and basename across AST nodes.  A mutating command containing
    # both markers is conservatively treated as a control-file target.
    if ".birdcode" in command.casefold() and _CONTROL_BASENAME_MARKER.search(
        command
    ):
        return True

    # A dynamic mutating command has an unknown target.  Refuse it rather than
    # allowing a variable, alias, or expansion to resolve to a policy file.
    if analysis is None or analysis.ast is None or dynamic_targets_enforced_by_sandbox:
        return False
    mutators = {
        "cp", "install", "ln", "mv", "rename", "rm", "rmdir", "del", "erase",
        "rd", "sed", "perl", "python", "python3", "ruby", "node", "tee",
        "touch", "truncate", "chmod", "chown", "attrib", "set-content",
        "add-content", "out-file", "remove-item", "move-item", "copy-item",
    }
    for node in analysis.ast.commands:
        if node.dynamic and node.argv:
            name = Path(node.argv[0].strip("'\"")).name.casefold()
            if name.removesuffix(".exe") in mutators:
                return True
    return False
