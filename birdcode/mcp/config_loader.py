"""Load and validate standalone MCP configuration files.

The standalone files contain only MCP connection and policy data.  The module
returns validated plain dictionaries so the application configuration layer
can keep ownership of its runtime dataclasses and merge semantics.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from birdcode.path_security import secure_read_text
from birdcode.validator import ConfigError, validate_mcp_file_structure


@dataclass(frozen=True)
class MCPConfigLayer:
    """One validated standalone MCP configuration layer."""

    path: Path
    version: int
    servers: list[dict]
    policy: dict
    policy_explicit: bool
    declared_servers: frozenset[str]

    @property
    def connection_names(self) -> frozenset[str]:
        return frozenset(server["name"] for server in self.servers)


def load_mcp_config(
    path: str | Path,
    *,
    project_layer: bool = False,
    security_root: Path | None = None,
) -> MCPConfigLayer:
    """Read and validate a standalone ``mcp.yaml`` or ``mcp.local.yaml``.

    The function is deliberately read-only.  It never migrates, rewrites, or
    removes the source file; old ``config*.yaml`` files are handled by the
    caller as a separate compatibility source.
    """
    source = Path(path).expanduser()
    try:
        raw = yaml.safe_load(
            secure_read_text(source, root=security_root or source.parent)
        )
    except (OSError, UnicodeError) as exc:
        raise ConfigError(f"Failed to read MCP config {source}: {exc}") from exc
    except yaml.YAMLError as exc:
        raise ConfigError(f"Failed to parse MCP config {source}: {exc}") from exc

    validated = validate_mcp_file_structure(raw, project_layer=project_layer)
    return MCPConfigLayer(
        path=source,
        version=validated["version"],
        servers=validated["servers"],
        policy=validated["policy"],
        policy_explicit=validated["policy_explicit"],
        declared_servers=frozenset(validated["declared_servers"]),
    )


# Explicit alias for callers that prefer to distinguish this from the main
# application config loader.
load_mcp_file = load_mcp_config


__all__ = ["MCPConfigLayer", "load_mcp_config", "load_mcp_file"]
