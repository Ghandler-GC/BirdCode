"""Per-command Git overrides; never edit a repository's filter configuration."""

from __future__ import annotations

import os
from pathlib import Path

FILTER_CONFIG_QUERY = (
    "config", "--null", "--name-only", "--get-regexp",
    r"^filter\..*\.(process|clean|smudge|required)$",
)


def disabled_filter_args(config_keys: str) -> list[str]:
    names = set()
    for key in config_keys.split("\0"):
        if key.startswith("filter."):
            name, separator, _ = key[len("filter."):].rpartition(".")
            if separator and name:
                names.add(name)
    args: list[str] = []
    for name in sorted(names):
        for field, value in (("process", ""), ("clean", ""), ("smudge", ""), ("required", "false")):
            args.extend(("-c", f"filter.{name}.{field}={value}"))
    return args


# Git status and diff run another Git in each checked-out submodule to see
# whether it has uncommitted changes. That one reads the submodule's own
# configuration, whose filters the query above does not see and which a
# sandboxed command can write. With ``dirty`` Git compares only the
# submodule's commit and runs nothing inside it.
IGNORE_DIRTY_SUBMODULES = "--ignore-submodules=dirty"
# The long status format's submodule summary runs ``git log`` inside them.
NO_SUBMODULE_SUMMARY = ("-c", "status.submoduleSummary=false")
GITLINK_QUERY = ("ls-files", "--stage", "-z")


def checked_out_submodules(root: Path, listing: str) -> list[str]:
    """Submodules in an ``ls-files --stage -z`` listing that may be checked out.

    Their uncommitted changes are not inspected (see above). A path that did
    not decode cleanly counts as checked out.
    """
    found = []
    for entry in listing.split("\0"):
        if not entry.startswith("160000 "):
            continue
        path = entry.partition("\t")[2]
        if not path or "�" in path or os.path.lexists(root / path / ".git"):
            found.append(path)
    return found


# Git checks a commit signature by running ``gpg.program`` (or its x509 or
# SSH variant). Besides ``--show-signature``, the repository can ask for the
# check through ``log.showSignature``, ``format.pretty`` or a
# ``pretty.<name>`` alias with ``%G`` placeholders.
NO_SIGNATURE_PROGRAMS = (
    "-c", "log.showSignature=false",
    *(
        arg
        for key in ("gpg.program", "gpg.openpgp.program", "gpg.x509.program", "gpg.ssh.program")
        for arg in ("-c", f"{key}=false")
    ),
)


def requests_signature_check(args: list[str]) -> bool:
    """Whether ``git log``/``show`` arguments ask for signatures themselves."""
    return any(arg == "--show-signature" or "%G" in arg for arg in args)
