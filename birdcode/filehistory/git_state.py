"""Read Git objects without filters, hooks, index writes or network fetching."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import re
import subprocess


def run_git(root: Path, *args: str) -> bytes:
    env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
    env.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull,
               GIT_OPTIONAL_LOCKS="0", GIT_TERMINAL_PROMPT="0",
               GIT_NO_LAZY_FETCH="1", GIT_NO_REPLACE_OBJECTS="1")
    result = subprocess.run(
        ["git", "--no-optional-locks", "--literal-pathspecs", "-C", str(root),
         "-c", "core.fsmonitor=false", "-c", f"core.hooksPath={os.devnull}",
         "-c", "protocol.allow=never", *args],
        env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=5,
    )
    if result.returncode or result.stderr:
        raise RuntimeError("Git state is unavailable")
    return result.stdout


def identity(root: Path) -> dict[str, str] | None:
    try:
        repo = run_git(root, "rev-parse", "--show-toplevel").decode().strip()
        branch = run_git(root, "symbolic-ref", "--quiet", "HEAD").decode().strip()
        try:
            head = run_git(root, "rev-parse", "--verify", "HEAD").decode().strip()
        except RuntimeError:
            if run_git(root, "for-each-ref", "--format=%(refname)", "--", branch).strip():
                return None
            head = "0" * 40  # An unborn branch has no committed baseline yet.
        if re.fullmatch(r"[0-9a-f]{40,64}", head) is None:
            return None
        return {"repo": str(Path(repo).resolve()), "branch": branch, "head": head}
    except (OSError, ValueError, UnicodeError, RuntimeError, subprocess.TimeoutExpired):
        return None


def blob(root: Path, state: dict[str, str], path: str) -> str | None:
    """Return a raw blob digest; no clean/smudge/textconv filters are executed."""
    if state["head"] == "0" * 40:
        return None
    relative = Path(path).relative_to(state["repo"]).as_posix()
    repo = Path(state["repo"])
    records = run_git(repo, "ls-tree", "-z", state["head"], "--", relative).split(b"\0")
    records = [record for record in records if record]
    if not records:
        return None
    metadata, name = records[0].split(b"\t", 1)
    mode, kind, oid = metadata.split()
    if len(records) != 1 or kind != b"blob" or mode not in (b"100644", b"100755"):
        raise RuntimeError("unsupported Git entry")
    if os.fsdecode(name) != relative:
        raise RuntimeError("unexpected Git path")
    return hashlib.sha256(run_git(repo, "cat-file", "blob", oid.decode("ascii"))).hexdigest()


def advanced(root: Path, before: dict[str, str], after: dict[str, str]) -> bool:
    if (before.get("repo"), before.get("branch")) != (after["repo"], after["branch"]):
        return False
    previous = before.get("head", "")
    if previous == after["head"] or re.fullmatch(r"[0-9a-f]{40,64}", previous) is None:
        return False
    if previous == "0" * 40:
        return True
    try:
        run_git(root, "merge-base", "--is-ancestor", previous, after["head"])
        return True
    except (OSError, RuntimeError, subprocess.TimeoutExpired):
        return False
