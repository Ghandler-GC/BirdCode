"""Bundled agent-eval tasks and their verification.

Each task is a directory:

* ``task.yaml``: category, prompt and how to verify (see ``Task``).
* ``repo/``: the project the agent works in (copied fresh for each attempt).
* ``hidden/``: tests copied over the agent's result only at verification time,
  so the agent never sees them.
* ``solution/`` (and ``solution_answer.txt`` for read-only tasks): a reference
  result, used only by BirdCode's own tests to prove the task is solvable and
  not solved already. The runner never copies it into a workspace.
"""

from __future__ import annotations

import filecmp
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import yaml

TASKS_DIR = Path(__file__).resolve().parent
# Not part of what the agent is judged on.
IGNORED_PARTS = {".git", ".birdcode", "__pycache__"}
VERIFY_TIMEOUT_S = 120
DETAIL_CHARS = 2_000


@dataclass(frozen=True)
class Task:
    id: str
    category: str
    prompt: str
    directory: Path
    verify: tuple[str, ...] = ()
    protected: tuple[str, ...] = ()
    answer_contains: tuple[str, ...] = ()
    solution_removes: tuple[str, ...] = ()
    timeout: int = 900

    @property
    def read_only(self) -> bool:
        return self.category == "read-only"


@dataclass
class VerifyResult:
    passed: bool
    detail: str = ""
    checks: list[str] = field(default_factory=list)


def _strings(value: object, name: str, task: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        return (value,)
    if isinstance(value, list) and all(isinstance(v, str) for v in value):
        return tuple(value)
    raise ValueError(f"{task}: {name} must be a string or a list of strings")


def load_task(directory: Path) -> Task:
    raw = yaml.safe_load((directory / "task.yaml").read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{directory.name}: task.yaml is not a mapping")
    known = {"category", "prompt", "verify", "protected", "answer_contains", "solution_removes", "timeout"}
    unknown = set(raw) - known
    if unknown:
        raise ValueError(f"{directory.name}: unknown fields {sorted(unknown)}")
    if not isinstance(raw.get("prompt"), str) or not isinstance(raw.get("category"), str):
        raise ValueError(f"{directory.name}: prompt and category are required")
    timeout = raw.get("timeout", 900)
    if not isinstance(timeout, int) or timeout < 1:
        raise ValueError(f"{directory.name}: timeout must be a positive integer")
    task = Task(
        id=directory.name,
        category=raw["category"],
        prompt=raw["prompt"],
        directory=directory,
        verify=_strings(raw.get("verify"), "verify", directory.name),
        protected=_strings(raw.get("protected"), "protected", directory.name),
        answer_contains=_strings(raw.get("answer_contains"), "answer_contains", directory.name),
        solution_removes=_strings(raw.get("solution_removes"), "solution_removes", directory.name),
        timeout=timeout,
    )
    if not task.verify and not task.answer_contains:
        raise ValueError(f"{task.id}: nothing to verify")
    return task


def load_tasks(selected: list[str] | None = None, root: Path = TASKS_DIR) -> list[Task]:
    tasks = [load_task(d) for d in sorted(root.iterdir()) if (d / "task.yaml").is_file()]
    if selected:
        by_id = {t.id: t for t in tasks}
        missing = [s for s in selected if s not in by_id]
        if missing:
            raise ValueError(f"unknown tasks: {', '.join(missing)}")
        tasks = [by_id[s] for s in selected]
    return tasks


def _files(root: Path) -> set[str]:
    return {
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.is_file() and not IGNORED_PARTS & set(path.relative_to(root).parts)
    }


def changed_files(workspace: Path, original: Path) -> list[str]:
    """Files added, removed or modified compared with ``original``."""

    before, after = _files(original), _files(workspace)
    changed = sorted(before ^ after)
    changed += sorted(
        name
        for name in before & after
        if not filecmp.cmp(original / name, workspace / name, shallow=False)
    )
    return changed


def verify_attempt(task: Task, workspace: Path, *, original: Path, answer: str) -> VerifyResult:
    """Grade what the agent left in ``workspace`` and its final ``answer``."""

    result = VerifyResult(passed=True)

    def fail(message: str) -> VerifyResult:
        result.passed = False
        result.detail = message[:DETAIL_CHARS]
        return result

    for relative in task.protected:
        if not (workspace / relative).is_file() or not filecmp.cmp(
            original / relative, workspace / relative, shallow=False
        ):
            return fail(f"改动了受保护的文件：{relative}")
    if task.read_only:
        changed = changed_files(workspace, original)
        if changed:
            return fail("只读任务改动了文件：" + "、".join(changed))
    for pattern in task.answer_contains:
        if not re.search(pattern, answer, re.IGNORECASE):
            return fail(f"回答里没有找到：{pattern}")
        result.checks.append(f"answer:{pattern}")
    if not task.verify:
        return result
    with tempfile.TemporaryDirectory(prefix="birdcode-verify-") as scratch:
        # Verify a copy, so the workspace stays as the agent left it.
        target = Path(scratch) / "workspace"
        shutil.copytree(
            workspace, target, ignore=shutil.ignore_patterns(*IGNORED_PARTS), symlinks=True
        )
        hidden = task.directory / "hidden"
        if hidden.is_dir():
            shutil.copytree(hidden, target, dirs_exist_ok=True)
        for command in task.verify:
            line = command.format(python=sys.executable, task=task.directory)
            try:
                completed = subprocess.run(
                    line,
                    shell=True,
                    cwd=target,
                    capture_output=True,
                    text=True,
                    timeout=VERIFY_TIMEOUT_S,
                    # No API keys or other secrets reach the task's own code.
                    env={
                        "PATH": os.environ.get("PATH", ""),
                        "PYTHONDONTWRITEBYTECODE": "1",
                        "PYTHONIOENCODING": "utf-8",
                    },
                )
            except subprocess.TimeoutExpired:
                return fail(f"验收命令超时：{command}")
            if completed.returncode != 0:
                output = (completed.stdout + completed.stderr).strip()
                return fail(f"验收命令失败（{command}）：\n{output[-DETAIL_CHARS:]}")
            result.checks.append(command)
    return result


__all__ = ["TASKS_DIR", "Task", "VerifyResult", "changed_files", "load_task", "load_tasks", "verify_attempt"]
