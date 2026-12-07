"""SWE-bench adapter. Preparation and command previews never call a model."""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import re
import shutil
import signal
import statistics
import subprocess
import sys
import threading
import time
import uuid

from evals.session_logs import SESSION_LOG_NAME, collect_session_log


DATASET = "SWE-bench/SWE-bench_Verified"
SOURCE_ROOT = Path(__file__).resolve().parents[2]
HEX_COMMIT = re.compile(r"[0-9a-f]{40}")
INSTANCE_ID = re.compile(r"[A-Za-z0-9_.-]+__[A-Za-z0-9_.-]+-\d+")
RUN_ID = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*")


def write_json(path: Path, value) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def public_task(row: dict, split: str) -> dict:
    """Only these fields may leave the host-side dataset store."""
    instance_id = row["instance_id"]
    commit = row["base_commit"]
    problem = row["problem_statement"]
    if not INSTANCE_ID.fullmatch(instance_id) or not HEX_COMMIT.fullmatch(commit):
        raise ValueError("invalid instance_id or base_commit")
    if not isinstance(problem, str) or not problem.strip():
        raise ValueError("empty problem_statement")
    image = (
        row.get("image")
        or row.get("image_name")
        or (
            "docker.io/swebench/sweb.eval.x86_64."
            + instance_id.replace("__", "_1776_").lower()
            + ":latest"
        )
    )
    if not isinstance(image, str) or not re.fullmatch(r"[A-Za-z0-9_./:@-]+", image):
        raise ValueError("invalid task image")
    return {
        "instance_id": instance_id,
        "repo": row["repo"],
        "base_commit": commit,
        "problem_statement": problem,
        "image": image,
        "split": split,
    }


def snapshot_hash(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        digest.update(path.relative_to(root).as_posix().encode() + b"\0")
        digest.update(path.read_bytes())
    return digest.hexdigest()


def prepare(
    source: Path,
    output: Path,
    *,
    source_root: Path,
    revision: str,
    debug_count: int,
    test_count: int,
    seed: int,
) -> dict:
    if not HEX_COMMIT.fullmatch(revision):
        raise ValueError("revision must be a pinned 40-character dataset commit")
    if debug_count < 1 or test_count < 1:
        raise ValueError("both task counts must be positive")
    raw = source.read_bytes()
    rows = [
        json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()
    ]
    ids = [row["instance_id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate instance IDs")
    if len(rows) < debug_count + test_count:
        raise ValueError("dataset has too few tasks")
    rows.sort(key=lambda row: row["instance_id"])
    random.Random(seed).shuffle(rows)
    chosen = rows[: debug_count + test_count]
    tasks = [
        public_task(row, "debug" if i < debug_count else "test")
        for i, row in enumerate(chosen)
    ]
    # Exclusive directory creation also prevents simultaneous preparation overwrites.
    # The final manifest is the completion marker; interrupted folders stay incomplete.
    output.mkdir(parents=True, exist_ok=False)
    output.chmod(0o700)
    build = output / "build"
    build.mkdir()
    shutil.copytree(
        source_root / "birdcode",
        build / "birdcode",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    for name in ("pyproject.toml", "uv.lock"):
        shutil.copy2(source_root / name, build / name)
    shutil.copy2(Path(__file__).with_name("Dockerfile"), build / "Dockerfile")
    for task in tasks:
        directory = output / "tasks" / task["instance_id"]
        directory.mkdir(parents=True)
        prompt = (
            "Implement the following issue in /testbed. Inspect the repository, make "
            "the necessary source changes, and verify them with available tests. "
            "Use the main agent for this run. Work from the supplied code and issue; "
            "do not retrieve upstream solutions or patches. End with a concise summary "
            "of the changes and verification.\n\n" + task["problem_statement"] + "\n"
        )
        (directory / "prompt.txt").write_text(prompt, encoding="utf-8")
    # This file includes gold patches and acceptance tests. It is NEVER mounted/copied
    # into the agent container or included in the Docker build context.
    (output / "evaluation.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in chosen),
        encoding="utf-8",
    )
    manifest = {
        "version": 1,
        "dataset": DATASET,
        "revision": revision,
        "dataset_split": "test",
        "source_sha256": hashlib.sha256(raw).hexdigest(),
        "source_snapshot_sha256": snapshot_hash(build),
        "seed": seed,
        "selection": "shuffle sorted instance IDs, debug first, test next",
        "evaluation_sha256": hashlib.sha256(
            (output / "evaluation.jsonl").read_bytes()
        ).hexdigest(),
        "prompts_sha256": {
            task["instance_id"]: hashlib.sha256(
                (output / "tasks" / task["instance_id"] / "prompt.txt").read_bytes()
            ).hexdigest()
            for task in tasks
        },
        "created_at": datetime.now(timezone.utc).isoformat(),
        "tasks": tasks,
    }
    write_json(output / "manifest.json", manifest)
    return manifest


def load_manifest(prepared: Path) -> dict:
    manifest = json.loads((prepared / "manifest.json").read_text(encoding="utf-8"))
    if manifest["version"] != 1:
        raise ValueError("unsupported preparation version")
    if snapshot_hash(prepared / "build") != manifest["source_snapshot_sha256"]:
        raise ValueError("prepared source snapshot was modified")
    for task in manifest["tasks"]:
        public_task(task, task["split"])
        prompt = prepared / "tasks" / task["instance_id"] / "prompt.txt"
        if (
            hashlib.sha256(prompt.read_bytes()).hexdigest()
            != manifest["prompts_sha256"][task["instance_id"]]
        ):
            raise ValueError("prepared prompt was modified")
    if (
        hashlib.sha256((prepared / "evaluation.jsonl").read_bytes()).hexdigest()
        != manifest["evaluation_sha256"]
    ):
        raise ValueError("frozen evaluation dataset was modified")
    return manifest


def selected(manifest: dict, split: str):
    return (task for task in manifest["tasks"] if task["split"] == split)


def patch_script(tree: str) -> str:
    if not HEX_COMMIT.fullmatch(tree):
        raise ValueError("invalid baseline tree")
    return (
        "git -c core.hooksPath=/dev/null add -A -- . ':(exclude).birdcode' && "
        f"git diff --binary --no-ext-diff --no-textconv {tree} -- . ':(exclude).birdcode'"
    )


DIFF_SECTION = re.compile(r"(?m)^(?=diff --git )")
QUOTED_HEADER = re.compile(r'("(?:[^"\\]|\\.)*") ("(?:[^"\\]|\\.)*")')
# Extended header lines that name a file; "--- "/"+++ " carry an a/ or b/ prefix.
PATH_LINES = ("--- ", "+++ ", "rename from ", "rename to ", "copy from ", "copy to ")


def _unquote(path: str) -> str:
    """Undo Git's C-style quoting of a path in a diff header."""
    if len(path) < 2 or path[0] != '"' or path[-1] != '"':
        return path
    try:
        raw = path[1:-1].encode("utf-8").decode("unicode_escape")
        return raw.encode("latin-1").decode("utf-8")
    except UnicodeError:
        return path


def diff_paths(section: str) -> set[str]:
    """Repository paths that one ``diff --git`` section reads or writes."""
    first, _, rest = section.partition("\n")
    header = first.removeprefix("diff --git ")
    names: list[str] = []
    if quoted := QUOTED_HEADER.fullmatch(header):
        names = [_unquote(name) for name in quoted.groups()]
    else:
        # A header without a rename names the same path twice: "a/P b/P".
        half = header[2 : 2 + (len(header) - 5) // 2]
        if header == f"a/{half} b/{half}":
            names = [f"a/{half}", f"b/{half}"]
    paths = {name[2:] for name in names if name[:2] in ("a/", "b/")}
    for line in rest.split("\n"):
        # File contents start at the first hunk or binary payload.
        if line.startswith(("@@", "GIT binary patch", "Binary files ")):
            break
        for prefix in PATH_LINES:
            if line.startswith(prefix):
                # Git ends a path that contains a space with a tab.
                path = _unquote(line[len(prefix) :].removesuffix("\t"))
                if prefix in ("--- ", "+++ "):
                    if path == "/dev/null" or path[:2] not in ("a/", "b/"):
                        continue
                    path = path[2:]
                paths.add(path)
    return paths


def without_test_patch_files(patch: str, test_patch: str) -> tuple[str, list[str]]:
    """Drop the sections of ``patch`` that touch a file the test patch writes.

    The official eval script resets the test patch's files with one
    ``git checkout <base> <files>`` and then applies the test patch. When the
    test patch adds a file, that checkout fails as a whole, so the model's own
    version of any of those files stays and the test patch no longer applies:
    a correct fix is then graded as failing. The grader would discard these
    versions anyway, so dropping them never changes the graded source fix.
    """
    protected: set[str] = set()
    for section in DIFF_SECTION.split(test_patch):
        if section.startswith("diff --git "):
            protected |= diff_paths(section)
    kept: list[str] = []
    dropped: set[str] = set()
    for section in DIFF_SECTION.split(patch):
        paths = diff_paths(section) if section.startswith("diff --git ") else set()
        if paths & protected:
            dropped |= paths
        else:
            kept.append(section)
    return "".join(kept), sorted(dropped)


def graded_predictions(
    predictions: Path, evaluation: Path
) -> tuple[list[dict], dict[str, list[str]]]:
    """Predictions as the grader receives them, and the files dropped per task."""
    test_patches = {}
    for line in evaluation.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            test_patches[row["instance_id"]] = row.get("test_patch") or ""
    rows: list[dict] = []
    dropped: dict[str, list[str]] = {}
    for line in predictions.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        patch, files = without_test_patch_files(
            row.get("model_patch") or "", test_patches.get(row["instance_id"], "")
        )
        if files:
            dropped[row["instance_id"]] = files
            row = {**row, "model_patch": patch}
        rows.append(row)
    return rows, dropped


# OpenMP and BLAS start one thread per visible core. On a shared many-core host
# that stalls some official test runs for the whole grading timeout
# (scikit-learn__scikit-learn-14710: timed out at 1800 s with 80 threads,
# passed in 7 s with 8), so grading caps them. The tests themselves are the
# official ones; only the thread count of the libraries changes.
TEST_THREADS = 8
THREAD_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")


def graded_dataset(evaluation: Path) -> list[dict]:
    """The frozen dataset as the grader receives it: eval scripts cap threads."""
    export = "export " + " ".join(f"{name}={TEST_THREADS}" for name in THREAD_VARIABLES)
    rows = []
    for line in evaluation.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        script = row.get("eval_script")
        if isinstance(script, str):
            first, newline, rest = script.partition("\n")
            row["eval_script"] = (
                f"{first}\n{export}\n{rest}"
                if first.startswith("#!") and newline
                else f"{export}\n{script}"
            )
        rows.append(row)
    return rows


def event_metrics(path: Path) -> dict:
    metrics = {
        "model_calls": 0,
        "tool_calls": 0,
        "tool_errors": 0,
        "permission_requests": 0,
        "compactions": 0,
        "usage": None,
        "usage_scope": "main_agent_only",
        "run_end_present": False,
    }
    if not path.exists():
        return metrics
    usage = {
        key: 0
        for key in (
            "input_tokens",
            "cache_read_tokens",
            "cache_creation_tokens",
            "output_tokens",
            "prompt_tokens",
        )
    }
    for line in path.read_bytes().splitlines():
        try:
            event = json.loads(line)
        except (json.JSONDecodeError, UnicodeDecodeError):
            metrics["partial_event_log"] = True
            continue
        kind = event.get("type")
        if kind == "model_call":
            metrics["model_calls"] += 1
            for key in usage:
                usage[key] += event.get(key, 0)
            metrics["usage"] = usage
        elif kind == "tool_call":
            metrics["tool_calls"] += 1
        elif kind == "tool_result":
            metrics["tool_errors"] += bool(event.get("is_error"))
        elif kind == "permission_request":
            metrics["permission_requests"] += 1
        elif kind == "compaction":
            metrics["compactions"] += 1
        elif kind == "run_end":
            metrics["run_end_present"] = True
            metrics["agent_status"] = event.get("status")
            metrics["usage"] = event.get("usage")
            # Logs from version 2 on count sub-agents and list them per Agent.
            if "usage_by_agent" in event:
                metrics["usage_scope"] = "all_agents"
            for key in ("model_calls", "tool_calls", "tool_errors"):
                metrics[key] = event.get(key, metrics[key])
    return metrics


def summarize(records: list[dict], *, planned_tasks: int | None = None) -> dict:
    planned = len(records) if planned_tasks is None else planned_tasks
    measured = [row for row in records if row.get("usage") is not None]
    usage = Counter()
    for row in measured:
        usage.update(row["usage"])
    durations = [
        r["agent_seconds"] for r in records if r.get("agent_seconds") is not None
    ]
    return {
        "tasks": len(records),
        "planned_tasks": planned,
        "unattempted_tasks": planned - len(records),
        "run_complete": len(records) == planned,
        "statuses": dict(Counter(r["status"] for r in records)),
        "nonempty_patches": sum(bool(r.get("patch")) for r in records),
        "resolved": None,
        "grading": "pending_official_tests",
        "tasks_with_usage": len(measured),
        "usage": dict(usage) if measured else None,
        "model_calls": sum(r.get("model_calls", 0) for r in records),
        "tool_calls": sum(r.get("tool_calls", 0) for r in records),
        "tool_errors": sum(r.get("tool_errors", 0) for r in records),
        "cleanup_errors": sum(bool(r.get("cleanup_error")) for r in records),
        "agent_seconds_median": statistics.median(durations) if durations else None,
        "cost": None,
        "usage_scope": _combined_usage_scope(measured),
    }


def _combined_usage_scope(records: list[dict]) -> str:
    scopes = {r.get("usage_scope") or "main_agent_only" for r in records}
    if not scopes:
        return "main_agent_only"
    return scopes.pop() if len(scopes) == 1 else "mixed"


def check_runtime(providers: Path) -> dict:
    import yaml

    try:
        data = yaml.safe_load(providers.read_text(encoding="utf-8"))
    except yaml.YAMLError:
        raise ValueError("invalid provider YAML") from None
    if not isinstance(data, dict):
        raise ValueError("provider configuration must be a mapping")
    entries = data.get("providers", [])
    if (
        not isinstance(entries, list)
        or len(entries) != 1
        or not isinstance(entries[0], dict)
        or not entries[0].get("model")
    ):
        raise ValueError(
            "use a dedicated providers.yaml containing exactly one model service"
        )
    if not entries[0].get("api_key"):
        raise ValueError("the dedicated provider file must contain its API key")
    if not shutil.which("docker"):
        raise RuntimeError("Docker CLI is required for execution")
    subprocess.run(
        ["docker", "info"], check=True, capture_output=True, text=True, timeout=30
    )
    return {
        key: entries[0].get(key) for key in ("name", "protocol", "model", "base_url")
    }


def run_task(
    task: dict,
    prepared: Path,
    output: Path,
    *,
    providers: Path,
    image: str,
    timeout: int,
    max_calls: int | None,
    on_container: Callable[[str], None] | None = None,
) -> dict:
    """Run one task in a disposable container.

    ``on_container`` is called with the container name once the container exists,
    so a parallel run can stop it on cancellation.
    """
    directory = output / task["instance_id"]
    directory.mkdir()
    name = "birdcode-coding-" + uuid.uuid4().hex[:12]
    record = {
        "instance_id": task["instance_id"],
        "container_name": name,
        "status": "environment_error",
        "patch": "",
        "agent_seconds": None,
    }
    started = time.monotonic()

    with (directory / "runner.log").open("w", encoding="utf-8") as log:

        def docker(*args, **kwargs):
            options = {"check": True, "stdout": log, "stderr": subprocess.STDOUT}
            options.update(kwargs)
            return subprocess.run(["docker", *args], text=True, timeout=120, **options)

        try:
            docker(
                "run",
                "-d",
                "--name",
                name,
                "--memory",
                "4g",
                # No CPU limit: rootless Docker without the cpu cgroup
                # controller rejects --cpus and the container never starts.
                "--pids-limit",
                "1024",
                "--env",
                "HOME=/root",
                "--entrypoint",
                "/bin/bash",
                image,
                "-c",
                "while :; do sleep 3600; done",
            )
            if on_container is not None:
                on_container(name)
            docker(
                "exec",
                name,
                "mkdir",
                "-p",
                "/root/.birdcode",
            )
            config = directory / "config.yaml"
            settings = "shell_dialect: bash\n"
            if max_calls is not None:
                settings = f"max_iterations: {max_calls}\n" + settings
            config.write_text(settings, encoding="utf-8")
            for source, target in (
                (providers, "/root/.birdcode/providers.yaml"),
                (config, "/root/.birdcode/config.yaml"),
                (
                    prepared / "tasks" / task["instance_id"] / "prompt.txt",
                    "/tmp/task.txt",
                ),
            ):
                docker("cp", str(source), f"{name}:{target}")
            # Reset only the disposable task container. Reinitialize Git to remove
            # solution history while preserving the original source and dependencies.
            setup = (
                f"git reset --hard {task['base_commit']} && "
                # Preserve tracked paths even when .gitignore matches them.
                'baseline_dir=$(mktemp -d) && git ls-files -z > "$baseline_dir/tracked" && '
                "rm -rf .git && git init -q && git config user.email eval@example.invalid && "
                "git config user.name Evaluation && "
                "xargs -0 -r git --literal-pathspecs -c core.hooksPath=/dev/null add -f -- "
                '< "$baseline_dir/tracked" && rm -rf "$baseline_dir" && git add -A && '
                "git -c core.hooksPath=/dev/null commit -qm baseline && git write-tree"
            )
            result = docker(
                "exec",
                "-w",
                "/testbed",
                name,
                "bash",
                "-c",
                setup,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            tree = result.stdout.strip().splitlines()[-1]
            if not HEX_COMMIT.fullmatch(tree):
                raise ValueError("could not establish baseline tree")
            # BirdCode drops BASH_ENV from tool environments, so the image's
            # `conda activate testbed` in /root/.bashrc never reaches the
            # agent's commands; pass the activated PATH explicitly instead.
            result = docker(
                "exec",
                name,
                "bash",
                "-c",
                'source /root/.bashrc >/dev/null 2>&1; printf %s "$PATH"',
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            task_path = result.stdout.strip()
            if not task_path or "\n" in task_path:
                raise ValueError("could not read the task environment PATH")
            record["task_path"] = task_path
            # Read the problem as data and invoke the product's normal CLI.
            launch = (
                "from pathlib import Path; import runpy,sys; "
                "sys.argv=['birdcode','-C','/testbed','--mode','bypassPermissions',"
                "'--events-jsonl','/tmp/birdcode-events.jsonl','-p',"
                "Path('/tmp/task.txt').read_text()]; "
                "runpy.run_module('birdcode',run_name='__main__')"
            )
            agent_started = time.monotonic()
            with (directory / "agent.log").open("w", encoding="utf-8") as agent_log:
                try:
                    process = subprocess.run(
                        [
                            "docker",
                            "exec",
                            "-w",
                            "/testbed",
                            "--env",
                            "PATH=" + task_path,
                            name,
                            "/opt/birdcode-src/.venv/bin/python",
                            # `-c` would put the working directory, the task
                            # repository, first on sys.path, so a repository
                            # like psf/requests replaces BirdCode's own imports.
                            "-P",
                            "-c",
                            launch,
                        ],
                        stdout=agent_log,
                        stderr=subprocess.STDOUT,
                        timeout=timeout,
                        text=True,
                    )
                    record["exit_code"] = process.returncode
                    record["status"] = (
                        "completed" if process.returncode == 0 else "agent_error"
                    )
                except subprocess.TimeoutExpired:
                    record["status"] = "timeout"
                    # Stopping ends the agent and every command it started;
                    # starting again only runs the idle entrypoint, so the
                    # edits made before the deadline can still be exported.
                    docker("stop", "--time", "1", name, check=False)
                    docker("start", name)
            record["agent_seconds"] = round(time.monotonic() - agent_started, 3)
            result = docker(
                "exec",
                "-w",
                "/testbed",
                name,
                "bash",
                "-c",
                patch_script(tree),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            record["patch"] = result.stdout
        except (subprocess.SubprocessError, OSError, ValueError) as exc:
            record["error"] = str(exc)
            # A failed export after a timeout is still a timeout.
            if record["status"] != "timeout":
                record["status"] = "environment_error"
        finally:
            # Copy even partial logs from stopped containers, then remove the entire
            # container so timeout/cancellation cannot leave an agent running.
            try:
                docker(
                    "cp",
                    f"{name}:/tmp/birdcode-events.jsonl",
                    str(directory / "events.jsonl"),
                    check=False,
                )
                # The conversation itself (what was said) lives in the
                # workspace and would be removed with the container.
                sessions = directory / "sessions"
                docker(
                    "cp", f"{name}:/testbed/.birdcode/sessions", str(sessions), check=False
                )
                if collect_session_log(sessions, directory / SESSION_LOG_NAME):
                    record["session_log"] = SESSION_LOG_NAME
                shutil.rmtree(sessions, ignore_errors=True)
            except (OSError, subprocess.SubprocessError) as exc:
                record["log_collection_error"] = str(exc)
            finally:
                try:
                    removed = docker(
                        "rm",
                        "-f",
                        name,
                        check=False,
                    )
                    if removed.returncode:
                        record["cleanup_error"] = (
                            "container removal failed; see runner.log"
                        )
                except (OSError, subprocess.SubprocessError) as exc:
                    record["cleanup_error"] = str(exc)
    record.update(event_metrics(directory / "events.jsonl"))
    if record["status"] == "completed":
        if not record["run_end_present"]:
            record["status"] = "event_log_error"
        elif record.get("agent_status") != "ok":
            record["status"] = "agent_error"
    record["duration_seconds"] = round(time.monotonic() - started, 3)
    (directory / "patch.diff").write_text(record["patch"], encoding="utf-8")
    write_json(directory / "record.json", record)
    return record


def run(
    prepared: Path,
    output: Path,
    *,
    split: str,
    providers: Path,
    timeout: int,
    max_calls: int | None,
    workers: int = 1,
) -> dict:
    """Run every task of ``split``; ``workers`` tasks at a time.

    Tasks are independent disposable containers, so the order and the
    number running at once do not change any task's result.
    """
    if workers < 1:
        raise ValueError("workers must be positive")
    manifest = load_manifest(prepared)
    tasks = list(selected(manifest, split))
    if not tasks:
        raise ValueError("selected split contains no tasks")
    service = check_runtime(providers)
    output.mkdir(parents=True, exist_ok=False)
    output.chmod(0o700)
    write_json(
        output / "settings.json",
        {
            "manifest": manifest,
            "split": split,
            "planned_tasks": len(tasks),
            "service": service,
            "timeout": timeout,
            "max_model_calls": max_calls,
            "workers": workers,
            "permission_mode": "bypassPermissions",
            "isolation": "disposable Docker container",
            "memory": "4g",
            "cpus": None,
            "cpu_limit": "not limited (rootless Docker has no cpu cgroup controller)",
            # A timeout stops the container and still exports its patch.
            "patch_on_timeout": True,
            # Event logs from this build count sub-agents too.
            "usage_scope": "all_agents",
        },
    )
    records: list[dict] = []
    lock = threading.Lock()
    write_json(output / "summary.json", summarize(records, planned_tasks=len(tasks)))

    def finish(task: dict, record: dict) -> None:
        with lock:
            records.append(record)
            # One row for every attempted task, including failures and empty patches.
            with (output / "predictions.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(
                    json.dumps(
                        {
                            "instance_id": task["instance_id"],
                            "model_name_or_path": "birdcode/" + str(service["model"]),
                            "model_patch": record["patch"],
                        }
                    )
                    + "\n"
                )
            write_json(output / "summary.json", summarize(records, planned_tasks=len(tasks)))

    def attempt(task: dict, **kwargs) -> dict | None:
        return _attempt(
            task, manifest, prepared, output,
            providers=providers, timeout=timeout, max_calls=max_calls, **kwargs,
        )

    if workers == 1:
        for task in tasks:
            record = attempt(task)
            assert record is not None
            finish(task, record)
            if record["status"] == "cancelled":
                break
    else:
        _run_parallel(tasks, attempt, finish, output=output, workers=workers)
    with lock:
        return summarize(records, planned_tasks=len(tasks))


def _attempt(
    task: dict,
    manifest: dict,
    prepared: Path,
    output: Path,
    *,
    providers: Path,
    timeout: int,
    max_calls: int | None,
    on_container: Callable[[str], None] | None = None,
    cancel: threading.Event | None = None,
) -> dict | None:
    """Build the task image and run the task; None if cancelled before it ran."""
    image = (
        "birdcode-coding:"
        + manifest["source_snapshot_sha256"][:12]
        + "-"
        + task["instance_id"].lower()
    )
    build_log = output / (task["instance_id"] + ".build.log")
    try:
        with build_log.open("w", encoding="utf-8") as log:
            subprocess.run(
                [
                    "docker",
                    "build",
                    "--build-arg",
                    "TASK_IMAGE=" + task["image"],
                    "-t",
                    image,
                    str(prepared / "build"),
                ],
                check=True,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=1800,
            )
        if cancel is not None and cancel.is_set():
            return None
        return run_task(
            task,
            prepared,
            output,
            providers=providers,
            image=image,
            timeout=timeout,
            max_calls=max_calls,
            on_container=on_container,
        )
    except KeyboardInterrupt:
        directory = output / task["instance_id"]
        directory.mkdir(exist_ok=True)
        record = {
            "instance_id": task["instance_id"],
            "status": "cancelled",
            "patch": "",
            **event_metrics(directory / "events.jsonl"),
        }
        write_json(directory / "record.json", record)
        return record
    except (OSError, subprocess.SubprocessError) as exc:
        record = {
            "instance_id": task["instance_id"],
            "status": "environment_error",
            "patch": "",
            "error": str(exc),
        }
        directory = output / task["instance_id"]
        directory.mkdir(exist_ok=True)
        write_json(directory / "record.json", record)
        return record


@contextmanager
def _terminate_as_interrupt():
    """Handle SIGTERM like Ctrl-C while a run executes.

    ``kill`` is how a run in the background is ended, as Ctrl-C cannot reach
    it there. By default SIGTERM ends Python at once: the ``finally`` blocks
    that stop and remove the task containers never run, and each container,
    an endless ``sleep``, keeps running.
    """

    def interrupt(signum, frame):
        raise KeyboardInterrupt

    previous = signal.signal(signal.SIGTERM, interrupt)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous)


def _stop_container(name: str) -> None:
    subprocess.run(
        ["docker", "stop", "--time", "1", name],
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        timeout=120,
    )


def _run_parallel(
    tasks: list[dict],
    attempt: Callable[..., dict | None],
    finish: Callable[[dict, dict], None],
    *,
    output: Path,
    workers: int,
) -> None:
    """Run tasks on ``workers`` threads; Ctrl-C stops every running container.

    Ctrl-C only interrupts the main thread. It then stops the containers that
    exist, lets their threads collect logs and remove them as usual, and
    starts no further task. A cancelled task that did not finish is recorded
    as cancelled; tasks never started are left unattempted, as in a serial run.
    """
    cancel = threading.Event()
    lock = threading.Lock()
    containers: dict[str, str] = {}

    def register(task_id: str, name: str) -> None:
        # Registering and checking under one lock: a container started while
        # cancellation is being handled is stopped by one side or the other.
        with lock:
            containers[task_id] = name
            late = cancel.is_set()
        if late:
            _stop_container(name)

    def one(task: dict) -> None:
        if cancel.is_set():
            return
        task_id = task["instance_id"]
        record = attempt(
            task, on_container=lambda name: register(task_id, name), cancel=cancel
        )
        with lock:
            containers.pop(task_id, None)
        if record is None:
            return
        if cancel.is_set() and record["status"] != "completed":
            record["status"] = "cancelled"
            write_json(output / task_id / "record.json", record)
        finish(task, record)

    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="swebench") as pool:
        futures = []
        try:
            # Submitting is inside the try: the first tasks already run while
            # later ones are queued, and Ctrl-C may arrive in between. Left
            # outside, leaving the pool would wait for every queued task with
            # the running containers never stopped.
            for task in tasks:
                futures.append(pool.submit(one, task))
            pending = set(futures)
            while pending:
                # Wake up regularly: Ctrl-C may be delivered to a worker
                # thread, and the main thread only runs signal handlers
                # between waits.
                done, pending = wait(pending, timeout=0.5, return_when=FIRST_COMPLETED)
                for future in done:
                    future.result()
        except KeyboardInterrupt:
            cancel.set()
            for future in futures:
                future.cancel()
            with lock:
                names = list(containers.values())
            for name in names:
                _stop_container(name)
            wait(futures)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser(
        "prepare", help="freeze local dataset and BirdCode source"
    )
    prep.add_argument(
        "--input", type=Path, required=True, help="official dataset exported as JSONL"
    )
    prep.add_argument("--output", type=Path, required=True)
    prep.add_argument("--revision", required=True)
    prep.add_argument("--debug-count", type=int, default=5)
    prep.add_argument("--test-count", type=int, default=30)
    prep.add_argument("--seed", type=int, default=42)
    running = commands.add_parser(
        "run", help="preview tasks, or explicitly execute model runs"
    )
    running.add_argument("--output", type=Path, required=True)
    running.add_argument("--providers", type=Path)
    running.add_argument(
        "--timeout",
        type=int,
        default=3600,
        help="outer per-task fuse in seconds; the patch is still exported",
    )
    running.add_argument(
        "--max-model-calls",
        type=int,
        default=None,
        help="optional model-call cap per task (default: no cap)",
    )
    running.add_argument(
        "--workers",
        type=int,
        default=1,
        help="tasks run at the same time, each in its own container (default: 1)",
    )
    grading = commands.add_parser("grade", help="preview the official grading command")
    grading.add_argument("--predictions", type=Path, required=True)
    grading.add_argument(
        "--run-id", required=True, help="use a fresh ID for every changed patch set"
    )
    grading.add_argument(
        "--python", default=sys.executable, help="Python with swebench installed"
    )
    reporting = commands.add_parser(
        "report", help="merge official grading into results, Bad Cases and cost"
    )
    reporting.add_argument(
        "--run-dir", type=Path, required=True, help="output directory of `run`"
    )
    reporting.add_argument(
        "--run-id", required=True, help="the run ID passed to `grade`"
    )
    for name in ("input", "cache-hit", "cache-write", "output"):
        reporting.add_argument(
            f"--price-{name}", type=float, help="USD per million tokens"
        )
    for command in (running, grading):
        command.add_argument("--prepared", type=Path, required=True)
        command.add_argument("--split", choices=("debug", "test"), default="debug")
        command.add_argument(
            "--execute", action="store_true", help="actually execute this stage"
        )
    return parser


def _report_command(args) -> int:
    from evals.coding import report

    if not RUN_ID.fullmatch(args.run_id):
        raise ValueError("run ID may only contain letters, digits, '.', '_' and '-'")
    core = (args.price_input, args.price_cache_hit, args.price_output)
    if any(value is not None for value in core) and None in core:
        raise ValueError(
            "--price-input, --price-cache-hit and --price-output must be given together"
        )
    if None in core and args.price_cache_write is not None:
        raise ValueError("--price-cache-write needs the other three prices")
    if any(
        value is not None and value < 0 for value in (*core, args.price_cache_write)
    ):
        raise ValueError("prices must not be negative")
    prices = (
        None
        if None in core
        else report.Prices(
            input=args.price_input,
            cache_hit=args.price_cache_hit,
            output=args.price_output,
            cache_write=args.price_cache_write,
        )
    )
    result = report.write_report(args.run_dir.resolve(), args.run_id, prices=prices)
    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))
    return 0


def main(argv=None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        if args.command == "prepare":
            manifest = prepare(
                args.input.resolve(),
                args.output.resolve(),
                source_root=SOURCE_ROOT,
                revision=args.revision,
                debug_count=args.debug_count,
                test_count=args.test_count,
                seed=args.seed,
            )
            print(
                json.dumps(
                    {"prepared": str(args.output), "tasks": len(manifest["tasks"])},
                    indent=2,
                )
            )
            return 0
        if args.command == "report":
            return _report_command(args)
        prepared = args.prepared.resolve()
        manifest = load_manifest(prepared)
        tasks = list(selected(manifest, args.split))
        if not tasks:
            raise ValueError("selected split contains no tasks")
        if args.command == "run":
            if args.timeout < 1 or (
                args.max_model_calls is not None and args.max_model_calls < 1
            ):
                raise ValueError("timeout and model-call budget must be positive")
            if args.workers < 1:
                raise ValueError("workers must be positive")
            if not args.execute:
                print(
                    json.dumps(
                        {
                            "execute": False,
                            "split": args.split,
                            "tasks": tasks,
                            "docker_available": bool(shutil.which("docker")),
                            "source_snapshot_sha256": manifest[
                                "source_snapshot_sha256"
                            ],
                        },
                        ensure_ascii=False,
                        indent=2,
                    )
                )
                return 0
            if args.providers is None:
                raise ValueError("--execute requires --providers")
            with _terminate_as_interrupt():
                summary = run(
                    prepared,
                    args.output.resolve(),
                    split=args.split,
                    providers=args.providers.resolve(),
                    timeout=args.timeout,
                    max_calls=args.max_model_calls,
                    workers=args.workers,
                )
            print(json.dumps(summary, indent=2))
            if summary["statuses"].get("cancelled"):
                return 130
            return int(
                summary["statuses"].get("environment_error", 0) > 0
                or summary["statuses"].get("event_log_error", 0) > 0
                or summary.get("cleanup_errors", 0) > 0
            )
        if not RUN_ID.fullmatch(args.run_id):
            raise ValueError(
                "run ID may only contain letters, digits, '.', '_' and '-'"
            )
        predictions = args.predictions.resolve()
        # The grader writes logs/run_evaluation/... relative to its working
        # directory; pin it to the run directory so `report` can find them.
        run_dir = predictions.parent
        # The grader gets a copy without the model's versions of the test
        # patch's files; predictions.jsonl stays as the agent produced it.
        graded = run_dir / f"predictions.{args.run_id}.jsonl"
        rows, dropped = graded_predictions(predictions, prepared / "evaluation.jsonl")
        # Likewise a copy of the frozen dataset whose eval scripts cap threads.
        dataset = run_dir / f"evaluation.{args.run_id}.jsonl"
        command = [
            args.python,
            "-m",
            "swebench.harness.run_evaluation",
            "--dataset_name",
            str(dataset),
            "--predictions_path",
            str(graded),
            "--run_id",
            args.run_id,
            "--max_workers",
            "1",
            "--report_dir",
            str(run_dir),
            "--instance_ids",
            *(task["instance_id"] for task in tasks),
        ]
        if args.execute:
            graded.write_text(
                "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
            )
            dataset.write_text(
                "".join(
                    json.dumps(row) + "\n"
                    for row in graded_dataset(prepared / "evaluation.jsonl")
                ),
                encoding="utf-8",
            )
            write_json(run_dir / f"dropped-test-files.{args.run_id}.json", dropped)
            for instance_id, files in dropped.items():
                print(
                    f"{instance_id}: not grading the model's versions of "
                    + ", ".join(files),
                    file=sys.stderr,
                )
            return subprocess.run(command, check=False, cwd=run_dir).returncode
        print(
            json.dumps(
                {
                    "execute": False,
                    "cwd": str(run_dir),
                    "command": command,
                    "dropped_test_files": dropped,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0
    except (
        OSError,
        ValueError,
        KeyError,
        RuntimeError,
        subprocess.SubprocessError,
    ) as exc:
        print(f"coding evaluation: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
