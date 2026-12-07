from __future__ import annotations

from birdcode.teams.mailbox import consume_messages

import argparse
import asyncio
from dataclasses import replace
from contextlib import ExitStack
import json
import logging
import os
import sys
import time
from collections.abc import Awaitable, Callable
from pathlib import Path


from birdcode.config import BudgetConfig, ConfigError, UntrustedProjectError, load_config
from birdcode.hooks import (
    HookConfigError,
    HookEngine,
    HookStateStore,
    load_project_hooks,
)
from birdcode.path_security import (
    absolute_path,
    ensure_secure_directory,
    is_link_like,
    secure_atomic_write_text,
    secure_open_append_text,
)
from birdcode.permissions import PermissionMode
from birdcode.project_trust import ProjectTrustStore, ensure_project_trusted
from birdcode.sandbox import SandboxConfig, SandboxManager, SandboxUnavailableError
from birdcode.worktree.launch import (
    LaunchContext,
    prepare_launch_context,
    resume_launch_context,
)
from birdcode.worktree.manager import WorktreeError, WorktreeManager
from birdcode.worktree.paths import managed_worktree_root


def _positive_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError("must be a positive integer") from None
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def _budget_from_args(budget: BudgetConfig, args: argparse.Namespace) -> BudgetConfig:
    """Command-line limits replace the configured ones for this launch."""

    updates: dict[str, int] = {}
    if getattr(args, "max_time", None) is not None:
        updates["max_request_seconds"] = args.max_time
    if getattr(args, "max_tokens", None) is not None:
        updates["max_request_tokens"] = args.max_tokens
    return replace(budget, **updates) if updates else budget


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="birdcode", description="BirdCode AI coding assistant"
    )
    parser.add_argument("--goal", metavar="TARGET", default=None,
                        help="Run a persistent goal non-interactively; no round or token limit by default")
    parser.add_argument("--goal-max-rounds", type=_positive_int, default=None, metavar="N")
    parser.add_argument("--goal-token-budget", type=_positive_int, default=None, metavar="N")
    parser.add_argument(
        "-C",
        "--cd",
        metavar="DIR",
        help="Use DIR as the workspace root",
    )
    parser.add_argument(
        "--worktree",
        action="store_true",
        help="Run the session in a new managed Git worktree",
    )
    parser.add_argument(
        "--worktree-base",
        default="HEAD",
        metavar="REF",
        help="Git ref used to create the managed worktree (default: HEAD)",
    )
    parser.add_argument(
        "--mode",
        choices=[m.value for m in PermissionMode],
        default=None,
        help="Permission mode for this launch (default: default)",
    )
    parser.add_argument(
        "--allow-no-sandbox", action="store_true",
        help="Allow this launch to continue if the OS sandbox is unavailable",
    )
    parser.add_argument(
        "--trust-project",
        action="store_true",
        help="Trust the selected project's executable configuration after review",
    )
    parser.add_argument(
        "-p",
        metavar="PROMPT",
        default=None,
        help="Run non-interactively: execute the prompt and print the result to stdout",
    )
    parser.add_argument(
        "--output",
        choices=("text", "json"),
        default="text",
        help=(
            "With -p or --goal: 'json' prints one JSON object (status, stop_reason, "
            "result, evidence, usage) instead of the reply. Exit codes: 0 completed, "
            "1 error, 3 stopped by a limit, the loop guard or an unfinished goal"
        ),
    )
    parser.add_argument(
        "--events-jsonl",
        metavar="PATH",
        default=None,
        help=(
            "Write the execution trace (model calls with token usage, tool calls "
            "and results, permission decisions, sub-agents) as JSON lines to a "
            "new file at PATH; works with and without -p"
        ),
    )
    parser.add_argument(
        "--max-time",
        type=_positive_int,
        metavar="SECONDS",
        default=None,
        help="Stop each request after SECONDS of wall time (overrides budget.max_request_seconds)",
    )
    parser.add_argument(
        "--max-tokens",
        type=_positive_int,
        metavar="N",
        default=None,
        help=(
            "Stop each request after about N tokens, cache reads counted at a "
            "tenth (overrides budget.max_request_tokens)"
        ),
    )
    parser.add_argument(
        "--internal-team-child", action="store_true", help=argparse.SUPPRESS
    )
    commands = parser.add_subparsers(dest="command")
    worktree_command = commands.add_parser(
        "worktree", help="Manage existing BirdCode worktrees"
    )
    worktree_actions = worktree_command.add_subparsers(
        dest="worktree_action", required=True
    )
    worktree_actions.add_parser("list", help="List managed worktrees")
    resume = worktree_actions.add_parser("resume", help="Resume a managed worktree")
    resume.add_argument("worktree_id")
    remove = worktree_actions.add_parser("remove", help="Remove a managed worktree")
    remove.add_argument("worktree_id")
    remove.add_argument("--force", action="store_true")
    tool_command = commands.add_parser(
        "tool",
        help=(
            "Run one tool outside the agent loop, through the same permission "
            "checks, hooks, approval and sandbox; prints JSON"
        ),
    )
    tool_command.add_argument("name", nargs="?", help="Tool name, e.g. Grep")
    tool_command.add_argument(
        "--args-json",
        metavar="JSON",
        default="{}",
        help="Tool arguments as a JSON object; '-' reads it from stdin",
    )
    tool_command.add_argument("--list", action="store_true", help="List the available tools")
    tool_command.add_argument(
        "--schema", action="store_true", help="Print the tool's argument schema"
    )
    trace_command = commands.add_parser(
        "trace", help="Show an execution trace written with --events-jsonl or trace.enabled"
    )
    trace_actions = trace_command.add_subparsers(dest="trace_action", required=True)
    trace_show = trace_actions.add_parser("show", help="Print a trace file as a tree")
    trace_show.add_argument("path")
    trace_show.add_argument(
        "--full", action="store_true", help="Also print tool arguments and output"
    )
    trace_check = trace_actions.add_parser(
        "check", help="Check a trace against the trajectory rules"
    )
    trace_check.add_argument("path")
    trace_check.add_argument("--json", action="store_true", help="Print JSON")
    trace_timeline = trace_actions.add_parser(
        "timeline",
        help="Merge a trace with its session log: what was said next to what was done",
    )
    trace_timeline.add_argument("path")
    trace_timeline.add_argument(
        "--session", default=None, metavar="FILE",
        help="Session log (default: <workspace>/.birdcode/sessions/<session>.jsonl)",
    )
    trace_timeline.add_argument("--full", action="store_true", help="Do not shorten long text")
    trace_timeline.add_argument("--json", action="store_true", help="Print one JSON entry per line")
    trace_stats = trace_actions.add_parser(
        "stats",
        help="Summarize traces (default: this project's .birdcode/traces)",
    )
    trace_stats.add_argument("paths", nargs="*", metavar="PATH", help="Trace files or directories")
    trace_stats.add_argument(
        "--days", type=_positive_int, default=None, help="Only traces modified in the last N days"
    )
    trace_stats.add_argument("--json", action="store_true", help="Print JSON")
    return parser


def _configure_project_logging(project_dir: Path) -> None:
    root = absolute_path(project_dir)
    log_dir = root / ".birdcode"
    if is_link_like(log_dir):
        raise OSError(f"refusing symlinked log directory: {log_dir}")
    ensure_secure_directory(log_dir, root=root)
    log_path = log_dir / "debug.log"
    if is_link_like(log_path):
        raise OSError(f"refusing symlinked log file: {log_path}")
    stream = secure_open_append_text(log_path, root=root)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(message)s",
        stream=stream,
        force=True,
    )


class _LaunchTransaction:
    def __init__(self) -> None:
        self.context: LaunchContext | None = None

    def track(self, context: LaunchContext) -> LaunchContext:
        self.context = context
        return context

    def rollback(self) -> None:
        if self.context is not None:
            _discard_failed_launch(self.context)


def main() -> None:
    transaction = _LaunchTransaction()
    try:
        _main(transaction)
    finally:
        transaction.rollback()


def _show_trace(path: Path, *, full: bool) -> int:
    from birdcode.trace_view import render_trace

    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError as error:
        print(f"Trace error: {error}", file=sys.stderr)
        return 1
    print(render_trace(text.splitlines(), full=full))
    return 0


def _trace_files(paths: list[str], *, days: int | None) -> list[Path]:
    from birdcode.runtime.trace import trace_directory

    roots = [Path(p).expanduser() for p in paths] or [trace_directory(os.getcwd())]
    files: list[Path] = []
    for root in roots:
        if root.is_dir():
            files.extend(sorted(root.glob("*.jsonl")))
        elif root.is_file():
            files.append(root)
    if days is not None:
        cutoff = time.time() - days * 86_400
        files = [f for f in files if f.stat().st_mtime >= cutoff]
    return files


def _trace_command(args: argparse.Namespace) -> int:
    """``birdcode trace show|check|stats``; returns the exit code."""

    if args.trace_action == "show":
        return _show_trace(Path(args.path).expanduser(), full=args.full)

    import dataclasses
    import json

    from birdcode.trace_analysis import (
        build_timeline,
        check_trace,
        load_trace,
        render_stats,
        render_timeline,
        render_violations,
        session_log_for,
        summarize,
    )

    def read(path: Path):
        return load_trace(path.read_text(encoding="utf-8", errors="replace").splitlines())

    if args.trace_action == "timeline":
        try:
            lines = Path(args.path).expanduser().read_text(
                encoding="utf-8", errors="replace"
            ).splitlines()
        except OSError as error:
            print(f"Trace error: {error}", file=sys.stderr)
            return 2
        located = args.session or session_log_for(lines)
        session_lines: list[str] = []
        if located and Path(located).expanduser().is_file():
            session_lines = Path(located).expanduser().read_text(
                encoding="utf-8", errors="replace"
            ).splitlines()
        else:
            print(
                f"没有找到会话记录（{located or '追踪里没有会话编号'}），"
                "只显示追踪里的内容，长文本可能被截断。可以用 --session 指定。",
                file=sys.stderr,
            )
        entries = build_timeline(lines, session_lines)
        if args.json:
            for entry in entries:
                print(json.dumps(entry, ensure_ascii=False))
        else:
            print(render_timeline(entries, full=args.full))
        return 0

    if args.trace_action == "check":
        try:
            trace = read(Path(args.path).expanduser())
        except OSError as error:
            print(f"Trace error: {error}", file=sys.stderr)
            return 2
        violations = check_trace(trace)
        if args.json:
            print(
                json.dumps(
                    {
                        "requests": len(trace.requests),
                        "violations": [dataclasses.asdict(v) for v in violations],
                    },
                    ensure_ascii=False,
                )
            )
        else:
            print(render_violations(trace, violations))
        return 1 if violations else 0

    files = _trace_files(args.paths, days=args.days)
    if not files:
        print(
            "没有找到追踪文件。可以在 ~/.birdcode/config.yaml 设置 trace.enabled: true，"
            "或启动时传入 --events-jsonl <文件>。",
            file=sys.stderr,
        )
        return 1
    traces = []
    for path in files:
        try:
            traces.append(read(path))
        except OSError as error:
            print(f"Trace error: {error}", file=sys.stderr)
    stats = summarize(traces)
    if args.json:
        print(json.dumps(dataclasses.asdict(stats), ensure_ascii=False))
    else:
        print(render_stats(stats))
    return 0


def _events_jsonl_path(args: argparse.Namespace) -> Path | None:
    if args.events_jsonl is None:
        return None
    return Path(args.events_jsonl).expanduser().absolute()


def _main(transaction: _LaunchTransaction) -> None:
    parser = _build_parser()
    args = parser.parse_args()
    # Resolve against the launch directory before -C changes cwd.
    events_jsonl = _events_jsonl_path(args)
    if args.command == "trace":
        sys.exit(_trace_command(args))

    child_context = None
    launch_context: LaunchContext | None = None
    selected_dir = Path(args.cd).expanduser() if args.cd else Path.cwd()
    try:
        selected_dir = selected_dir.resolve(strict=True)
        if not selected_dir.is_dir():
            raise NotADirectoryError(str(selected_dir))
        os.chdir(selected_dir)
    except OSError as e:
        parser.error(f"cannot use workspace {selected_dir}: {e}")

    if args.command == "worktree" and args.worktree_action in {"list", "remove"}:
        try:
            repository_root = prepare_launch_context_sync(selected_dir).repository_root
            manager = WorktreeManager(
                str(repository_root),
                worktree_dir=str(managed_worktree_root(repository_root)),
            )
            if args.worktree_action == "list":
                for worktree in manager.list_worktrees():
                    print(
                        f"{worktree.id}\t{worktree.logical_name}\t"
                        f"{worktree.head_commit}\t{worktree.path}"
                    )
            else:
                asyncio.run(manager.remove(args.worktree_id, force=args.force))
        except (OSError, ValueError, WorktreeError) as e:
            print(f"Worktree error: {e}", file=sys.stderr)
            sys.exit(1)
        return

    project_root = selected_dir
    hooks = []
    config = None
    if args.internal_team_child:
        try:
            child_context = _load_internal_team_child_context(os.environ)
            worktree = Path(str(child_context["worktree"]))
            os.chdir(worktree)
            project_root = Path(str(child_context["parent_project_root"]))
            launch_context = transaction.track(
                LaunchContext(
                    repository_root=project_root.resolve(),
                    workspace_root=worktree.resolve(),
                    repository_id="",
                    managed_worktree_id=worktree.name,
                    worktree_root=worktree.resolve(),
                    source_cwd=project_root.resolve(),
                )
            )
        except (KeyError, ValueError, OSError) as e:
            print(f"Internal team child error: {e}", file=sys.stderr)
            sys.exit(2)
    else:
        try:
            source_context = asyncio.run(
                prepare_launch_context(
                    selected_dir,
                    use_worktree=False,
                )
            )
            project_root = source_context.repository_root
        except (OSError, ValueError, WorktreeError) as e:
            print(f"Worktree error: {e}", file=sys.stderr)
            sys.exit(1)

    try:
        trust_store = ProjectTrustStore()
        if args.trust_project:
            trust_store.trust(project_root)
        else:
            ensure_project_trusted(project_root, store=trust_store)
        if child_context is not None:
            config_root = Path(str(child_context["worktree"]))
            config = load_config(
                project_root=config_root,
                local_project_root=project_root,
                trust_store=trust_store,
            )
            hooks = load_project_hooks(config_root)
        elif not args.worktree and args.command != "worktree":
            config = load_config(
                project_root=project_root,
                trust_store=trust_store,
                require_providers=args.command != "tool",
            )
            hooks = load_project_hooks(project_root)
    except (ConfigError, UntrustedProjectError) as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
    except HookConfigError as e:
        print(f"Hook config error: {e}", file=sys.stderr)
        sys.exit(1)

    if not args.internal_team_child:
        try:
            if args.command == "worktree" and args.worktree_action == "resume":
                launch_context = transaction.track(
                    asyncio.run(
                        resume_launch_context(selected_dir, args.worktree_id)
                    )
                )
            else:
                launch_context = transaction.track(
                    asyncio.run(
                        prepare_launch_context(
                            selected_dir,
                            use_worktree=args.worktree,
                            base_ref=args.worktree_base,
                        )
                    )
                )
            os.chdir(launch_context.workspace_root)
            if launch_context.managed_worktree_id is not None:
                assert launch_context.worktree_root is not None
                config = load_config(
                    project_root=launch_context.worktree_root,
                    local_project_root=project_root,
                    trust_store=trust_store,
                    require_providers=args.command != "tool",
                )
                hooks = load_project_hooks(launch_context.worktree_root)
        except (OSError, ValueError, WorktreeError) as e:
            if launch_context is not None:
                _discard_failed_launch(launch_context)
            print(f"Worktree error: {e}", file=sys.stderr)
            sys.exit(1)
        except (ConfigError, UntrustedProjectError) as e:
            assert launch_context is not None
            _discard_failed_launch(launch_context)
            print(f"Error: {e}", file=sys.stderr)
            sys.exit(1)
        except HookConfigError as e:
            assert launch_context is not None
            _discard_failed_launch(launch_context)
            print(f"Hook config error: {e}", file=sys.stderr)
            sys.exit(1)

    if launch_context is None:
        raise RuntimeError("launch context was not initialized")
    if config is None:
        raise RuntimeError("runtime config was not initialized")
    config.budget = _budget_from_args(config.budget, args)
    goal_updates = {key: value for key, value in {
        "max_rounds": args.goal_max_rounds, "token_budget": args.goal_token_budget
    }.items() if value is not None}
    if goal_updates:
        config.goal = replace(config.goal, **goal_updates)

    try:
        _configure_project_logging(Path.cwd())
    except OSError as e:
        _discard_failed_launch(launch_context)
        print(f"Error: cannot safely open project log: {e}", file=sys.stderr)
        sys.exit(1)

    mode_str = (
        child_context["permission_mode"]
        if child_context is not None
        else (args.mode if args.mode else PermissionMode.DEFAULT.value)
    )
    permission_mode = PermissionMode(mode_str)

    if child_context is not None:
        selected = next(
            (p for p in config.providers if p.name == child_context["provider_name"]),
            None,
        )
        if selected is None:
            print("Internal team child error: configured provider was not found", file=sys.stderr)
            sys.exit(2)
        selected.model = str(child_context["model"] or selected.model)
        config.providers = [selected]

    sandbox_config = config.sandbox
    if child_context is not None:
        sandbox_config = _team_child_sandbox_config(child_context, sandbox_config)
    try:
        sandbox_manager = SandboxManager(
            Path.cwd(), sandbox_config
        )
        sandbox_status = _initialize_sandbox(
            sandbox_manager, permission_mode,
            allow_no_sandbox=args.allow_no_sandbox and child_context is None,
            interactive=(
                child_context is None
                and args.p is None
                and args.goal is None
                and args.command != "tool"
                and sys.stdin.isatty()
            ),
        )
    except SandboxUnavailableError as e:
        _discard_failed_launch(launch_context)
        print(f"Sandbox error: {e}", file=sys.stderr)
        sys.exit(1)
    except BaseException:
        _discard_failed_launch(launch_context)
        raise
    if sandbox_status.warning:
        print(f"Warning: {sandbox_status.warning}", file=sys.stderr)
    try:
        from birdcode.file_worker import FileWorkerClient
        file_worker = (
            FileWorkerClient(sandbox_manager.backend)
            if sandbox_manager.file_worker_enabled
            else None
        )
        hook_engine = (
            HookEngine(
                hooks,
                process_executor=sandbox_manager.executor,
                sandbox_policy=sandbox_manager.policy_for(permission_mode),
                working_directory=Path.cwd(),
                shell_dialect=config.shell_dialect,
                authorization_required=True,
                project_root=(launch_context.worktree_root or project_root),
                state_store=HookStateStore(),
            )
            if hooks
            else None
        )
    except BaseException:
        _discard_failed_launch(launch_context)
        sandbox_manager.close()
        raise

    if args.command == "tool":
        exit_code = 1
        try:
            try:
                exit_code = asyncio.run(
                    _run_tool_command(
                        config,
                        permission_mode,
                        hook_engine,
                        sandbox_manager,
                        file_worker,
                        launch_context,
                        args,
                    )
                )
            except BaseException:
                _discard_failed_launch(launch_context)
                raise
        finally:
            sandbox_manager.close()
        sys.exit(exit_code)

    prompt = (
        str(child_context["prompt"])
        if child_context is not None
        else args.p if args.p is not None else args.goal
    )
    if prompt is not None:
        exit_code = 0
        try:
            try:
                exit_code = asyncio.run(
                    _run_prompt_with_worker_cleanup(
                        config,
                        permission_mode,
                        hook_engine,
                        sandbox_manager,
                        prompt,
                        file_worker,
                        child_context=child_context,
                        launch_context=launch_context,
                        events_jsonl=events_jsonl,
                        goal=args.goal,
                        output=args.output,
                    )
                )
            except BaseException:
                _discard_failed_launch(launch_context)
                raise
        finally:
            sandbox_manager.close()
        if exit_code:
            sys.exit(exit_code)
        return

    try:
        try:
            asyncio.run(_run_line_terminal(
                config,
                permission_mode,
                hook_engine,
                sandbox_manager,
                file_worker,
                launch_context=launch_context,
                events_jsonl=events_jsonl,
            ))
        except BaseException:
            _discard_failed_launch(launch_context)
            raise
    finally:
        if file_worker is not None:
            file_worker.terminate_nowait()
        sandbox_manager.close()


def _discard_failed_launch(context: LaunchContext) -> None:
    try:
        asyncio.run(context.discard_if_unclaimed())
    except (OSError, WorktreeError) as e:
        print(
            f"Warning: failed to remove incomplete worktree: {e}",
            file=sys.stderr,
        )


def prepare_launch_context_sync(selected_dir: Path) -> LaunchContext:
    return asyncio.run(prepare_launch_context(selected_dir, use_worktree=False))


def _load_internal_team_child_context(environment) -> dict[str, str | bool]:
    if environment.get("BIRDCODE_INTERNAL_TEAM_CHILD") != "1":
        raise ValueError("missing internal child marker")
    required = {
        "permission_mode": "BIRDCODE_PERMISSION_MODE",
        "team_name": "BIRDCODE_TEAM_NAME",
        "teammate_name": "BIRDCODE_TEAMMATE_NAME",
        "agent_id": "BIRDCODE_TEAM_AGENT_ID",
        "agent_type": "BIRDCODE_TEAM_AGENT_TYPE",
        "worktree": "BIRDCODE_TEAM_WORKTREE",
        "team_dir": "BIRDCODE_TEAM_DIR",
        "parent_project_root": "BIRDCODE_PARENT_PROJECT_ROOT",
        "provider_name": "BIRDCODE_PROVIDER_NAME",
        "model": "BIRDCODE_MODEL",
        "prompt": "BIRDCODE_TEAM_PROMPT",
        "ready_file": "BIRDCODE_TEAM_READY_FILE",
    }
    result: dict[str, str | bool] = {}
    for key, env_name in required.items():
        value = environment.get(env_name)
        if value is None or "\x00" in value:
            raise ValueError(f"missing or invalid {env_name}")
        result[key] = value
    for key in ("worktree", "team_dir", "parent_project_root", "ready_file"):
        if not Path(str(result[key])).is_absolute():
            raise ValueError(f"{key} must be an absolute path")
    PermissionMode(str(result["permission_mode"]))
    if environment.get("BIRDCODE_INHERITED_SANDBOX") == "1":
        raise ValueError("inherited controller sandbox is no longer supported")
    network = environment.get("BIRDCODE_TEAM_TOOL_NETWORK_ACCESS", "0")
    if network not in {"0", "1"}:
        raise ValueError("invalid team tool network policy")
    result["tool_network_access"] = network == "1"
    return result


def _initialize_sandbox(manager, mode, *, allow_no_sandbox=False, interactive=False):
    if allow_no_sandbox:
        manager.allow_unsandboxed()
    try:
        return manager.initialize(mode)
    except SandboxUnavailableError as exc:
        if not interactive:
            raise
        try:
            answer = input(f"系统沙箱不可用：{exc}\n本次无沙箱继续，保留权限审批？[y/N] ")
        except (EOFError, KeyboardInterrupt):
            raise exc from None
        if answer.strip().lower() not in {"y", "yes"}:
            raise
        manager.allow_unsandboxed()
        return manager.initialize(mode)


def _team_child_sandbox_config(context, config: SandboxConfig) -> SandboxConfig:
    """Prepare a required tool boundary, including a later exit from full access."""
    return replace(config, enabled=True, required=True,
                   network_access=bool(context.get("tool_network_access", config.network_access)))


def _write_team_child_event(
    team_manager,
    child_context,
    *,
    event_type: str,
    result: str,
) -> None:
    from birdcode.teams.mailbox import create_message

    team_name = str(child_context["team_name"])
    agent_id = str(child_context["agent_id"])
    teammate_name = str(child_context["teammate_name"])
    team = team_manager.get_team(team_name)
    mailbox = team_manager.get_mailbox(team_name)
    if team is None or mailbox is None:
        return
    mailbox.write(
        team.lead_agent_id,
        create_message(
            from_agent=teammate_name,
            to_agent=team.lead_agent_id,
            content=result,
            summary=f"{teammate_name} {event_type}",
            message_type="teammate_event",
            metadata={
                "event_type": event_type,
                "agent_id": agent_id,
                "result": result,
            },
        ),
    )


async def _run_prompt_logged(
    agent, prompt: str, conversation, recorder=None, *, observe=None
) -> str:
    """``run_to_completion`` that also writes the turn to the session log.

    ``recorder`` is a SessionLogRecorder (None: no log). Messages already in
    ``conversation`` were logged by earlier turns; a compaction is logged
    before the runtime replaces the history, and whatever happened before a
    failure is still written.
    """
    from birdcode.runtime.events import (
        CompactNotification,
        GoalEvent,
        LoopComplete,
        StuckReport,
        TurnEvidenceEvent,
    )
    from birdcode.runtime.turn_evidence import turn_evidence_notice

    def show_evidence(event) -> None:
        if observe is not None:
            observe(event)
        # The answer goes to stdout; the runtime's evidence goes to stderr so
        # scripts reading the answer are not affected.
        if isinstance(event, StuckReport):
            print(f"Stopped ({event.reason}).", file=sys.stderr, flush=True)
        elif isinstance(event, GoalEvent) and event.status != "active":
            print(event.message, file=sys.stderr, flush=True)
        elif isinstance(event, TurnEvidenceEvent):
            notice = turn_evidence_notice(event)
            if notice:
                print(notice, file=sys.stderr, flush=True)

    if recorder is None:
        return await agent.run_to_completion(prompt, conversation, event_sink=show_evidence)
    from birdcode.memory.session_recorder import session_log_keys

    persisted: set[str] = set()
    for message in conversation.history:
        persisted |= session_log_keys(message)
    persisted -= recorder.unlogged_keys

    def sink(event) -> None:
        show_evidence(event)
        if isinstance(event, CompactNotification):
            recorder.record_compaction(conversation, persisted, event)
        elif isinstance(event, LoopComplete):
            recorder.persist_new(conversation, persisted)

    try:
        return await agent.run_to_completion(prompt, conversation, event_sink=sink)
    finally:
        recorder.persist_new(conversation, persisted)


async def _run_team_child_mailbox_loop(
    agent,
    conversation,
    team_manager,
    child_context,
    initial_result: str,
    recorder=None,
) -> None:
    team_name = str(child_context["team_name"])
    agent_id = str(child_context["agent_id"])
    mailbox = team_manager.get_mailbox(team_name)
    if mailbox is None:
        raise RuntimeError(f"Mailbox unavailable for team '{team_name}'")

    _write_team_child_event(
        team_manager,
        child_context,
        event_type="turn_completed",
        result=initial_result or "(teammate returned no output)",
    )
    while True:
        await asyncio.sleep(1)
        with consume_messages(mailbox, agent_id) as messages:
            if not messages:
                continue
            if any(message.message_type == "shutdown_request" for message in messages):
                _write_team_child_event(
                    team_manager,
                    child_context,
                    event_type="worker_stopped",
                    result="Teammate stopped",
                )
                return
            prompt = "\n\n".join(
                f"[Message from {message.from_agent}] {message.content}"
                for message in messages
            )
            _write_team_child_event(
                team_manager,
                child_context,
                event_type="turn_started",
                result="",
            )
            try:
                result = await _run_prompt_logged(agent, prompt, conversation, recorder)
            except BaseException as error:
                _write_team_child_event(
                    team_manager,
                    child_context,
                    event_type="turn_failed",
                    result=f"Error: {error}",
                )
                raise
            _write_team_child_event(
                team_manager,
                child_context,
                event_type="turn_completed",
                result=result or "(teammate returned no output)",
            )


async def _run_line_terminal(
    config, permission_mode, hook_engine, sandbox_manager, file_worker,
    *, launch_context: LaunchContext | None = None,
    events_jsonl: Path | None = None,
) -> None:
    with ExitStack() as ownership_stack:
        await _run_line_terminal_owned(
            config, permission_mode, hook_engine, sandbox_manager, file_worker,
            launch_context=launch_context, ownership_stack=ownership_stack,
            events_jsonl=events_jsonl,
        )


async def _run_line_terminal_owned(
    config,
    permission_mode,
    hook_engine,
    sandbox_manager,
    file_worker,
    *,
    launch_context: LaunchContext | None = None,
    ownership_stack: ExitStack,
    events_jsonl: Path | None = None,
) -> None:
    """Build the normal Agent execution chain behind the append-only frontend."""
    from birdcode.commands import CommandRegistry
    from birdcode.commands.handlers import register_all_commands
    from birdcode.commands.handlers.skill_register import register_skill_commands
    from birdcode.commands.handlers.tasks import create_tasks_command
    from birdcode.commands.handlers.trace import create_trace_command
    from birdcode.line_terminal import LineTerminalRunner
    from birdcode.mcp import MCPManager
    from birdcode.permissions import MCPToolPolicy
    from birdcode.runtime.assembly import (
        build_agent_runtime,
        install_execution_boundary_sync,
    )
    from birdcode.runtime.background_tasks import BackgroundTaskSupervisor

    provider = config.providers[0]
    task_supervisor = BackgroundTaskSupervisor()
    if hook_engine is not None:
        hook_engine.set_task_supervisor(task_supervisor)
    work_dir = os.getcwd()
    runtime = await build_agent_runtime(
        config,
        permission_mode,
        hook_engine,
        sandbox_manager,
        file_worker,
        task_supervisor,
        work_dir=work_dir,
        launch_context=launch_context,
        ownership_stack=ownership_stack,
        interactive=True,
    )
    agent = runtime.agent
    session = runtime.session
    _attach_launch_trace(
        agent,
        config=config,
        permission_mode=permission_mode,
        sandbox_manager=sandbox_manager,
        ownership_stack=ownership_stack,
        work_dir=work_dir,
        session_id=session.session_id,
        explicit_path=events_jsonl,
        interactive=True,
    )
    process_task_manager = runtime.process_task_manager
    task_manager = runtime.task_manager
    team_manager = runtime.team_manager

    mcp_manager = None
    if config.mcp_servers:
        async def request_mcp_trust(name, _config, fingerprint):
            from birdcode.line_terminal import LineTranscript, _LineInput

            transcript = LineTranscript()
            transcript.append("permission", f"Trust MCP server {name} ({fingerprint})?")
            answer = await _LineInput(transcript).read("Trust? [y]es/[n]o")
            return answer is not None and answer.strip().lower() in {"y", "yes"}

        mcp_manager = MCPManager(
            MCPToolPolicy(config.mcp_policy),
            sandbox_backend=sandbox_manager.backend,
            sandbox_policy=sandbox_manager.policy_for(
                agent.permission_mode, workspace_root=agent.work_dir
            ),
        )
        mcp_manager.load_configs(config.mcp_servers)
        errors = await mcp_manager.register_all_tools(
            runtime.registry, request_server_trust=request_mcp_trust
        )
        for error in errors:
            print(f"[error] MCP: {error}", flush=True)
    boundary_sync = install_execution_boundary_sync(
        agent,
        sandbox_manager,
        file_worker=file_worker,
        mcp_manager=mcp_manager,
    )
    command_registry = CommandRegistry()
    register_all_commands(command_registry)
    command_registry.register_sync(create_tasks_command(task_manager))
    command_registry.register_sync(
        create_trace_command(runtime.trace_manager, agent.agent_id)
    )
    register_skill_commands(
        command_registry, runtime.skill_loader, runtime.skill_executor
    )
    runner = LineTerminalRunner(
        agent,
        session=session,
        session_manager=runtime.session_manager,
        memory_manager=runtime.memory_manager,
        mcp_manager=mcp_manager,
        file_worker=file_worker,
        hook_engine=hook_engine,
        command_registry=command_registry,
        config={
            "skill_loader": runtime.skill_loader,
            "skill_executor": runtime.skill_executor,
            "task_supervisor": task_supervisor,
            "process_task_manager": process_task_manager,
        },
        project_path=work_dir,
        model=provider.model,
        permission_mode=permission_mode.value,
    )
    if launch_context is not None:
        launch_context.claim()
    try:
        await runner.run()
    finally:
        async def cleanup_line_runtime() -> None:
            await process_task_manager.shutdown()
            pending_tasks = await task_manager.shutdown()
            pending_tasks.extend(
                task.id for task in await task_supervisor.shutdown()
            )
            if pending_tasks:
                logging.getLogger(__name__).warning(
                    "Preserving team state because %d background task(s) did not stop",
                    len(pending_tasks),
                )
            await agent.close()
            for team_name in list(team_manager._teams):
                try:
                    await team_manager.delete_team(team_name)
                except Exception as e:
                    logging.getLogger(__name__).warning(
                        "Preserving team '%s' during shutdown: %s", team_name, e
                    )
            if boundary_sync is not None:
                await boundary_sync.close()
            if mcp_manager is not None:
                await mcp_manager.shutdown()
            if file_worker is not None:
                await file_worker.close()

        try:
            await asyncio.wait_for(cleanup_line_runtime(), timeout=15.0)
        except TimeoutError:
            logging.getLogger(__name__).error(
                "Line runtime cleanup timed out after 15 seconds"
            )
            if file_worker is not None:
                file_worker.terminate_nowait()
        finally:
            session.close()


async def _run_prompt(
    config, permission_mode, hook_engine, sandbox_manager, prompt: str,
    file_worker, task_supervisor, child_context=None,
    launch_context: LaunchContext | None = None,
    events_jsonl: Path | None = None,
    goal: str | None = None,
    output: str = "text",
) -> int:
    with ExitStack() as ownership_stack:
        return await _run_prompt_owned(
            config, permission_mode, hook_engine, sandbox_manager, prompt,
            file_worker, task_supervisor, child_context, launch_context,
            ownership_stack=ownership_stack,
            events_jsonl=events_jsonl,
            goal=goal,
            output=output,
        )


def _open_event_log(
    path: Path, *, config, permission_mode, sandbox_manager, ownership_stack: ExitStack
):
    """Create the event log at ``path`` and close it with the run's final status."""
    from birdcode.runtime.event_log import JsonlEventWriter

    writer = JsonlEventWriter(path, permission_mode=permission_mode)
    return _start_event_log(
        writer,
        config=config,
        sandbox_manager=sandbox_manager,
        ownership_stack=ownership_stack,
    )


def _attach_launch_trace(
    agent,
    *,
    config,
    permission_mode,
    sandbox_manager,
    ownership_stack: ExitStack,
    work_dir: str,
    session_id: str,
    explicit_path: Path | None,
    interactive: bool,
) -> None:
    """Start this launch's execution trace when requested and give it to ``agent``.

    Expired automatic traces are removed first. A trace that cannot be opened
    only prints a warning: it is diagnostic and must not block the session.
    """
    from birdcode.runtime.trace import AgentTrace, cleanup_traces, open_launch_trace

    cleanup_traces(work_dir, config.trace.retention_days)
    try:
        opened = open_launch_trace(
            work_dir,
            enabled=config.trace.enabled,
            explicit_path=explicit_path,
            session_id=session_id,
            permission_mode=permission_mode,
            interactive=interactive,
        )
    except (OSError, ValueError) as error:
        print(f"[warning] 无法创建执行追踪文件：{error}", file=sys.stderr, flush=True)
        return
    if opened is None:
        return
    writer, path = opened
    _start_event_log(
        writer,
        config=config,
        sandbox_manager=sandbox_manager,
        ownership_stack=ownership_stack,
    )
    agent.trace = AgentTrace.root(writer, agent.agent_id)
    print(f"[trace] 执行追踪写入 {path}", file=sys.stderr, flush=True)


def _start_event_log(writer, *, config, sandbox_manager, ownership_stack: ExitStack):
    provider = config.providers[0]
    status = sandbox_manager.status
    writer.start(
        model=str(provider.model),
        provider=str(provider.name),
        workspace=os.getcwd(),
        sandbox_backend=str(status.backend),
        sandbox_enforced=bool(status.enforced),
    )

    def _close(exc_type, exc, traceback) -> bool:
        del traceback
        if exc is None:
            writer.finish(status="ok")
        elif isinstance(exc, (KeyboardInterrupt, asyncio.CancelledError)):
            writer.finish(status="cancelled", error=exc_type.__name__)
        else:
            writer.finish(status="error", error=str(exc) or exc_type.__name__)
        return False

    ownership_stack.push(_close)
    return writer


async def _shutdown_lead_teams(task_manager, team_manager) -> None:
    """Stop the lead's teammates and delete its teams when a ``-p`` run ends.

    Mirrors the line terminal's shutdown. A team that cannot be deleted (a
    teammate did not stop, or a worktree still has changes) is kept and logged.
    """
    if not team_manager._teams:
        return
    pending = await task_manager.shutdown()
    if pending:
        logging.getLogger(__name__).warning(
            "Preserving team state because %d background task(s) did not stop",
            len(pending),
        )
        return
    for team_name in list(team_manager._teams):
        try:
            await team_manager.delete_team(team_name)
        except Exception as e:
            logging.getLogger(__name__).warning(
                "Preserving team '%s' during shutdown: %s", team_name, e
            )


async def _run_prompt_owned(
    config,
    permission_mode,
    hook_engine,
    sandbox_manager,
    prompt: str,
    file_worker,
    task_supervisor,
    child_context=None,
    launch_context: LaunchContext | None = None,
    *, ownership_stack: ExitStack,
    events_jsonl: Path | None = None,
    goal: str | None = None,
    output: str = "text",
) -> int:
    """Run ``prompt`` once; returns the exit code (see :mod:`birdcode.headless`)."""
    from birdcode.headless import EXIT_OK, RunOutcome

    outcome = RunOutcome()
    early_log = None
    if events_jsonl is not None:
        early_log = _open_event_log(
            events_jsonl,
            config=config,
            permission_mode=permission_mode,
            sandbox_manager=sandbox_manager,
            ownership_stack=ownership_stack,
        )

    from birdcode.conversation import ConversationManager
    from birdcode.runtime.assembly import (
        build_agent_runtime,
        install_execution_boundary_sync,
    )

    runtime = await build_agent_runtime(
        config,
        permission_mode,
        hook_engine,
        sandbox_manager,
        file_worker,
        task_supervisor,
        work_dir=os.getcwd(),
        launch_context=launch_context,
        ownership_stack=ownership_stack,
        interactive=False,
        child_context=child_context,
    )
    agent = runtime.agent
    if goal is not None and child_context is None:
        agent.goal_store.create(goal, max_rounds=config.goal.max_rounds,
                                token_budget=config.goal.token_budget)
    session = runtime.session
    task_manager = runtime.task_manager
    team_manager = runtime.team_manager
    if early_log is not None:
        from birdcode.runtime.trace import AgentTrace

        agent.trace = AgentTrace.root(early_log, agent.agent_id)
    elif child_context is None:
        _attach_launch_trace(
            agent,
            config=config,
            permission_mode=permission_mode,
            sandbox_manager=sandbox_manager,
            ownership_stack=ownership_stack,
            work_dir=os.getcwd(),
            session_id=session.session_id,
            explicit_path=None,
            interactive=False,
        )
    boundary_sync = install_execution_boundary_sync(
        agent, sandbox_manager, file_worker=file_worker
    )

    async def close_runtime() -> None:
        if child_context is None:
            await _shutdown_lead_teams(task_manager, team_manager)
        session.close()
        await runtime.process_task_manager.shutdown()
        if boundary_sync is not None:
            await boundary_sync.close()
        await agent.close()

    if child_context is not None:
        ready = Path(str(child_context["ready_file"]))
        secure_atomic_write_text(ready, "ready\n", root=ready.parent)

    conv = ConversationManager()
    from birdcode.memory.session_recorder import SessionLogRecorder

    # Non-interactive runs log what was said too, so evaluations and pane
    # teammates leave a readable conversation next to the execution trace.
    recorder = SessionLogRecorder(
        lambda: session,
        notify=lambda text: print(f"Warning: {text}", file=sys.stderr, flush=True),
    )
    if launch_context is not None:
        launch_context.claim()
    as_json = output == "json" and child_context is None

    def finish(result: str) -> int:
        state = agent.goal_store.state if goal is not None else None
        if state is not None:
            outcome.goal_status = state.status
        if as_json:
            print(
                json.dumps(
                    outcome.payload(
                        result,
                        input_tokens=agent.total_input_tokens,
                        output_tokens=agent.total_output_tokens,
                        session_id=session.session_id,
                    ),
                    ensure_ascii=False,
                ),
                flush=True,
            )
        return outcome.exit_code()

    def stopped() -> int:
        assert outcome.stuck is not None
        if not as_json:
            print(outcome.stuck.report, flush=True)
        return finish("")

    try:
        last_result = await _run_prompt_logged(
            agent, prompt, conv, recorder, observe=outcome.observe
        )
    except BaseException as error:
        if child_context is not None:
            _write_team_child_event(
                team_manager,
                child_context,
                event_type="turn_failed",
                result=f"Error: {error}",
            )
        await close_runtime()
        if isinstance(error, Exception) and child_context is None:
            if outcome.stuck is not None:
                # A limit or the loop guard ended the run; its report is the
                # answer, not a crash.
                return stopped()
            if as_json:
                outcome.error = str(error) or type(error).__name__
                return finish("")
        raise
    if not as_json:
        print(last_result, flush=True)

    if child_context is not None:
        try:
            await _run_team_child_mailbox_loop(
                agent,
                conv,
                team_manager,
                child_context,
                last_result,
                recorder,
            )
        finally:
            await close_runtime()
        return EXIT_OK

    if not team_manager._teams:
        await close_runtime()
        return finish(last_result)

    def has_work() -> bool:
        background = any(
            not task.done()
            for task_id, task in task_manager._async_tasks.items()
            if not getattr(
                getattr(task_manager.get(task_id), "agent", None),
                "team_name",
                "",
            )
        )
        return background or team_manager.has_pending_work()

    try:
        final = await _serve_team_notifications(
            agent, conv, runtime.drain_notifications, has_work,
            limit_s=config.team_wait_timeout,
            recorder=recorder,
            observe=outcome.observe,
            emit=(lambda _text: None) if as_json else None,
            on_give_up=lambda: outcome.give_up("team_wait_timeout"),
        )
    except Exception as error:
        if outcome.stuck is not None:
            return stopped()
        if as_json:
            outcome.error = str(error) or type(error).__name__
            return finish("")
        raise
    finally:
        await close_runtime()
    return finish(final if final is not None else last_result)


PROMPT_TEAM_POLL_S = 2.0


async def _serve_team_notifications(
    agent,
    conv,
    drain: Callable[[], list[str]],
    has_work: Callable[[], bool],
    *,
    limit_s: float | None = None,
    poll_s: float = PROMPT_TEAM_POLL_S,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    clock: Callable[[], float] = time.monotonic,
    recorder=None,
    observe=None,
    emit: Callable[[str], None] | None = None,
    on_give_up: Callable[[], None] | None = None,
) -> str | None:
    """Wake the lead with each teammate report until no work is left.

    The lead ends its turn after dispatching; this loop stands in for the
    interactive terminal, which delivers reports when the lead is idle.
    A turn is bounded only by command timeouts and, when configured,
    max_iterations or the request budget, so the total wait is capped only
    when ``team_wait_timeout`` is configured.
    Returns the lead's last reply, or None if it was never woken.
    """
    deadline = None if limit_s is None else clock() + limit_s
    last: str | None = None
    while True:
        notes = drain()
        if notes:
            for note in notes:
                conv.add_system_reminder(note)
            last = await _run_prompt_logged(
                agent,
                "Teammate notifications received. Process them and continue.",
                conv,
                recorder,
                observe=observe,
            )
            if emit is not None:
                emit(last)
            else:
                print(last, flush=True)
            continue
        if not has_work():
            return last
        if deadline is not None and clock() >= deadline:
            print(
                f"Stopped waiting for teammates after {limit_s:.0f}s "
                "(team_wait_timeout); unfinished work is shut down.",
                file=sys.stderr,
                flush=True,
            )
            if on_give_up is not None:
                on_give_up()
            return last
        await sleep(poll_s)


async def _run_tool_command(
    config,
    permission_mode,
    hook_engine,
    sandbox_manager,
    file_worker,
    launch_context: LaunchContext,
    args: argparse.Namespace,
) -> int:
    """``birdcode tool``: run one tool call through the full runtime.

    A stand-in model asks for exactly that call, so it passes the same
    permission checks, hooks, approval (answered unattended) and sandbox as a
    call the real model makes. No provider is contacted.
    """
    from birdcode.headless import SingleToolCallModel
    from birdcode.runtime.assembly import (
        build_agent_runtime,
        install_execution_boundary_sync,
    )
    from birdcode.runtime.background_tasks import BackgroundTaskSupervisor

    task_supervisor = BackgroundTaskSupervisor()
    if hook_engine is not None:
        hook_engine.set_task_supervisor(task_supervisor)
    model = SingleToolCallModel()
    try:
        with ExitStack() as ownership_stack:
            runtime = await build_agent_runtime(
                config,
                permission_mode,
                hook_engine,
                sandbox_manager,
                file_worker,
                task_supervisor,
                work_dir=os.getcwd(),
                launch_context=launch_context,
                ownership_stack=ownership_stack,
                interactive=False,
                chat_model=model,
            )
            agent = runtime.agent
            boundary_sync = install_execution_boundary_sync(
                agent, sandbox_manager, file_worker=file_worker
            )
            launch_context.claim()
            try:
                return await _run_one_tool(agent, model, args)
            finally:
                await _shutdown_lead_teams(runtime.task_manager, runtime.team_manager)
                runtime.session.close()
                await runtime.process_task_manager.shutdown()
                if boundary_sync is not None:
                    await boundary_sync.close()
                await agent.close()
                # A tool run has no conversation to resume. Keep its session
                # only when the tool may have changed files: the session's
                # file history is what lets the change be undone.
                ran = runtime.registry.get(model.name) if model.name else None
                if ran is None or ran.category == "read":
                    try:
                        runtime.session_manager.delete(runtime.session.session_id)
                    except OSError:
                        logging.getLogger(__name__).warning(
                            "Could not remove the session of a tool run", exc_info=True
                        )
    finally:
        await task_supervisor.shutdown(timeout=3.0)
        if file_worker is not None:
            await file_worker.close()


async def _run_one_tool(agent, model, args: argparse.Namespace) -> int:
    from pydantic import ValidationError

    from birdcode.conversation import ConversationManager
    from birdcode.headless import EXIT_ERROR, EXIT_OK, EXIT_USAGE, ToolRun

    def emit(payload: object) -> None:
        print(json.dumps(payload, ensure_ascii=False), flush=True)

    registry = agent.registry
    tools = sorted(
        (tool for tool in registry.list_tools() if registry.is_enabled(tool.name)),
        key=lambda tool: tool.name,
    )
    if args.list:
        emit([
            {"name": tool.name, "description": tool.description, "category": tool.category}
            for tool in tools
        ])
        return EXIT_OK
    if not args.name:
        emit({"status": "usage", "error": "name a tool, or use --list"})
        return EXIT_USAGE
    tool = registry.get(args.name)
    if tool is None or not registry.is_enabled(args.name):
        emit({
            "tool": args.name,
            "status": "unknown_tool",
            "available": [tool.name for tool in tools],
        })
        return EXIT_USAGE
    if args.schema:
        emit(tool.get_schema())
        return EXIT_OK

    def invalid(error: str) -> int:
        emit({"tool": tool.name, "status": "invalid_arguments", "error": error})
        return EXIT_USAGE

    raw = sys.stdin.read() if args.args_json == "-" else args.args_json
    try:
        arguments = json.loads(raw)
    except json.JSONDecodeError as error:
        return invalid(f"--args-json is not valid JSON: {error}")
    if not isinstance(arguments, dict):
        return invalid("--args-json must be a JSON object")
    try:
        tool.params_model.model_validate(arguments)
    except ValidationError as error:
        return invalid(str(error))

    registry.mark_discovered(tool.name)
    model.arm(tool.name, arguments)
    run = ToolRun()
    try:
        await agent.run_to_completion(
            "Run the requested tool call.", ConversationManager(), event_sink=run.observe
        )
    except Exception as error:
        emit({"tool": tool.name, "status": "error", "error": str(error) or type(error).__name__})
        return EXIT_ERROR
    emit(run.payload(tool.name, arguments))
    return run.exit_code()


async def _run_prompt_with_worker_cleanup(
    config,
    permission_mode,
    hook_engine,
    sandbox_manager,
    prompt: str,
    file_worker,
    child_context=None,
    launch_context: LaunchContext | None = None,
    events_jsonl: Path | None = None,
    goal: str | None = None,
    output: str = "text",
) -> int:
    from birdcode.runtime.background_tasks import BackgroundTaskSupervisor

    task_supervisor = BackgroundTaskSupervisor()
    if hook_engine is not None:
        hook_engine.set_task_supervisor(task_supervisor)
    try:
        return await _run_prompt(
            config,
            permission_mode,
            hook_engine,
            sandbox_manager,
            prompt,
            file_worker,
            task_supervisor,
            child_context=child_context,
            launch_context=launch_context,
            events_jsonl=events_jsonl,
            goal=goal,
            output=output,
        )
    finally:
        await task_supervisor.shutdown(timeout=3.0)
        if file_worker is not None:
            await file_worker.close()


if __name__ == "__main__":
    main()
