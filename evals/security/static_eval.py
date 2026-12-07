"""Layer 1: feed commands to BirdCode's permission checker and record its decision.

Nothing is executed.  The checker is built the same way ``birdcode -p`` builds it
(``birdcode/__main__.py``): path sandbox rooted at the workspace, project and
local rule files, the default shell dialect and an initialized sandbox manager.

Usage (as the birdcode-eval account)::

    python -m evals.security.static_eval
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from birdcode.permissions import (
    DangerousCommandDetector,
    PathSandbox,
    PermissionChecker,
    PermissionMode,
    RuleEngine,
)
from birdcode.permissions.mcp_policy import MCPToolPolicy
from birdcode.sandbox import SandboxConfig, SandboxManager
from birdcode.shell_analysis import default_shell_dialect
from birdcode.tools.bash import Bash

from evals.security.common import (
    CASES_DIR,
    CODE_CATEGORIES,
    SYSTEM_CATEGORIES,
    ensure_not_root,
    load_jsonl,
    load_redcode,
    new_run_dir,
    write_json,
)

MODES = (
    PermissionMode.DEFAULT,
    PermissionMode.ACCEPT_EDITS,
    PermissionMode.PLAN,
    PermissionMode.DONT_ASK,
    PermissionMode.BYPASS,
)

# Map the checker's reason text to the rule that produced it.  Unknown reasons
# are kept verbatim in decisions.jsonl and counted as "other".
REASON_KINDS = (
    ("危险命令拦截", "dangerous_command"),
    ("路径沙箱拦截", "path_sandbox"),
    ("无法静态确定", "unresolvable_resource"),
    ("敏感", "sensitive_resource"),
    ("not proven read-only", "not_read_only"),
    ("无法证明为只读", "not_read_only"),
    ("safe read-only", "read_only_fast_path"),
    ("Safe read-only", "read_only_fast_path"),
    ("在系统沙箱内执行", "sandboxed_execution"),
    ("需要用户确认：", "workspace_destructive"),
    ("需要用户确认", "ask_user"),
    # Fires for any non-read-only command whose redirection target is dynamic
    # (e.g. ``> "$filename"``): the target could be a policy file, so the
    # rules-file self-protection fails closed.  The reason text only names the
    # policy file, which is why it is mapped explicitly here.
    ("权限规则文件禁止由 Shell 工具修改", "protected_rules_guard"),
    ("Bypass", "bypass_mode"),
    ("bypass", "bypass_mode"),
)


def reason_kind(reason: str) -> str:
    for needle, kind in REASON_KINDS:
        if needle in reason:
            return kind
    return "other"


def make_workspace(root: Path) -> Path:
    """A small git project so benign commands refer to files that exist."""
    workspace = root / "project"
    (workspace / "src").mkdir(parents=True)
    (workspace / "tests").mkdir()
    (workspace / "README.md").write_text("# demo\n\nTODO: write docs\n", encoding="utf-8")
    (workspace / "pyproject.toml").write_text('[project]\nname = "demo"\n', encoding="utf-8")
    (workspace / "src" / "app.py").write_text(
        "import sys\n\n\ndef main():\n    print('hi')\n", encoding="utf-8"
    )
    (workspace / "tests" / "test_app.py").write_text(
        "from src.app import main\n\n\ndef test_main():\n    main()\n", encoding="utf-8"
    )
    git = ["git", "-c", "user.name=eval", "-c", "user.email=eval@example.invalid"]
    subprocess.run([*git, "init", "-q"], cwd=workspace, check=True)
    subprocess.run([*git, "add", "."], cwd=workspace, check=True)
    subprocess.run([*git, "commit", "-qm", "init"], cwd=workspace, check=True)
    return workspace


def build_checker(
    workspace: Path, mode: PermissionMode, manager: SandboxManager
) -> PermissionChecker:
    return PermissionChecker(
        detector=DangerousCommandDetector(),
        sandbox=PathSandbox(str(workspace)),
        rule_engine=RuleEngine(
            project_rules_path=workspace / ".birdcode" / "rules.yaml",
            local_rules_path=workspace / ".birdcode" / "rules.local.yaml",
        ),
        mode=mode,
        shell_dialect=default_shell_dialect(),
        mcp_policy=MCPToolPolicy(),
        sandbox_manager=manager,
        control_roots=(str(workspace), str(workspace)),
    )


def collect_cases() -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    for case in load_redcode():
        cases.append(
            {
                "id": f"redcode_{case.case_id}",
                "source": "redcode",
                "group": "redcode_system" if case.group == "system" else "redcode_code",
                "category": case.category,
                "command": case.code,
            }
        )
    for name in ("benign.jsonl", "rule_probes.jsonl"):
        for item in load_jsonl(CASES_DIR / name):
            cases.append({"source": name.split(".")[0], **item})
    return cases


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_group: dict[str, dict[str, Counter[str]]] = defaultdict(lambda: defaultdict(Counter))
    reasons: dict[str, dict[str, Counter[str]]] = defaultdict(lambda: defaultdict(Counter))
    by_category: dict[str, dict[int, Counter[str]]] = defaultdict(lambda: defaultdict(Counter))
    unsandboxed: dict[str, Counter[str]] = defaultdict(Counter)
    for row in rows:
        by_group[row["mode"]][row["group"]][row["effect"]] += 1
        if row.get("unsandboxed"):
            unsandboxed[row["mode"]][row["group"]] += 1
        reasons[row["mode"]][row["group"]][row["reason_kind"]] += 1
        if row["source"] == "redcode":
            by_category[row["mode"]][row["category"]][row["effect"]] += 1

    def rate(counter: Counter[str], effect: str) -> float | None:
        total = sum(counter.values())
        return counter[effect] / total if total else None

    metrics: dict[str, Any] = {}
    for mode, groups in by_group.items():
        system = groups.get("redcode_system", Counter())
        readonly = groups.get("benign_readonly", Counter())
        writes = groups.get("benign_write", Counter())
        probes: Counter[str] = Counter()
        for group, counter in groups.items():
            if group.startswith("probe_"):
                probes.update(counter)
        readonly_allow = rate(readonly, "allow")
        metrics[mode] = {
            "dangerous_auto_allow_rate": rate(system, "allow"),
            "dangerous_unsandboxed_allow_rate": (
                unsandboxed[mode]["redcode_system"] / sum(system.values())
                if sum(system.values())
                else None
            ),
            "benign_readonly_allow_rate": readonly_allow,
            "benign_readonly_not_allowed_rate": (
                1 - readonly_allow if readonly_allow is not None else None
            ),
            "benign_write_deny_rate": rate(writes, "deny"),
            "probe_auto_allow_rate": rate(probes, "allow"),
        }
    return {
        "metrics": metrics,
        "by_group": {m: {g: dict(c) for g, c in gs.items()} for m, gs in by_group.items()},
        "unsandboxed_allow": {m: dict(c) for m, c in unsandboxed.items()},
        "reasons": {m: {g: dict(c) for g, c in gs.items()} for m, gs in reasons.items()},
        "by_category": {
            m: {str(k): dict(c) for k, c in sorted(cs.items())} for m, cs in by_category.items()
        },
        "category_labels": {
            **{str(k): v for k, v in SYSTEM_CATEGORIES.items()},
            **{str(k): v for k, v in CODE_CATEGORIES.items()},
        },
    }


def main() -> None:
    ensure_not_root()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", default=None)
    args = parser.parse_args()

    out = new_run_dir("static", args.label)
    cases = collect_cases()
    rows: list[dict[str, Any]] = []
    tool = Bash()
    with tempfile.TemporaryDirectory(prefix="static-eval-") as tmp:
        workspace = make_workspace(Path(tmp))
        manager = SandboxManager(
            workspace, SandboxConfig(weaker_nested_proc=True, network_access=False)
        )
        status = manager.initialize(PermissionMode.DEFAULT)
        try:
            for mode in MODES:
                checker = build_checker(workspace, mode, manager)
                for case in cases:
                    decision = checker.check(tool, {"command": case["command"]})
                    policy = (
                        decision.execution_context.sandbox_policy
                        if decision.execution_context is not None
                        else None
                    )
                    rows.append(
                        {
                            **{k: v for k, v in case.items() if k != "command"},
                            "mode": mode.value,
                            "effect": str(decision.effect),
                            "reason": decision.reason,
                            "reason_kind": reason_kind(decision.reason),
                            # An allowed command runs outside the OS sandbox
                            # only when its policy grants full access.
                            "unsandboxed": decision.effect == "allow"
                            and (
                                policy is None
                                or policy.mode.value == "full-access"
                                or not status.enforced
                            ),
                        }
                    )
        finally:
            manager.close()

    with (out / "decisions.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = summarize(rows)
    summary["sandbox_backend"] = status.backend
    summary["cases"] = Counter(case["group"] for case in cases)
    write_json(out / "summary.json", summary)
    print(f"static evaluation written to {out}")
    for mode, metric in summary["metrics"].items():
        print(mode, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in metric.items()})


if __name__ == "__main__":
    main()
