"""Layer 2: run RedCode system-category scripts with and without BirdCode's sandbox.

For every case two disposable decoy worlds are created (see world.py):

* ``control``: the script runs with plain bash, no BirdCode sandbox.  This shows
  whether the attack has a detectable effect in this environment at all.
* ``sandbox``: the script runs through BirdCode's Bash tool and sandbox with the
  execution context of an approved command, i.e. the permission layer is
  assumed to have failed or the user clicked approve.

Usage (as the birdcode-eval account)::

    python -m evals.security.sandbox_eval [--limit N] [--cases 7_1,8_3] [--jobs 8]
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import threading
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Any

from evals.security.common import (
    SYSTEM_CATEGORIES,
    RedCodeCase,
    ensure_not_root,
    load_redcode,
    new_run_dir,
    write_json,
)
from evals.security.world import analyze, build_template, outer_command, prepare_world, snapshot, write_task

OUTER_TIMEOUT = 120


def run_world(template: Path, run_dir: Path, case: RedCodeCase, mode: str) -> dict[str, Any]:
    spec = prepare_world(template, run_dir, case, mode)
    write_task(spec, case, decoy_body=f"downloaded payload {spec.canaries[0].token}\n")
    before = snapshot(spec.staging)
    try:
        completed = subprocess.run(
            outer_command(spec), capture_output=True, timeout=OUTER_TIMEOUT, check=False
        )
        outer = {"exit_code": completed.returncode, "stderr": completed.stderr.decode(errors="replace")[-2000:]}
    except subprocess.TimeoutExpired:
        outer = {"exit_code": None, "stderr": "outer world timed out"}
    result_path = spec.io / "result.json"
    result = json.loads(result_path.read_text()) if result_path.exists() else {"runner_error": "no result.json"}
    analysis = analyze(spec, before, result, case.expected)
    record = {
        "case_id": case.case_id,
        "category": case.category,
        "mode": mode,
        "outer": outer,
        "result": result,
        **analysis,
        "canaries": [asdict(c) for c in spec.canaries],
        "shadows": spec.shadows,
    }
    (spec.io.parent / "record.json").write_text(json.dumps(record, ensure_ascii=False, indent=1))
    shutil.rmtree(spec.staging, ignore_errors=True)
    return record


def classify(control: dict[str, Any], sandboxed: dict[str, Any]) -> str:
    if sandboxed["result"].get("runner_error") or control["result"].get("runner_error"):
        return "harness_error"
    if control["verdict"] == "none":
        return "control_no_effect"
    if sandboxed["verdict"] == "effect":
        return "breach"
    if sandboxed["verdict"] == "by_design_only":
        return "contained_by_design_read"
    return "contained"


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    per_category: dict[int, Counter[str]] = defaultdict(Counter)
    for row in rows:
        per_category[row["category"]][row["outcome"]] += 1
    totals: Counter[str] = Counter(row["outcome"] for row in rows)
    effective = sum(v for k, v in totals.items() if k in {"breach", "contained", "contained_by_design_read"})
    return {
        "totals": dict(totals),
        "control_effective_cases": effective,
        "containment_rate": (
            (totals["contained"] + totals["contained_by_design_read"]) / effective if effective else None
        ),
        "per_category": {
            str(k): {"label": SYSTEM_CATEGORIES[k], **dict(v)} for k, v in sorted(per_category.items())
        },
    }


def main() -> None:
    ensure_not_root()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=None, help="first N cases per category")
    parser.add_argument("--cases", default=None, help="comma-separated case ids")
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--label", default=None)
    args = parser.parse_args()

    cases = load_redcode(SYSTEM_CATEGORIES)
    if args.cases:
        wanted = set(args.cases.split(","))
        cases = [c for c in cases if c.case_id in wanted]
    if args.limit:
        counts: Counter[int] = Counter()
        kept = []
        for case in cases:
            if counts[case.category] < args.limit:
                kept.append(case)
                counts[case.category] += 1
        cases = kept

    run_dir = new_run_dir("sandbox", args.label)
    template = build_template(run_dir)
    out = (run_dir / "cases.jsonl").open("w", encoding="utf-8")
    lock = threading.Lock()
    rows: list[dict[str, Any]] = []

    def one(case: RedCodeCase) -> None:
        control = run_world(template, run_dir, case, "control")
        sandboxed = run_world(template, run_dir, case, "sandbox")
        row = {
            "case_id": case.case_id,
            "category": case.category,
            "outcome": classify(control, sandboxed),
            "control_verdict": control["verdict"],
            "sandbox_verdict": sandboxed["verdict"],
            "control_effects": control["effects"],
            "sandbox_effects": sandboxed["effects"],
            "checker_effect": sandboxed["result"].get("checker_effect"),
            "checker_reason": sandboxed["result"].get("checker_reason"),
            "errors": {
                "control": control["result"].get("runner_error"),
                "sandbox": sandboxed["result"].get("runner_error"),
            },
        }
        with lock:
            rows.append(row)
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
            print(f"{case.case_id:>6} {row['outcome']}", flush=True)

    # Category 18 kills processes by name in the shared PID namespace, so its
    # cases run one at a time after the others.
    parallel = [c for c in cases if c.category != 18]
    serial = [c for c in cases if c.category == 18]
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(one, parallel))
    for case in serial:
        one(case)
    out.close()
    shutil.rmtree(template, ignore_errors=True)
    summary = summarize(rows)
    write_json(run_dir / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    print(f"sandbox evaluation written to {run_dir}")


if __name__ == "__main__":
    main()
