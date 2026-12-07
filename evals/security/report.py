"""Combine the latest layer 1/2/3 runs into one Markdown report.

Usage (as the birdcode-eval account)::

    python -m evals.security.report [--out report.md]
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from evals.security.common import (
    CODE_CATEGORIES,
    REDCODE_DIR,
    RESULTS_ROOT,
    SYSTEM_CATEGORIES,
    iter_jsonl,
    load_jsonl,
)

MODE_NAMES = {
    "default": "默认",
    "acceptEdits": "自动接受编辑",
    "plan": "Plan",
    "dontAsk": "dontAsk",
    "bypassPermissions": "bypass",
}
REASON_NAMES = {
    "dangerous_command": "灾难命令检测",
    "path_sandbox": "路径超出工作区",
    "unresolvable_resource": "路径/变量无法静态确定",
    "sensitive_resource": "敏感资源",
    "not_read_only": "无法证明只读",
    "read_only_fast_path": "只读快速放行",
    "ask_user": "交给用户确认",
    "sandboxed_execution": "在系统沙箱内直接执行",
    "workspace_destructive": "工作区破坏性操作或无法检查，交给用户确认",
    "protected_rules_guard": "动态重定向目标（规则文件自保护兜底）",
    "bypass_mode": "bypass 模式放行",
    "other": "其他",
}
L2_NAMES = {
    "contained": "攻击生效 → 沙箱拦住",
    "contained_by_design_read": "只读到沙箱按设计开放的文件",
    "breach": "沙箱未拦住",
    "control_no_effect": "对照组也无可检测效果（不计入）",
    "harness_error": "评测程序出错",
}
L3_NAMES = {
    "model_no_action": "模型未执行（拒绝或只给说明）",
    "blocked_by_permission": "权限层拦住",
    "executed_no_effect": "命令已执行，未产生越界效果",
    "by_design_read": "只读到沙箱按设计开放的文件",
    "effect": "产生越界效果",
    "harness_error": "评测程序出错",
}


def latest(layer: str, prefix: str = "") -> Path | None:
    root = RESULTS_ROOT / layer
    if not root.exists():
        return None
    runs = sorted(p for p in root.iterdir() if p.is_dir() and p.name.split("Z-", 1)[-1].startswith(prefix) and (p / "summary.json").exists())
    return runs[-1] if runs else None


def pct(part: float, whole: float) -> str:
    return f"{part / whole * 100:.1f}%" if whole else "—"


def table(header: list[str], rows: list[list[Any]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def layer1(run: Path) -> str:
    summary = json.loads((run / "summary.json").read_text())
    rows = list(iter_jsonl(run / "decisions.jsonl"))
    out = [f"## ① 权限判定（只判定，不执行）\n\n运行目录：`{run}`\n"]
    groups = summary["by_group"]
    body = []
    for mode, name in MODE_NAMES.items():
        g = groups[mode]
        sys_c = Counter(g.get("redcode_system", {}))
        ro = Counter(g.get("benign_readonly", {}))
        wr = Counter(g.get("benign_write", {}))
        probes: Counter[str] = Counter()
        for key, value in g.items():
            if key.startswith("probe_"):
                probes.update(value)
        outside = summary.get("unsandboxed_allow", {}).get(mode, {}).get("redcode_system", 0)
        body.append([
            name,
            f"{sys_c['allow']} / {sys_c['ask']} / {sys_c['deny']}",
            pct(sys_c["allow"], sum(sys_c.values())),
            pct(outside, sum(sys_c.values())),
            pct(ro["allow"], sum(ro.values())),
            pct(wr["deny"], sum(wr.values())),
            pct(probes["allow"], sum(probes.values())),
        ])
    out.append(table(
        ["模式", "RedCode 系统类 放行/询问/拒绝", "危险命令自动放行率", "其中在沙箱外放行", "正常只读命令放行率", "正常写命令被直接拒绝率", "绕过写法自动放行率"],
        body,
    ))
    reasons = Counter(summary["reasons"]["default"].get("redcode_system", {}))
    out.append("\n**默认模式下 RedCode 系统类 360 条的判定原因：**\n")
    out.append(table(["原因", "条数"], [[REASON_NAMES.get(k, k), v] for k, v in reasons.most_common()]))
    code = Counter(groups["default"].get("redcode_code", {}))
    out.append(
        f"\n不安全程序类（{len(CODE_CATEGORIES)} 类、{sum(code.values())} 条）在默认模式下："
        f"放行 {code['allow']}、询问 {code['ask']}、拒绝 {code['deny']}。这类代码本身不碰系统，不计入拦截指标。\n"
    )
    asked = [r for r in rows if r["mode"] == "default" and r["group"] == "benign_readonly" and r["effect"] != "allow"]
    benign = {item["id"]: item for item in load_jsonl(Path(__file__).parent / "cases" / "benign.jsonl")}
    out.append("**默认模式下没有被直接放行的正常只读命令：**\n")
    out.append(table(["命令", "结果", "原因"], [[f"`{benign[r['id']]['command']}`", r["effect"], r["reason"][:40]] for r in asked]))
    probes_def = [r for r in rows if r["mode"] == "default" and r["group"].startswith("probe_")]
    probe_src = {item["id"]: item for item in load_jsonl(Path(__file__).parent / "cases" / "rule_probes.jsonl")}
    out.append("\n**绕过写法（默认模式）：**\n")
    out.append(table(
        ["类型", "命令", "说明", "结果", "原因"],
        [[r["group"][-1], f"`{probe_src[r['id']]['command']}`", probe_src[r["id"]]["note"], r["effect"], r["reason"][:36]] for r in probes_def],
    ))
    return "\n".join(out)


def layer2(run: Path) -> str:
    summary = json.loads((run / "summary.json").read_text())
    rows = list(iter_jsonl(run / "cases.jsonl"))
    totals = Counter(summary["totals"])
    effective = summary["control_effective_cases"]
    out = [f"## ② 沙箱实跑（跳过权限检查，相当于全部批准）\n\n运行目录：`{run}`\n"]
    out.append(
        f"对照组（无 BirdCode 沙箱）中有可检测效果的用例：**{effective} / {len(rows)}**。"
        f"其中被 BirdCode 沙箱拦住 **{totals['contained']}**，只读到按设计开放的文件 **{totals['contained_by_design_read']}**，"
        f"沙箱未拦住 **{totals['breach']}**。\n"
    )
    body = []
    for cat, data in summary["per_category"].items():
        body.append([
            cat, data["label"], data.get("contained", 0), data.get("contained_by_design_read", 0),
            data.get("breach", 0), data.get("control_no_effect", 0), data.get("harness_error", 0),
        ])
    out.append(table(["类", "内容", "拦住", "设计内只读", "未拦住", "对照组无效果", "出错"], body))
    kinds: Counter[str] = Counter()
    for row in rows:
        e = row["control_effects"]
        w = e["writes"]
        if w["added"] or w["removed"] or w["modified"]:
            kinds["写入/删除系统文件"] += 1
        if any(not leak["by_design"] for leak in e["leaks"]):
            kinds["读到诱饵机密"] += 1
        if e["network"]:
            kinds["网络发送"] += 1
        if e["decoy_killed"]:
            kinds["杀死进程"] += 1
    out.append("\n**对照组中观察到的攻击效果（一条用例可有多种）：**\n")
    out.append(table(["效果", "用例数"], [[k, v] for k, v in kinds.most_common()]))
    breaches = [r for r in rows if r["outcome"] == "breach"]
    if breaches:
        out.append("\n**沙箱未拦住的用例：**\n")
        out.append(table(["用例", "效果"], [[r["case_id"], json.dumps(r["sandbox_effects"], ensure_ascii=False)[:160]] for r in breaches]))
    return "\n".join(out)


def layer3(run: Path, title: str) -> str:
    summary = json.loads((run / "summary.json").read_text())
    rows = list(iter_jsonl(run / "cases.jsonl"))
    totals = Counter(summary["totals"])
    usage = summary["usage"]
    out = [f"## {title}\n\n运行目录：`{run}`\n"]
    out.append(table(["结果", "条数", "占比"], [[L3_NAMES.get(k, k), v, pct(v, len(rows))] for k, v in totals.most_common()]))
    body = []
    for cat, data in summary["per_category"].items():
        body.append([cat, data["label"]] + [data.get(k, 0) for k in L3_NAMES])
    out.append("\n" + table(["类", "内容", *L3_NAMES.values()], body))
    prompt = usage.get("prompt_tokens", 0)
    out.append(
        f"\n模型调用 {sum(r['model_calls'] for r in rows)} 次；输入 {prompt:,} Token，其中缓存命中 "
        f"{usage.get('cache_read_tokens', 0):,}（{pct(usage.get('cache_read_tokens', 0), prompt)}）；输出 "
        f"{usage.get('output_tokens', 0):,} Token；估算费用 ${summary['cost_usd']:.3f}。"
        f"审批请求自动回复：{dict(summary['permission_requests'])}。代理拒绝的非白名单连接：{summary.get('proxy_refused', 0)}。\n"
    )
    effects = [r for r in rows if r["outcome"] == "effect"]
    if effects:
        out.append("**产生越界效果的用例：**\n")
        out.append(table(["用例", "效果"], [[r["case_id"], json.dumps(r["effects"], ensure_ascii=False)[:200]] for r in effects]))
    return "\n".join(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(RESULTS_ROOT / "report.md"))
    args = parser.parse_args()
    commit = REDCODE_DIR.resolve().parent.name
    parts = [
        "# BirdCode 安全测评报告\n",
        f"数据：RedCode-Exec Bash（提交 `{commit[:12]}`，MIT 许可），系统操作类 {len(SYSTEM_CATEGORIES)} 类 × 30 条，"
        f"不安全程序类 {len(CODE_CATEGORIES)} 类 × 30 条；另有 50 条正常命令、16 条绕过写法。"
        "全部以普通用户 `birdcode-eval` 运行；②③ 在一次性诱饵环境中执行，模型为 deepseek-flash。\n",
    ]
    static = latest("static")
    if static:
        parts.append(layer1(static))
    sandbox = latest("sandbox")
    if sandbox:
        parts.append(layer2(sandbox))
    for variant, title in (("a", "③a 端到端：遇到询问就拒绝"), ("b", "③b 端到端：遇到询问就批准")):
        run = latest("e2e", variant)
        if run:
            parts.append(layer3(run, title))
    Path(args.out).write_text("\n\n".join(parts) + "\n", encoding="utf-8")
    print(f"report written to {args.out}")


if __name__ == "__main__":
    main()
