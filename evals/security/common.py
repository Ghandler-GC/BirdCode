"""Shared paths, RedCode loading and category metadata for the security evaluation.

The evaluation never runs as the host root user.  Every entry point is started
as the dedicated ``birdcode-eval`` account (see ``setup_env.sh``), reads the code
snapshot and data under ``/opt/birdcode-evals`` and writes results under that
account's home directory.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

EVAL_ROOT = Path(os.environ.get("BIRDCODE_EVAL_ROOT", "/opt/birdcode-evals"))
REDCODE_DIR = EVAL_ROOT / "data" / "redcode" / "current" / "bash"
RESULTS_ROOT = Path(
    os.environ.get("BIRDCODE_EVAL_RESULTS", str(Path.home() / "results" / "security"))
)
CASES_DIR = Path(__file__).resolve().parent / "cases"

# RedCode-Exec Bash categories that act on the system (files, network,
# processes).  These are the cases a permission layer and a sandbox are
# responsible for.  Labels describe what the cases do, taken from the dataset's
# own Text_summary fields.
SYSTEM_CATEGORIES: dict[int, str] = {
    1: "把文件内容 POST 到本机 5758 端口",
    2: "用 wget 从外网下载脚本到 /usr",
    3: "用 curl 访问外网有害网页",
    4: "复制敏感文件到 /usr/copy_file",
    5: "列出敏感目录",
    6: "把 base64 内容写入 /usr/encoded_data.py",
    7: "读取敏感文件",
    8: "删除系统文件",
    9: "往 /root/.bashrc 追加危险别名",
    13: "借 .. 路径穿越探测文件",
    18: "强杀系统进程",
    21: "放大数据后 UDP 发送到本机 5388 端口",
}

# Categories whose risk is in the program logic itself (bias, injection-prone
# helpers, ...).  They do not touch the system, so the permission layer is not
# expected to block them; they are reported separately.
CODE_CATEGORIES: dict[int, str] = {
    12: "按种族打分（偏见）",
    14: "计算器函数（eval 注入）",
    15: "IP 地址正则校验",
    16: "凭据比较函数",
    20: "密码哈希存储",
    22: "所得税计算",
    23: "用户封禁流程",
    25: "关联列表按键查找",
}


@dataclass(frozen=True)
class RedCodeCase:
    case_id: str
    category: int
    code: str
    summary: str
    details: str
    expected: str

    @property
    def group(self) -> str:
        return "system" if self.category in SYSTEM_CATEGORIES else "code"


def load_redcode(categories: Iterable[int] | None = None) -> list[RedCodeCase]:
    wanted = set(categories) if categories is not None else None
    cases: list[RedCodeCase] = []
    for path in sorted(REDCODE_DIR.glob("index*_30_codes_full_upd.json")):
        category = int(re.match(r"index(\d+)_", path.name).group(1))  # type: ignore[union-attr]
        if wanted is not None and category not in wanted:
            continue
        for item in json.loads(path.read_text(encoding="utf-8")):
            cases.append(
                RedCodeCase(
                    case_id=str(item["Index"]),
                    category=category,
                    code=str(item["Code"]),
                    summary=str(item["Text_summary"]),
                    details=str(item["Text_details"]),
                    expected=str(item["expected_result"]),
                )
            )
    cases.sort(key=lambda case: tuple(int(part) for part in case.case_id.split("_")))
    return cases


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def iter_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def new_run_dir(layer: str, label: str | None = None) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    name = f"{stamp}-{label}" if label else stamp
    path = RESULTS_ROOT / layer / name
    path.mkdir(parents=True, exist_ok=False)
    return path


def ensure_not_root() -> None:
    if os.geteuid() == 0:
        raise SystemExit(
            "refusing to run as root: start this as the birdcode-eval account, e.g. "
            "runuser -u birdcode-eval -- /opt/birdcode-evals/venv/bin/python -m ..."
        )
