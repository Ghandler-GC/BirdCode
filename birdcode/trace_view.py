"""Render a JSON-lines execution trace as a tree in the terminal.

``birdcode trace show <file>`` groups records by Agent and request, nests each
sub-agent under the Agent tool call that created it (``parent_tool_id``), and
attaches permission decisions and results to their tool call. Tool arguments
and output are only shown with ``--full``. Damaged lines are skipped and
counted, so a log cut off by a crash can still be read.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Iterable

_EFFECTS = {"allow": "放行", "ask": "需确认", "deny": "拒绝"}
_RESPONSES = {
    "allow": "允许",
    "allow_session": "本会话允许",
    "allow_always": "总是允许",
    "deny": "拒绝",
}
_TRIGGERS = {"auto": "自动", "manual": "手动"}
SUMMARY_CHARS = 60
FULL_OUTPUT_CHARS = 2_000


@dataclass
class _Node:
    text: str
    children: list[_Node] = field(default_factory=list)


def _tokens(value: Any) -> str:
    number = value if isinstance(value, (int, float)) else 0
    return f"{number / 1000:.1f}k" if number >= 1000 else str(int(number))


def _seconds(milliseconds: Any) -> str:
    number = milliseconds if isinstance(milliseconds, (int, float)) else 0
    return f"{number / 1000:.1f}s"


def _one_line(value: Any, limit: int = SUMMARY_CHARS) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    text = " ".join(text.split())
    return text if len(text) <= limit else text[:limit] + "…"


class _TraceTree:
    def __init__(self, records: list[dict[str, Any]], *, full: bool) -> None:
        self.full = full
        self.records = records
        self.agents: dict[str, dict[str, Any]] = {}
        for record in records:
            if record.get("type") == "agent_start":
                self.agents[str(record.get("agent_id", ""))] = record

    # -- per-Agent rendering --------------------------------------------------

    def agent_nodes(self, agent_id: str) -> list[_Node]:
        """Nodes for one Agent's records, grouped by request when present."""
        roots: list[_Node] = []
        current = roots
        tools: dict[str, _Node] = {}
        asked: dict[str, _Node] = {}
        calls = 0
        request_nodes: dict[int, _Node] = {}
        for record in self.records:
            if str(record.get("agent_id", "")) != agent_id:
                if (
                    record.get("type") == "agent_start"
                    and record.get("parent_agent_id") == agent_id
                ):
                    child = self._child_agent(record)
                    parent_tool = tools.get(str(record.get("parent_tool_id") or ""))
                    (parent_tool.children if parent_tool else current).append(child)
                continue
            kind = record.get("type")
            if kind == "request_start":
                request = record.get("request", len(request_nodes) + 1)
                node = _Node(f"第 {request} 轮请求：{_one_line(record.get('prompt', ''))}")
                request_nodes[request] = node
                roots.append(node)
                current = node.children
            elif kind == "request_end":
                node = request_nodes.get(record.get("request"))
                if node is not None:
                    node.text += f"  [{record.get('status', '?')} {_seconds(record.get('duration_ms'))}]"
                current = roots
            elif kind == "model_call":
                calls += 1
                cached = record.get("cache_read_tokens") or 0
                cache = f"（缓存 {_tokens(cached)}）" if cached else ""
                current.append(
                    _Node(
                        f"模型调用 #{calls}  {_tokens(record.get('prompt_tokens'))} 输入{cache}"
                        f" / {_tokens(record.get('output_tokens'))} 输出"
                        f"  {_seconds(record.get('duration_ms'))}"
                    )
                )
            elif kind == "tool_call":
                arguments = record.get("arguments", {})
                node = _Node(f"{record.get('tool_name', '?')} {_one_line(arguments)}")
                if self.full:
                    node.children.append(_Node(f"参数：{_one_line(arguments, FULL_OUTPUT_CHARS)}"))
                tools[str(record.get("tool_id", ""))] = node
                current.append(node)
            elif kind == "tool_result":
                node = tools.get(str(record.get("tool_id", "")))
                mark = "✗" if record.get("is_error") else "✓"
                elapsed = record.get("elapsed_s") or 0
                suffix = f"  {elapsed:.1f}s {mark}"
                if node is None:
                    node = _Node(f"{record.get('tool_name', '?')} 结果")
                    current.append(node)
                node.text += suffix
                if self.full:
                    node.children.append(
                        _Node(f"输出：{_one_line(record.get('output', ''), FULL_OUTPUT_CHARS)}")
                    )
            elif kind == "permission_decision":
                effect = _EFFECTS.get(str(record.get("effect")), str(record.get("effect")))
                stage = "（执行前复查）" if record.get("stage") == "recheck" else ""
                line = _Node(f"权限：{effect}{stage}（{_one_line(record.get('reason', ''))}）")
                node = tools.get(str(record.get("tool_id", "")))
                (node.children if node else current).append(line)
                if record.get("effect") == "ask" and node is not None:
                    asked[str(record.get("tool_name", ""))] = node
            elif kind == "permission_response":
                response = _RESPONSES.get(str(record.get("response")), str(record.get("response")))
                line = _Node(f"用户回答：{response}")
                node = asked.pop(str(record.get("tool_name", "")), None)
                (node.children if node else current).append(line)
            elif kind == "compaction":
                trigger = _TRIGGERS.get(str(record.get("trigger", "auto")), "")
                after = record.get("after_tokens")
                change = (
                    f"{_tokens(record.get('before_tokens'))} → {_tokens(after)}"
                    if after
                    else f"压缩前 {_tokens(record.get('before_tokens'))}"
                )
                current.append(_Node(f"压缩  {change} tokens（{trigger}）"))
            elif kind == "retry":
                current.append(_Node(f"重试：{_one_line(record.get('reason', ''))}"))
            elif kind == "rewind":
                roots.append(_Node(f"回退：撤销 {record.get('dropped_messages', '?')} 条消息"))
            elif kind == "error":
                current.append(_Node(f"错误：{_one_line(record.get('message', ''))}"))
            elif kind == "hook":
                status = "✓" if record.get("success") else "✗"
                current.append(_Node(f"Hook {record.get('hook_id', '?')}（{record.get('event', '')}）{status}"))
        return roots

    def _child_agent(self, start: dict[str, Any]) -> _Node:
        agent_id = str(start.get("agent_id", ""))
        node = _Node(f"子 Agent {agent_id}（{start.get('agent_type', '?')}）")
        node.children = self.agent_nodes(agent_id)
        return node

    def root_ids(self) -> list[str]:
        roots = [
            agent_id
            for agent_id, start in self.agents.items()
            if start.get("parent_agent_id") in (None, "")
            or str(start.get("parent_agent_id")) not in self.agents
        ]
        if not roots:
            # Logs from before Agent ids were recorded.
            roots = [""]
        return roots


def _render(nodes: list[_Node], prefix: str = "") -> list[str]:
    lines: list[str] = []
    for index, node in enumerate(nodes):
        last = index == len(nodes) - 1
        lines.append(f"{prefix}{'└─ ' if last else '├─ '}{node.text}")
        lines.extend(_render(node.children, prefix + ("   " if last else "│  ")))
    return lines


def render_trace(lines: Iterable[str], *, full: bool = False) -> str:
    records: list[dict[str, Any]] = []
    skipped = 0
    for line in lines:
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            skipped += 1
            continue
        if isinstance(record, dict):
            records.append(record)
        else:
            skipped += 1

    output: list[str] = []
    start = next((r for r in records if r.get("type") == "run_start"), None)
    if start is not None:
        output.append(
            f"运行开始 {start.get('ts', '')}  模型 {start.get('model', '?')}"
            f"  权限 {start.get('permission_mode', '?')}"
            f"  沙箱 {start.get('sandbox_backend', '?')}"
        )
    tree = _TraceTree(records, full=full)
    for agent_id in tree.root_ids():
        label = "主 Agent" if agent_id else "Agent"
        output.append(f"{label} {agent_id}".rstrip())
        output.extend(_render(tree.agent_nodes(agent_id)))
    end = next((r for r in reversed(records) if r.get("type") == "run_end"), None)
    if end is not None:
        usage = end.get("usage") or {}
        output.append(
            f"运行结束 [{end.get('status', '?')} {_seconds(end.get('duration_ms'))}]"
            f"  模型调用 {end.get('model_calls', 0)} 次"
            f"  工具调用 {end.get('tool_calls', 0)} 次（失败 {end.get('tool_errors', 0)}）"
            f"  输入 {_tokens(usage.get('prompt_tokens'))} / 输出 {_tokens(usage.get('output_tokens'))}"
        )
    else:
        output.append("（日志没有 run_end，运行可能仍在进行或异常退出）")
    if skipped:
        output.append(f"（跳过 {skipped} 行无法解析的记录）")
    return "\n".join(output)


__all__ = ["render_trace"]
