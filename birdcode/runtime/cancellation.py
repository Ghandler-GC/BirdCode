"""Shared cancellation outcomes for foreground work."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class CancellationStatus(str, Enum):
    CONFIRMED = "confirmed_cancelled"
    UNKNOWN = "cancel_requested_but_unconfirmed"
    STILL_RUNNING = "still_running"
    COMPLETED = "completed_before_cancel"
    FAILED = "cancel_failed"


@dataclass(frozen=True)
class CancellationResult:
    status: CancellationStatus
    task_id: str | None = None
    message: str = ""
    remote: bool = False

    def llm_text(self, tool_name: str) -> str:
        lines = [
            f"BirdCode stopped waiting for tool '{tool_name}'.",
            f"Cancellation confirmation: {self._confirmation_text()}.",
        ]
        if self.task_id:
            lines.append(f"Remote task ID: {self.task_id}.")
        if self.message:
            lines.append(self.message.rstrip(".") + ".")
        if self.status in {
            CancellationStatus.UNKNOWN,
            CancellationStatus.STILL_RUNNING,
            CancellationStatus.FAILED,
        }:
            lines.append(
                "The operation may still be running; query its status before retrying."
            )
        return " ".join(lines)

    def user_text(self, tool_name: str) -> str:
        if self.status is CancellationStatus.CONFIRMED:
            text = f"{tool_name} · 已确认取消"
        elif self.status is CancellationStatus.COMPLETED:
            text = f"{tool_name} · 取消前已完成"
        elif self.status is CancellationStatus.STILL_RUNNING:
            text = f"{tool_name} · 仍在运行"
        elif self.status is CancellationStatus.FAILED:
            text = f"{tool_name} · 取消失败"
        else:
            text = f"{tool_name} · 取消状态未知"
        if self.task_id:
            text += f"\n任务 ID：{self.task_id}"
        if self.message:
            text += f"\n{self.message.rstrip('.')}"
        return text

    def _confirmation_text(self) -> str:
        return {
            CancellationStatus.CONFIRMED: "confirmed cancelled",
            CancellationStatus.UNKNOWN: "unknown",
            CancellationStatus.STILL_RUNNING: "still running",
            CancellationStatus.COMPLETED: "completed before cancellation",
            CancellationStatus.FAILED: "failed",
        }[self.status]


__all__ = ["CancellationResult", "CancellationStatus"]
