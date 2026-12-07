"""Presentation state for the terminal's permission selector."""

from dataclasses import dataclass, field
import json
import time

from prompt_toolkit.utils import get_cwidth

from birdcode.runtime.events import PermissionRequest, PermissionResponse

FEEDBACK_LABEL = "拒绝，并告诉 BirdCode 该怎么做"
FEEDBACK_SHORTCUT = "t"
FEEDBACK_PROMPT = "告诉 BirdCode 该怎么做（直接回车只拒绝）："


@dataclass
class ApprovalPanel:
    request: PermissionRequest
    directory: str
    selected: int = 0
    scroll: int = 0
    choices: list[tuple[str, str, PermissionResponse]] = field(init=False)
    # Set when the user picked "reject and say why"; the caller then asks for
    # one line and returns it with the rejection.
    wants_feedback: bool = field(default=False, init=False)

    def __post_init__(self) -> None:
        self.choices = [("允许这一次", "y", PermissionResponse.ALLOW)]
        if self.request.allow_session:
            self.choices.append(("本次会话允许", "s", PermissionResponse.ALLOW_SESSION))
        if self.request.allow_always:
            self.choices.append(("保存允许规则", "a", PermissionResponse.ALLOW_ALWAYS))
        self.choices.append(("拒绝", "n", PermissionResponse.DENY))
        self.choices.append((FEEDBACK_LABEL, FEEDBACK_SHORTCUT, PermissionResponse.DENY))

    def answer(self, key: str) -> PermissionResponse | None:
        if key in {"up", "down"}:
            self.selected = (self.selected + (1 if key == "down" else -1)) % len(self.choices)
        elif key == "enter":
            return self._choose(self.selected)
        elif key == "escape":
            return PermissionResponse.DENY
        else:
            for index, (_, shortcut, _response) in enumerate(self.choices):
                if key == shortcut or key == str(index + 1):
                    return self._choose(index)
        return None

    def _choose(self, index: int) -> PermissionResponse:
        _label, shortcut, response = self.choices[index]
        self.wants_feedback = shortcut == FEEDBACK_SHORTCUT
        return response

    def details(self, width: int) -> list[str]:
        # Render terminal controls as visible text, never as escape sequences.
        def clean(value: object) -> str:
            return "".join(c if c == "\n" or c.isprintable() else " " for c in str(value))

        command = self.request.arguments.get("command")
        argument_text = "$ " + command if isinstance(command, str) else (
            self.request.tool_name + " " + json.dumps(self.request.arguments, ensure_ascii=False, indent=2)
        )
        description = self.request.description.strip()
        if isinstance(command, str) and description == command.strip():
            description = ""
        age = _request_age(self.request.requested_at)
        if age:
            description = f"{age}\n{description}".strip()
        text = clean(f"工作目录：{self.directory}\n{description}\n\n{argument_text}")
        rows = []
        for line in text.split("\n"):
            row, cells = "", 0
            for char in line:
                size = max(0, get_cwidth(char))
                if row and cells + size > max(1, width):
                    rows.append(row)
                    row, cells = "", 0
                row += char
                cells += size
            rows.append(row)
        return rows

    def options(self) -> list[tuple[str, str]]:
        fragments = []
        for index, (label, shortcut, _) in enumerate(self.choices):
            selected = index == self.selected
            fragments.append(("class:approval.selected" if selected else "", (
                f"{'❯' if selected else ' '} {index + 1}. {label}  [{shortcut}]\n"
            )))
        fragments.append(("dim", "↑↓ 选择 · Enter 确认 · Esc 拒绝\nPgUp/PgDn 查看完整内容"))
        return fragments


def _request_age(requested_at: float | None) -> str:
    """A note when the request has waited a while; approvals expire."""
    if requested_at is None:
        return ""
    minutes = int((time.time() - requested_at) // 60)
    if minutes < 1:
        return ""
    return f"⚠ 这个请求发起于 {minutes} 分钟前；超过有效期的批准不会执行。"
