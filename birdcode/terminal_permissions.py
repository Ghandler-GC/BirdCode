"""A local selector; applying a mode remains the command handler's job."""

from prompt_toolkit.utils import get_cwidth

from birdcode.permissions import PermissionMode
from birdcode.permissions.modes import permission_mode_label


MODE_OPTIONS = (
    (PermissionMode.DEFAULT, permission_mode_label(PermissionMode.DEFAULT), "修改文件、执行命令时请求批准"),
    (PermissionMode.ACCEPT_EDITS, permission_mode_label(PermissionMode.ACCEPT_EDITS), "自动允许文件修改，命令仍需批准"),
    (PermissionMode.PLAN, permission_mode_label(PermissionMode.PLAN), "只读分析与规划"),
    (PermissionMode.DONT_ASK, permission_mode_label(PermissionMode.DONT_ASK), "自动执行，保留路径、敏感资源与沙箱检查"),
    (PermissionMode.BYPASS, permission_mode_label(PermissionMode.BYPASS), "完全访问：跳过权限规则与沙箱限制"),
    (PermissionMode.CUSTOM, permission_mode_label(PermissionMode.CUSTOM), "按自定义规则审批"),
)


def _wrap(text: str, width: int) -> list[str]:
    rows, row, cells = [], "", 0
    for char in text:
        size = max(0, get_cwidth(char))
        if row and cells + size > max(1, width):
            rows.append(row)
            row, cells = "", 0
        row += char
        cells += size
    rows.append(row)
    return rows


class PermissionModePicker:
    def __init__(self, current: PermissionMode) -> None:
        self.current = current
        self.cursor = next(index for index, (mode, _, _) in enumerate(MODE_OPTIONS) if mode is current)
        self.open = True

    def handle_key(self, key: str) -> PermissionMode | None:
        if key in {"up", "down"}:
            self.cursor = max(0, min(self.cursor + (1 if key == "down" else -1), len(MODE_OPTIONS) - 1))
        elif key == "enter":
            self.open = False
            return MODE_OPTIONS[self.cursor][0]
        elif key == "escape":
            self.open = False
        return None

    def render(self, width: int, available_rows: int) -> list[tuple[str, str]]:
        description = _wrap(MODE_OPTIONS[self.cursor][2], width)
        hint = "↑↓ 选择 · Enter 确认 · Esc 取消"
        hint_rows = _wrap(hint, width)
        limit = max(1, min(len(MODE_OPTIONS), available_rows - len(description) - len(hint_rows) - 1))
        start = max(0, min(self.cursor - limit // 2, len(MODE_OPTIONS) - limit))
        rows = [("bold", "选择权限模式")]
        for index in range(start, start + limit):
            mode, label, _ = MODE_OPTIONS[index]
            marker = "❯" if index == self.cursor else " "
            current = " （当前）" if mode is self.current else ""
            rows.append(("fg:ansicyan bold" if index == self.cursor else "", f"{marker} {label}{current}"))
        rows.extend(("", row) for row in description)
        rows.extend(("dim", row) for row in hint_rows)
        fragments = []
        for index, (style, text) in enumerate(rows):
            fragments.append((style, text))
            if index != len(rows) - 1:
                fragments.append(("", "\n"))
        return fragments
