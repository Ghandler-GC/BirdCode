"""Which Shell commands are checks, and what their exit code proves.

The turn evidence and the trace rules used to search the whole command for a
check word, and took the whole command's exit code as the check's own result.
``pytest | tail`` then counted as a passing check although pytest failed, and
``cat pytest.ini`` counted as a check at all.
"""

from __future__ import annotations

import pytest

from birdcode.check_commands import (
    CHECK_FAILED,
    CHECK_MASKED,
    CHECK_OK,
    check_outcome,
    is_check_command,
)
from birdcode.shell_analysis import ShellDialect


@pytest.mark.parametrize(
    "command",
    [
        "pytest -q",
        "python -m pytest tests",
        ".venv/bin/python -m pytest tests",
        "/home/u/.venvs/app/bin/python3.12 -m pytest",
        "uv run pytest tests/",
        "uv run --with pytest-cov pytest",
        "poetry run pytest",
        "cd pkg && python -m unittest",
        "FOO=1 pytest",
        "timeout 600 pytest -x",
        "env CI=1 pytest",
        "ruff check .",
        "npm test",
        "npm run build",
        "make test",
        "cargo test",
        "go test ./...",
        # Test entry points that repositories ship instead of a bare pytest.
        "python tests/runtests.py queries",
        "./tests/runtests.py --parallel 1 admin_views",
        "cd tests && python3 runtests.py",
        "python bin/test sympy/core",
        "bin/test sympy/core/tests/test_basic.py",
        "python manage.py test app",
        "python -m django test",
    ],
)
def test_commands_that_run_a_check_are_checks(command: str) -> None:
    assert is_check_command(command)


@pytest.mark.parametrize(
    "command",
    [
        "pip install pytest",
        "cat pytest.ini",
        "grep -rn pytest pyproject.toml",
        "echo 'run pytest later'",
        "git commit -m 'make pytest pass'",
        "ls -la",
        "cat tests/runtests.py",
        "test -f setup.py",
        "python manage.py migrate",
    ],
)
def test_commands_that_only_mention_a_check_are_not_checks(command: str) -> None:
    assert not is_check_command(command)
    assert check_outcome(command, 0) is None


@pytest.mark.parametrize(
    ("command", "exit_code", "expected"),
    [
        pytest.param("pytest -q", 0, CHECK_OK, id="plain-pass"),
        pytest.param("pytest -q", 1, CHECK_FAILED, id="plain-fail"),
        pytest.param("pytest -q > out.txt 2>&1", 0, CHECK_OK, id="redirect-pass"),
        pytest.param("pytest -q > out.txt 2>&1", 1, CHECK_FAILED, id="redirect-fail"),
        pytest.param("cd pkg && pytest -q", 0, CHECK_OK, id="after-cd-pass"),
        pytest.param("cd pkg && pytest -q", 1, CHECK_FAILED, id="after-cd-fail"),
        pytest.param("source .venv/bin/activate; pytest", 0, CHECK_OK, id="after-semicolon"),
        pytest.param("pytest -q && echo OK", 0, CHECK_OK, id="then-echo-pass"),
        pytest.param("pytest -q && echo OK", 1, CHECK_FAILED, id="then-echo-fail"),
        pytest.param("ruff check . && pytest -q", 0, CHECK_OK, id="two-checks-pass"),
        pytest.param("ruff check . && pytest -q", 1, CHECK_FAILED, id="two-checks-fail"),
        # The exit code belongs to another command, not to the check.
        pytest.param("pytest -q | tail -3", 0, CHECK_MASKED, id="pipe-tail"),
        pytest.param("pytest -q | tail -3", 1, CHECK_MASKED, id="pipe-tail-nonzero"),
        pytest.param("pytest -q 2>&1 | tee log.txt", 0, CHECK_MASKED, id="pipe-tee"),
        pytest.param("pytest -q || true", 0, CHECK_MASKED, id="or-true"),
        pytest.param("pytest -q; echo done", 0, CHECK_MASKED, id="then-semicolon"),
        pytest.param("pytest -q && git commit -am x", 1, CHECK_MASKED, id="then-fallible"),
        pytest.param("make build || pytest", 0, CHECK_MASKED, id="maybe-skipped"),
        pytest.param("pytest &", 0, CHECK_MASKED, id="background"),
        pytest.param("if pytest; then echo ok; fi", 0, CHECK_MASKED, id="inside-if"),
        pytest.param("pytest 'unterminated", 0, CHECK_MASKED, id="unparseable"),
        # pipefail makes a failure anywhere in the pipe fail the whole pipe.
        pytest.param("set -o pipefail; pytest -q | tail -3", 0, CHECK_OK, id="pipefail-pass"),
        pytest.param("set -o pipefail; pytest -q | tail -3", 1, CHECK_FAILED, id="pipefail-fail"),
        pytest.param("set -euo pipefail; pytest | tail", 0, CHECK_OK, id="pipefail-combined"),
    ],
)
def test_the_exit_code_proves_only_what_the_command_structure_allows(
    command: str, exit_code: int, expected: str
) -> None:
    assert check_outcome(command, exit_code) == expected


def test_a_check_run_by_a_nested_shell_is_not_recognised() -> None:
    assert check_outcome("bash -c 'pytest'", 0) is None


@pytest.mark.parametrize(
    ("command", "exit_code", "expected"),
    [
        ("pytest -q", 0, CHECK_OK),
        ("pytest -q", 1, CHECK_FAILED),
        ("pytest -q | Select-Object -Last 3", 0, CHECK_MASKED),
        ("pytest -q; Write-Output done", 0, CHECK_MASKED),
        ("Get-Content pytest.ini", 0, None),
    ],
)
def test_powershell_commands_are_judged_conservatively(
    command: str, exit_code: int, expected: str | None
) -> None:
    assert check_outcome(command, exit_code, dialect=ShellDialect.POWERSHELL) == expected
