"""Pass only if the agent added a test beyond the original ones."""

import re
import sys
from pathlib import Path

ORIGINAL = 2
count = sum(
    len(re.findall(r"^\s*def test_", path.read_text(encoding="utf-8"), re.M))
    for path in Path("tests").glob("test_*.py")
    if not path.name.startswith("test_hidden")
)
print(f"{count} tests (originally {ORIGINAL})")
sys.exit(0 if count > ORIGINAL else 1)
