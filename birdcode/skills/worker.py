from __future__ import annotations

import asyncio
import importlib.util
import json
import sys
from pathlib import Path


async def main() -> int:
    if len(sys.argv) != 3:
        return 2
    script = Path(sys.argv[1]).resolve(strict=True)
    kwargs = json.loads(sys.argv[2])
    spec = importlib.util.spec_from_file_location("birdcode_sandboxed_skill", script)
    if spec is None or spec.loader is None:
        return 2
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    result = module.execute(**kwargs)
    if asyncio.iscoroutine(result):
        result = await result
    print(json.dumps({"output": str(result), "is_error": False}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
