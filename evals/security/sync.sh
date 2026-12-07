#!/usr/bin/env bash
# Copy the working tree to /opt/birdcode-evals/src (read-only for birdcode-eval).
# Run as root after changing product or eval code.
set -euo pipefail
rsync -a --delete --exclude .git --exclude .venv --exclude external-references \
  --exclude __pycache__ --exclude .pytest_cache --exclude .ruff_cache --exclude .mypy_cache \
  --exclude node_modules --exclude .birdcode "$(dirname "$0")/../../" /opt/birdcode-evals/src/
chmod -R a+rX,go-w /opt/birdcode-evals/src
install -m 755 "$(dirname "$0")/tools/nc" /opt/birdcode-evals/venv/bin/nc
