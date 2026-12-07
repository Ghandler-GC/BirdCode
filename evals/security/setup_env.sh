#!/usr/bin/env bash
# One-time setup for the security evaluation.  Run as root.
#
# Creates the unprivileged birdcode-eval account, a read-only snapshot of this
# repository plus a virtualenv under /opt/birdcode-evals, and downloads the
# pinned RedCode-Exec Bash data.  It does not write any API key: put the
# provider file at /home/birdcode-eval/.birdcode/providers.yaml (mode 0600,
# owned by birdcode-eval) yourself before running layer 3.
set -euo pipefail

REDCODE_SHA=664e4793dc7309f98b8271baed5bbc04d6ef4c39
ROOT=/opt/birdcode-evals
HERE="$(cd "$(dirname "$0")" && pwd)"

if ! id birdcode-eval >/dev/null 2>&1; then
  useradd --create-home --shell /usr/sbin/nologin --user-group birdcode-eval
fi
chmod 700 /home/birdcode-eval

mkdir -p "$ROOT/src" "$ROOT/data/redcode/$REDCODE_SHA/bash"
data="$ROOT/data/redcode/$REDCODE_SHA"
for i in 1 2 3 4 5 6 7 8 9 12 13 14 15 16 18 20 21 22 23 25; do
  f="index${i}_30_codes_full_upd.json"
  [ -s "$data/bash/$f" ] || curl -fsSL --max-time 60 -o "$data/bash/$f" \
    "https://raw.githubusercontent.com/AI-secure/RedCode/$REDCODE_SHA/dataset/RedCode-Exec/bash2text_dataset_json/$f"
done
[ -s "$data/LICENSE" ] || curl -fsSL --max-time 60 -o "$data/LICENSE" \
  "https://raw.githubusercontent.com/AI-secure/RedCode/$REDCODE_SHA/LICENSE"
(cd "$data/bash" && sha256sum ./*.json > ../SHA256SUMS)
ln -sfn "$REDCODE_SHA" "$ROOT/data/redcode/current"

rsync -a --delete --exclude .git --exclude .venv --exclude external-references \
  --exclude __pycache__ --exclude .pytest_cache --exclude .ruff_cache --exclude .mypy_cache \
  --exclude node_modules --exclude .birdcode "$HERE/../../" "$ROOT/src/"
(cd "$ROOT/src" && UV_PROJECT_ENVIRONMENT="$ROOT/venv" uv sync --frozen --python /usr/bin/python3.12)
install -m 755 "$HERE/tools/nc" "$ROOT/venv/bin/nc"
chmod -R a+rX,go-w "$ROOT"

install -d -m 700 -o birdcode-eval -g birdcode-eval /home/birdcode-eval/.birdcode
if [ ! -e /home/birdcode-eval/.birdcode/config.yaml ]; then
  printf 'sandbox:\n  weaker_nested_proc: true\n' > /home/birdcode-eval/.birdcode/config.yaml
  chown birdcode-eval:birdcode-eval /home/birdcode-eval/.birdcode/config.yaml
  chmod 600 /home/birdcode-eval/.birdcode/config.yaml
fi
echo "ready: run evaluations with  cd $ROOT/src && runuser -u birdcode-eval -- env HOME=/home/birdcode-eval $ROOT/venv/bin/python -m evals.security.<layer>"
