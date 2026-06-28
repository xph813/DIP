#!/usr/bin/env bash
# Legacy wrapper — prefer: python scripts/download/cli.py section9
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-python3}"
if [[ "${1:-}" == "all" ]]; then
  shift
  exec "$PY" scripts/download/cli.py section9 "$@"
fi
exec "$PY" scripts/download/cli.py "$@"
