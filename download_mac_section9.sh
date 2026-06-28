#!/usr/bin/env bash
# Mac §9 wrapper — Places365 + FiveK only
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-python3}"
exec "$PY" download_mac_section9.py "$@"
