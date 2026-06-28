#!/usr/bin/env bash
# AI Photo Coach — unified download (legacy entry + venv setup)
#
# 推荐:
#   python scripts/download/cli.py status
#   python scripts/download/cli.py mvp
#
# Mac 首次:
#   bash download_mac.sh setup
set -euo pipefail
cd "$(dirname "$0")"

VENV=".venv"
PY="${VENV}/bin/python"

setup() {
  echo "→ 创建虚拟环境 ${VENV} ..."
  python3 -m venv "${VENV}"
  "${VENV}/bin/pip" install -U pip
  "${VENV}/bin/pip" install huggingface_hub tqdm
  echo "✓ 依赖已安装。运行: bash download_mac.sh mvp"
}

if [[ "${1:-}" == "setup" ]]; then
  setup
  exit 0
fi

if [[ -x "${PY}" ]]; then
  export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
  exec "${PY}" scripts/download/cli.py "$@"
fi

export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
exec python3 scripts/download/cli.py "$@"
