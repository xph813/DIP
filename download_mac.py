#!/usr/bin/env python3
"""Legacy wrapper — use `python scripts/download/cli.py` instead."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from scripts.download.cli import main  # noqa: E402

if __name__ == "__main__":
    # Map old actions to unified CLI
    if len(sys.argv) > 1 and sys.argv[1] in ("status", "mvp", "full", "bonus", "all", "ava"):
        raise SystemExit(main())
    print("提示: 推荐使用 python scripts/download/cli.py <command>")
    print("      本脚本仍兼容: status | mvp | full | bonus | all | ava")
    raise SystemExit(main())
