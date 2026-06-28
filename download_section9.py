#!/usr/bin/env python3
"""Legacy wrapper — use `python scripts/download/cli.py section9` instead."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from scripts.download.cli import main  # noqa: E402

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "status":
        sys.argv[1] = "status"
    elif len(sys.argv) > 1 and sys.argv[1] == "all":
        sys.argv[1] = "section9"
    elif len(sys.argv) > 1 and sys.argv[1] in ("pix2pix", "places365", "fivek", "watch"):
        pass  # pass through
    else:
        print("提示: 推荐使用 python scripts/download/cli.py section9")
    raise SystemExit(main())
