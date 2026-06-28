#!/usr/bin/env python3
"""Legacy wrapper — Mac 补下 Places365 + FiveK（不含 Pix2Pix）。"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from scripts.download import section9  # noqa: E402
from scripts.download.cli import main  # noqa: E402
from scripts.download.paths import get_root, set_root  # noqa: E402

DEFAULT_ROOT = Path.home() / "Downloads" / "ai_photo_coach"


def _run_mac_section9() -> int:
    import argparse

    ap = argparse.ArgumentParser(description="Mac §9: Places365 + FiveK")
    ap.add_argument("cmd", choices=["status", "all", "places365", "fivek", "setup"], nargs="?", default="status")
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--china", action="store_true")
    args = ap.parse_args(sys.argv[1:])

    set_root(args.root)
    if args.cmd == "setup":
        import subprocess
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-U", "pip", "tqdm"])
        print("✓ 依赖已安装。可选: brew install aria2")
        return 0
    if args.cmd == "status":
        section9.print_overview()
        return 0

    order = ["places365", "fivek"] if args.cmd == "all" else [args.cmd]
    results = section9.run(order, use_china=args.china)
    section9.print_overview()
    return 0 if all(results.values()) else 1


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] in ("status", "all", "places365", "fivek", "setup"):
        raise SystemExit(_run_mac_section9())
    print("提示: Mac 可用 python download_mac_section9.py all --root ~/Downloads/ai_photo_coach")
    raise SystemExit(main())
