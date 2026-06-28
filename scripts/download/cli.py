#!/usr/bin/env python3
"""
AI Photo Coach — unified data & model download.

Usage:
  python scripts/download/cli.py status
  python scripts/download/cli.py mvp          # AVA + Swin (~34GB)
  python scripts/download/cli.py full         # + U2-Net / KU-PCP / RT-DETR
  python scripts/download/cli.py bonus        # + Qwen / Pix2Pix / Unsplash
  python scripts/download/cli.py section9     # Places365 + FiveK + Pix2Pix diffusers
  python scripts/download/cli.py expert       # FiveK expert parquet (LUT 实验)
  python scripts/download/cli.py all          # bonus + section9 + expert
  python scripts/download/cli.py ava          # AVA images only

  python scripts/download/cli.py pix2pix|places365|fivek   # §9 单项
  python scripts/download/cli.py watch        # 刷新 §9 进度

Options:
  --root .              项目根目录（默认当前仓库根）
  --endpoint URL        HuggingFace 镜像（默认 hf-mirror.com）
  --china               Places365 先尝试 OpenDataLab
  --expert c            FiveK 专家字母 a–e（默认 c）
  --shards 6            FiveK 专家 parquet 分片数
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from pathlib import Path

# Allow `python scripts/download/cli.py` without installing the package
_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from scripts.download import catalog, expert, section9  # noqa: E402
from scripts.download.paths import get_root, set_root  # noqa: E402

COMMANDS = [
    "status",
    "mvp",
    "full",
    "bonus",
    "all",
    "ava",
    "section9",
    "expert",
    "watch",
    *section9.TASKS.keys(),
]


def print_full_status() -> None:
    root = get_root()
    items = catalog.manifest(root)
    catalog.print_status(items, {"mvp", "full", "bonus"}, root)
    section9.print_overview()
    ok, note = expert.expert_status(root / "datasets" / "FiveK_expert_hf")
    print(f"FiveK 专家修图: {'✓' if ok else '…'} {note}\n")


def run_catalog_phase(phase: str) -> None:
    root = get_root()
    items = catalog.manifest(root)
    print(f"下载目录: {root}")
    print(f"HF 端点:  {os.environ.get('HF_ENDPOINT', 'https://hf-mirror.com')}")
    if shutil.which("aria2c"):
        print("aria2:    已安装 (大文件多线程)")
    else:
        print("aria2:    未安装 (可选: apt/brew install aria2)")
    catalog.run_phase(phase, items)
    catalog.print_status(items, {"mvp", "full", "bonus"}, root)


def run_section9(cmd: str, use_china: bool) -> int:
    if cmd == "watch":
        section9.cmd_watch()
        return 0

    order = section9.ORDER if cmd in ("section9", "all") else [cmd]
    print(f"\n{'=' * 72}\n开始 §9 下载 — {time.strftime('%Y-%m-%d %H:%M:%S')}\n{'=' * 72}")
    section9.print_overview()
    results = section9.run(order, use_china=use_china)
    print(f"\n{'=' * 72}")
    if all(results.values()):
        print("§9 全部完成 ✓")
        return 0
    failed = [k for k, v in results.items() if not v]
    print(f"§9 未完成: {', '.join(failed)} — 重跑同命令可断点续传")
    return 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="AI Photo Coach — unified download",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("cmd", choices=COMMANDS, help="download phase or task")
    parser.add_argument(
        "--root",
        type=Path,
        default=None,
        help="project root (default: repository root)",
    )
    parser.add_argument(
        "--endpoint",
        default=os.environ.get("HF_ENDPOINT", "https://hf-mirror.com"),
        help="HuggingFace endpoint",
    )
    parser.add_argument("--china", action="store_true", help="Places365: try OpenDataLab first")
    parser.add_argument("--expert", default="c", choices=list("abcde"), help="FiveK expert id")
    parser.add_argument("--shards", type=int, default=6, help="FiveK expert parquet shards")
    parser.add_argument("--interval", type=int, default=15, help="watch refresh seconds")
    args = parser.parse_args(argv)

    set_root(args.root or _ROOT)
    os.environ["HF_ENDPOINT"] = args.endpoint.rstrip("/")

    if args.cmd == "status":
        print_full_status()
        return 0

    if args.cmd in ("mvp", "full", "bonus", "ava"):
        run_catalog_phase(args.cmd)
        return 0

    if args.cmd == "expert":
        ok = expert.run_download(expert=args.expert, shards=args.shards)
        return 0 if ok else 1

    if args.cmd == "all":
        run_catalog_phase("bonus")
        rc = run_section9("section9", args.china)
        expert.run_download(expert=args.expert, shards=args.shards)
        print_full_status()
        return rc

    if args.cmd in ("section9", "watch", *section9.TASKS.keys()):
        if args.cmd == "watch":
            section9.cmd_watch(args.interval)
            return 0
        return run_section9(args.cmd, args.china)

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
