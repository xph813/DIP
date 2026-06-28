"""FiveK expert retouching parquet download (hf-mirror)."""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

from .paths import get_root

HF_REPO = "logasja/mit-adobe-fivek"
HF_MIRROR = "https://hf-mirror.com"


def download_shards(
    root: Path,
    expert: str = "c",
    n_shards: int = 6,
    split: str = "train",
) -> list[Path]:
    """Download parquet shards via aria2 from hf-mirror."""
    shard_dir = root / expert
    shard_dir.mkdir(parents=True, exist_ok=True)
    probe = shard_dir / f"{split}-00000-of-00044.parquet"
    if not probe.is_file():
        url0 = f"{HF_MIRROR}/datasets/{HF_REPO}/resolve/main/{expert}/{split}-00000-of-00044.parquet"
        print(f"下载 {probe.name} …")
        subprocess.run(
            [
                "aria2c", "-x16", "-s16", "--file-allocation=none",
                "-d", str(shard_dir), "-o", probe.name, url0,
            ],
            check=True,
        )

    existing = sorted(shard_dir.glob(f"{split}-*-of-*.parquet"))
    total = 44
    if existing:
        m = re.search(r"-of-(\d+)\.parquet$", existing[0].name)
        if m:
            total = int(m.group(1))

    paths: list[Path] = []
    for i in range(min(n_shards, total)):
        name = f"{split}-{i:05d}-of-{total:05d}.parquet"
        dest = shard_dir / name
        if dest.is_file():
            paths.append(dest)
            continue
        url = f"{HF_MIRROR}/datasets/{HF_REPO}/resolve/main/{expert}/{name}"
        print(f"下载 {name} …")
        subprocess.run(
            [
                "aria2c", "-x16", "-s16", "--file-allocation=none",
                "-d", str(shard_dir), "-o", name, url,
            ],
            check=True,
        )
        paths.append(dest)
    return paths


def expert_status(root: Path | None = None) -> tuple[bool, str]:
    root = root or get_root() / "datasets" / "FiveK_expert_hf"
    shards = list(root.glob("*/train-*-of-*.parquet"))
    cache = list(root.glob("cache_expert_*/input/*.jpg"))
    if cache:
        return True, f"已导出 {len(cache)} 对训练图"
    if shards:
        return False, f"parquet {len(shards)} 分片，待导出"
    return False, "未开始"


def run_download(expert: str = "c", shards: int = 6, root: Path | None = None) -> bool:
    root = root or get_root() / "datasets" / "FiveK_expert_hf"
    root.mkdir(parents=True, exist_ok=True)
    print(f"\n▶ FiveK 专家修图 (expert={expert}, shards={shards}) → {root}")
    try:
        paths = download_shards(root, expert=expert, n_shards=shards)
        print(f"✓ 已下载 {len(paths)} 个 parquet 分片")
        print("  导出训练对: python scripts/download_fivek_expert.py --skip-download")
        return True
    except subprocess.CalledProcessError as e:
        print(f"✗ 下载失败: {e}")
        print("  需要 aria2c: sudo apt install aria2  或  brew install aria2")
        return False
