#!/usr/bin/env python3
"""从 hf-mirror 下载 MIT FiveK 专家修图（logasja/mit-adobe-fivek，WebP parquet）并导出训练对。"""
from __future__ import annotations

import argparse
import subprocess
import sys
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

HF_REPO = "logasja/mit-adobe-fivek"
HF_MIRROR = "https://hf-mirror.com"
DEFAULT_ROOT = ROOT / "datasets" / "FiveK_expert_hf"


def _webp_bytes_to_bgr(data: bytes) -> np.ndarray | None:
    try:
        rgb = np.array(Image.open(BytesIO(data)).convert("RGB"))
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    except Exception:
        return None


def download_shards(root: Path, expert: str, n_shards: int, split: str = "train") -> list[Path]:
    """aria2 多线程从 hf-mirror 下载 parquet 分片。"""
    shard_dir = root / expert
    shard_dir.mkdir(parents=True, exist_ok=True)
    # 先探测分片总数
    probe = shard_dir / f"{split}-00000-of-00044.parquet"
    if not probe.is_file():
        url0 = f"{HF_MIRROR}/datasets/{HF_REPO}/resolve/main/{expert}/{split}-00000-of-00044.parquet"
        subprocess.run(
            ["aria2c", "-x16", "-s16", "--file-allocation=none", "-d", str(shard_dir),
             "-o", probe.name, url0],
            check=True,
        )
    # 从已下载分片读 metadata 推断总数
    import re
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
            ["aria2c", "-x16", "-s16", "--file-allocation=none", "-d", str(shard_dir),
             "-o", name, url],
            check=True,
        )
        paths.append(dest)
    return paths


def export_pairs(parquet_paths: list[Path], cache_dir: Path) -> int:
    """parquet → cache/input/*.jpg + cache/target/*.jpg"""
    cache_in = cache_dir / "input"
    cache_tgt = cache_dir / "target"
    cache_in.mkdir(parents=True, exist_ok=True)
    cache_tgt.mkdir(parents=True, exist_ok=True)
    n_new = 0
    for pq_path in parquet_paths:
        table = pq.read_table(pq_path, columns=["original", "augmented"])
        rows = table.to_pydict()
        for orig, aug in zip(rows["original"], rows["augmented"]):
            stem = Path(orig["path"]).stem
            ip, tp = cache_in / f"{stem}.jpg", cache_tgt / f"{stem}.jpg"
            if ip.is_file() and tp.is_file():
                continue
            inp = _webp_bytes_to_bgr(orig["bytes"])
            tgt = _webp_bytes_to_bgr(aug["bytes"])
            if inp is None or tgt is None:
                continue
            cv2.imwrite(str(ip), inp, [cv2.IMWRITE_JPEG_QUALITY, 95])
            cv2.imwrite(str(tp), tgt, [cv2.IMWRITE_JPEG_QUALITY, 95])
            n_new += 1
    return n_new


def main() -> None:
    ap = argparse.ArgumentParser(description="hf-mirror 下载 FiveK 专家修图并导出 LUT 训练对")
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--expert", default="c", choices=list("abcde"))
    ap.add_argument("--shards", type=int, default=6, help="下载 train 分片数（每片约 80 对、~2GB）")
    ap.add_argument("--skip-download", action="store_true", help="仅导出已有 parquet")
    args = ap.parse_args()

    cache_dir = args.root / f"cache_expert_{args.expert}"
    if args.skip_download:
        paths = sorted((args.root / args.expert).glob("train-*-of-*.parquet"))
    else:
        paths = download_shards(args.root, args.expert, args.shards)
    print(f"parquet 分片: {len(paths)}")
    n = export_pairs(paths, cache_dir)
    n_total = len(list((cache_dir / "input").glob("*.jpg")))
    print(f"本次新导出 {n} 对，累计 {n_total} 对 → {cache_dir}")


if __name__ == "__main__":
    main()
