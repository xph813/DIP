#!/usr/bin/env python3
"""从 Unsplash 下载参考图并建索引（需 UNSPLASH_ACCESS_KEY 环境变量）。

用法:
  export UNSPLASH_ACCESS_KEY=your_key
  python data/fetch_unsplash_refs.py --query "landscape golden hour" --max 30
  python data/build_faiss_index.py --config default.yaml  # 或合并到 user_refs
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def fetch_search(query: str, max_n: int, out_dir: Path, access_key: str) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    url = (
        "https://api.unsplash.com/search/photos?"
        + urllib.parse.urlencode({"query": query, "per_page": min(max_n, 30)})
    )
    req = urllib.request.Request(url, headers={"Authorization": f"Client-ID {access_key}"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode())
    paths: list[str] = []
    for i, item in enumerate(data.get("results", [])[:max_n]):
        dl = item.get("urls", {}).get("small") or item.get("urls", {}).get("regular")
        if not dl:
            continue
        dest = out_dir / f"unsplash_{i:03d}_{item.get('id', i)}.jpg"
        if not dest.is_file():
            urllib.request.urlretrieve(dl, dest)
        paths.append(str(dest.resolve()))
        meta = {
            "id": item.get("id"),
            "description": item.get("description") or item.get("alt_description"),
            "user": (item.get("user") or {}).get("name"),
            "query": query,
        }
        (out_dir / f"{dest.stem}.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    return paths


def main() -> None:
    ap = argparse.ArgumentParser(description="Unsplash 参考图下载")
    ap.add_argument("--query", default="photography landscape")
    ap.add_argument("--max", type=int, default=20)
    ap.add_argument("--output", default="datasets/unsplash_refs")
    args = ap.parse_args()

    key = os.environ.get("UNSPLASH_ACCESS_KEY", "")
    if not key:
        print("请设置环境变量 UNSPLASH_ACCESS_KEY")
        print("示例: export UNSPLASH_ACCESS_KEY=xxx")
        print("然后: python data/build_user_faiss_index.py --folder datasets/unsplash_refs")
        sys.exit(1)

    out = ROOT / args.output
    paths = fetch_search(args.query, args.max, out, key)
    print(f"下载 {len(paths)} 张 → {out}")
    print(f"建索引: python data/build_user_faiss_index.py --folder {out}")


if __name__ == "__main__":
    main()
