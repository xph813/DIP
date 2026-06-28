#!/usr/bin/env python3
"""下载 timm Swin 预训练权重到 weights/swin/（国内源优先）。"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parent.parent
PIP_MIRROR = "https://pypi.tuna.tsinghua.edu.cn/simple"
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

# repo_id, 目标文件名, 最小字节
MODELS = {
    "tiny": ("timm/swin_tiny_patch4_window7_224.ms_in1k", "swin_tiny_patch4_window7_224.safetensors", 50_000_000),
    "base": ("timm/swin_base_patch4_window7_224.ms_in1k", "swin_base_patch4_window7_224.safetensors", 300_000_000),
    "large": ("timm/swin_large_patch4_window7_224.ms_in1k", "swin_large_patch4_window7_224.safetensors", 700_000_000),
}

# ModelScope 魔搭镜像（与 HF repo 同名）
MODELSCOPE_IDS = {
    "tiny": "timm/swin_tiny_patch4_window7_224.ms_in1k",
    "base": "timm/swin_base_patch4_window7_224.ms_in1k",
    "large": "timm/swin_large_patch4_window7_224.ms_in1k",
}


def fmt(n: float) -> str:
    for u in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.1f}{u}" if u != "B" else f"{int(n)}B"
        n /= 1024
    return f"{n:.1f}TB"


def log(msg: str) -> None:
    print(msg, flush=True)


def file_ok(p: Path, min_b: int) -> bool:
    return p.is_file() and p.stat().st_size >= min_b


def copy_safetensors(src_dir: Path, dest: Path) -> bool:
    for name in ("model.safetensors", dest.name):
        src = src_dir / name
        if src.is_file():
            if src.resolve() != dest.resolve():
                shutil.copy2(src, dest)
            return file_ok(dest, 50_000_000)
    for f in src_dir.rglob("model.safetensors"):
        if f.is_file():
            shutil.copy2(f, dest)
            return file_ok(dest, 50_000_000)
    return False


def modelscope_download(which: str, dest: Path, min_b: int) -> bool:
    log("  [镜像 1/3] ModelScope 魔搭 (国内 CDN，仅 model.safetensors)")
    try:
        try:
            from modelscope.hub.file_download import model_file_download
        except ImportError:
            subprocess.check_call(
                [sys.executable, "-m", "pip", "install", "modelscope", "-i", PIP_MIRROR],
            )
            from modelscope.hub.file_download import model_file_download

        repo = MODELSCOPE_IDS[which]
        cache = dest.parent / ".modelscope_cache"
        log(f"  → ModelScope 单文件下载 {repo}/model.safetensors ...")
        path = model_file_download(
            repo, "model.safetensors",
            cache_dir=str(cache),
            local_dir=str(dest.parent),
        )
        src = Path(path) if path else dest.parent / "model.safetensors"
        if src.is_file() and src.resolve() != dest.resolve():
            shutil.copy2(src, dest)
        if file_ok(dest, min_b):
            log(f"  ✓ ModelScope → {dest} ({fmt(dest.stat().st_size)})")
            return True
    except Exception as e:
        log(f"  ✗ ModelScope 失败: {e}")
    return file_ok(dest, min_b)


def hf_mirror_url(repo: str, filename: str) -> str:
    from huggingface_hub import hf_hub_url

    endpoint = os.environ["HF_ENDPOINT"].rstrip("/")
    url = hf_hub_url(repo, filename, repo_type="model")
    return url.replace("https://huggingface.co", endpoint)


def aria2_download(url: str, dest: Path, desc: str, min_b: int) -> bool:
    aria2 = shutil.which("aria2c")
    if not aria2:
        return False
    if file_ok(dest, min_b):
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    log(f"  → aria2 16 线程 [{desc}]")
    r = subprocess.run([
        aria2, "-x", "16", "-s", "16", "-k", "1M", "-c",
        "--file-allocation=none", "-d", str(dest.parent), "-o", dest.name, url,
    ])
    ok = r.returncode == 0 and file_ok(dest, min_b)
    log(f"  {'✓' if ok else '✗'} aria2 {dest.name} ({fmt(dest.stat().st_size) if dest.is_file() else '0B'})")
    return ok


def http_download(url: str, dest: Path, desc: str, min_b: int) -> bool:
    try:
        from tqdm import tqdm
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "tqdm", "-i", PIP_MIRROR])
        from tqdm import tqdm

    if file_ok(dest, min_b):
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    existing = dest.stat().st_size if dest.is_file() else 0
    headers = {"User-Agent": "Mozilla/5.0 AI-Photo-Coach/1.0"}
    total: Optional[int] = None
    try:
        req = urllib.request.Request(url, method="HEAD", headers=headers)
        with urllib.request.urlopen(req, timeout=30) as r:
            total = int(r.headers.get("Content-Length", 0)) or None
    except Exception:
        pass
    if existing:
        headers["Range"] = f"bytes={existing}-"
    mode = "ab" if existing else "wb"
    log(f"  → HTTP+tqdm [{desc}]")
    try:
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=180) as resp:
            bar = tqdm(
                total=total, initial=existing, unit="B", unit_scale=True,
                desc=desc[:36], dynamic_ncols=True,
            )
            with open(dest, mode) as f:
                while True:
                    chunk = resp.read(512 * 1024)
                    if not chunk:
                        break
                    f.write(chunk)
                    bar.update(len(chunk))
            bar.close()
        return file_ok(dest, min_b)
    except Exception as e:
        log(f"  ✗ HTTP 失败: {e}")
        return file_ok(dest, min_b)


def hf_mirror_download(which: str, dest: Path, min_b: int) -> bool:
    log("  [镜像 2/3] hf-mirror + aria2")
    os.environ["HF_ENDPOINT"] = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com")
    repo, _, _ = MODELS[which]
    url = hf_mirror_url(repo, "model.safetensors")
    tmp = dest.parent / "model.safetensors"
    if aria2_download(url, tmp, dest.name, min_b):
        if tmp.resolve() != dest.resolve():
            shutil.copy2(tmp, dest)
        return file_ok(dest, min_b)

    log("  [镜像 3/3] hf-mirror + tqdm / huggingface_hub")
    if http_download(url, tmp, dest.name, min_b):
        if tmp.resolve() != dest.resolve():
            shutil.copy2(tmp, dest)
        return file_ok(dest, min_b)

    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "huggingface_hub", "-i", PIP_MIRROR],
        )
        from huggingface_hub import hf_hub_download

    endpoint = os.environ["HF_ENDPOINT"]
    for i, wait in enumerate([5, 15, 30, 60], 1):
        log(f"  → hf_hub_download 第 {i} 次 (endpoint={endpoint})")
        try:
            path = hf_hub_download(
                repo_id=repo, filename="model.safetensors",
                local_dir=str(dest.parent), endpoint=endpoint,
            )
            src = Path(path)
            if src.resolve() != dest.resolve():
                shutil.copy2(src, dest)
            if file_ok(dest, min_b):
                return True
        except Exception as e:
            log(f"  ✗ {e}")
        if i < 4:
            time.sleep(wait)
    return file_ok(dest, min_b)


def download(which: str) -> Path:
    repo, fname, min_b = MODELS[which]
    dest_dir = ROOT / "weights" / "swin"
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / fname

    if file_ok(dest, min_b):
        log(f"✓ 已存在 {dest} ({fmt(dest.stat().st_size)})")
        return dest

    # 清除误放的 tiny 体积占位文件（109MB ≠ base 336MB）
    if dest.is_file() and not file_ok(dest, min_b):
        log(f"  移除不完整文件 {dest.name} ({fmt(dest.stat().st_size)})")
        dest.unlink()

    log(f"\n▶ Swin-{which} ← {repo}")
    log(f"  目标: {dest}")
    log(f"  国内镜像: ModelScope → hf-mirror (aria2/tqdm)")

    if modelscope_download(which, dest, min_b):
        return dest
    if hf_mirror_download(which, dest, min_b):
        log(f"✓ 完成 {dest} ({fmt(dest.stat().st_size)})")
        return dest

    raise SystemExit(f"下载失败: {dest}（可手动设置 HF_ENDPOINT=https://hf-mirror.com 重试）")


def main() -> None:
    ap = argparse.ArgumentParser(description="下载 Swin 预训练权重（国内源优先）")
    ap.add_argument("model", choices=list(MODELS.keys()), nargs="?", default="base")
    ap.add_argument("--endpoint", default=None, help="HF 镜像，默认 https://hf-mirror.com")
    args = ap.parse_args()
    if args.endpoint:
        os.environ["HF_ENDPOINT"] = args.endpoint.rstrip("/")
    download(args.model)


if __name__ == "__main__":
    main()
