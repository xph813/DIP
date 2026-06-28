"""HTTP / HuggingFace / aria2 download helpers."""
from __future__ import annotations

import os
import shutil
import ssl
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Optional

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None  # type: ignore[assignment,misc]

AVA_MIN_ZIP = 30 * 1024**3


def fmt_size(n: float) -> str:
    for u in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024:
            return f"{n:.1f}{u}" if u != "B" else f"{int(n)}B"
        n /= 1024
    return f"{n:.1f}PB"


def file_ok(path: Path, min_bytes: int = 1024) -> bool:
    return path.is_file() and path.stat().st_size >= min_bytes


def dir_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    total = 0
    for f in path.rglob("*"):
        if f.is_file() and not f.name.endswith((".lock", ".metadata")):
            total += f.stat().st_size
    return total


def ava_has_images(ava: Path) -> bool:
    n = 0
    for p in ava.rglob("*"):
        if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg"):
            n += 1
            if n >= 50:
                return True
    return False


def ensure_hf_hub() -> None:
    try:
        import huggingface_hub  # noqa: F401
    except ImportError:
        print("缺少 huggingface_hub，请运行: pip install huggingface_hub tqdm")
        sys.exit(1)


def curl_download(
    url: str,
    dest: Path,
    desc: str,
    min_bytes: int = 1024,
    extra_headers: Optional[list[str]] = None,
) -> bool:
    curl = shutil.which("curl")
    if not curl:
        return False
    dest.parent.mkdir(parents=True, exist_ok=True)
    print("  → curl 下载 ...")
    cmd = [curl, "-L", "--fail", "-C", "-", "--retry", "3", "--retry-delay", "5"]
    for h in extra_headers or []:
        cmd.extend(["-H", h])
    cmd.extend(["-o", str(dest), url])
    r = subprocess.run(cmd, capture_output=False)
    ok = r.returncode == 0 and file_ok(dest, min_bytes)
    print(f"  {'✓' if ok else '✗'} curl {desc[:36]}")
    return ok


def http_download(
    url: str,
    dest: Path,
    desc: str,
    min_bytes: int = 1024,
    extra_headers: Optional[dict[str, str]] = None,
) -> bool:
    if tqdm is None:
        print("请先: pip install tqdm")
        sys.exit(1)

    dest.parent.mkdir(parents=True, exist_ok=True)
    existing = dest.stat().st_size if dest.is_file() else 0
    headers = {"User-Agent": "Mozilla/5.0 AI-Photo-Coach/1.0"}
    if extra_headers:
        headers.update(extra_headers)
    if existing:
        headers["Range"] = f"bytes={existing}-"

    def _read(resp):
        total = int(resp.headers.get("Content-Length", 0)) or None
        if existing and resp.headers.get("Content-Range"):
            chunk = int(resp.headers.get("Content-Length", 0)) or None
            total = existing + chunk if chunk else total
        mode = "ab" if existing else "wb"
        bar = tqdm(
            total=total,
            initial=existing,
            unit="B",
            unit_scale=True,
            desc=desc[:40],
            dynamic_ncols=True,
        )
        with open(dest, mode) as f:
            while True:
                data = resp.read(256 * 1024)
                if not data:
                    break
                f.write(data)
                bar.update(len(data))
        bar.close()

    for ctx in (None, ssl.create_default_context()):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=120, context=ctx) as resp:
                _read(resp)
            if file_ok(dest, min_bytes):
                return True
        except Exception as e:
            print(f"  ✗ HTTP 失败: {e}")
    curl_hdrs = [f"{k}: {v}" for k, v in (extra_headers or {}).items()]
    return curl_download(url, dest, desc, min_bytes, extra_headers=curl_hdrs)


def http_download_urls(
    urls: list[str],
    dest: Path,
    desc: str,
    min_bytes: int = 1024,
    extra_headers: Optional[dict[str, str]] = None,
) -> bool:
    seen: set[str] = set()
    for url in urls:
        if not url or url in seen:
            continue
        seen.add(url)
        print(f"  尝试: {url[:70]}...")
        if http_download(url, dest, desc, min_bytes, extra_headers=extra_headers):
            return True
    return False


def hf_file_url(repo: str, filename: str, repo_type: str) -> str:
    from huggingface_hub import hf_hub_url

    endpoint = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com").rstrip("/")
    url = hf_hub_url(repo, filename, repo_type=repo_type)
    return url.replace("https://huggingface.co", endpoint)


def aria2_download(url: str, dest: Path, desc: str, min_bytes: int = AVA_MIN_ZIP) -> bool:
    aria2 = shutil.which("aria2c")
    if not aria2:
        return False
    dest.parent.mkdir(parents=True, exist_ok=True)
    if file_ok(dest, min_bytes):
        return True
    print(f"  → aria2 多线程: {dest.name}")
    r = subprocess.run([
        aria2, "-x", "16", "-s", "16", "-k", "1M", "-c",
        "--file-allocation=none", "-d", str(dest.parent), "-o", dest.name, url,
    ])
    return r.returncode == 0 and file_ok(dest, min_bytes)


def download_url(url: str, dest: Path, desc: str, min_bytes: int = 1024) -> bool:
    """Large files: aria2 first, then HTTP."""
    if aria2_download(url, dest, desc, min_bytes=min_bytes):
        return True
    return http_download(url, dest, desc, min_bytes)


def hf_download_file(
    repo: str,
    filename: str,
    dest_dir: Path,
    repo_type: str,
    desc: str,
    min_bytes: int = 1024,
) -> bool:
    ensure_hf_hub()
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_file = dest_dir / filename
    if file_ok(dest_file, min_bytes):
        return True

    url = hf_file_url(repo, filename, repo_type)
    if aria2_download(url, dest_file, desc, min_bytes=min_bytes):
        return True

    from huggingface_hub import hf_hub_download

    waits = [10, 30, 60, 120, 300, 600]
    endpoint = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com")
    for i, wait in enumerate(waits, 1):
        print(f"  → HF 单文件 {filename} (第 {i}/{len(waits)} 次)")
        try:
            path = hf_hub_download(
                repo_id=repo,
                filename=filename,
                repo_type=repo_type,
                local_dir=str(dest_dir),
                endpoint=endpoint,
            )
            if file_ok(Path(path), min_bytes):
                print(f"  ✓ {desc}")
                return True
        except Exception as e:
            print(f"  ✗ {e}")
        if i < len(waits):
            print(f"  等待 {wait}s ...")
            time.sleep(wait)
    return file_ok(dest_file, min_bytes)


def hf_cli_download(repo: str, dest_dir: Path, repo_type: str) -> bool:
    env = os.environ.copy()
    env.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    cmd = [
        sys.executable, "-m", "huggingface_hub.cli.hf", "download",
        repo, "--local-dir", str(dest_dir),
    ]
    if repo_type and repo_type != "model":
        cmd.extend(["--repo-type", repo_type])
    print(f"  → hf download {repo} ...")
    r = subprocess.run(cmd, env=env)
    return r.returncode == 0


def hf_download_repo(repo: str, dest_dir: Path, repo_type: str, desc: str) -> bool:
    ensure_hf_hub()
    dest_dir.mkdir(parents=True, exist_ok=True)
    if dest_dir.exists() and any(dest_dir.rglob("*")):
        if repo_type == "model" and any(dest_dir.rglob("*.safetensors")):
            return True
        if repo_type == "dataset" and any(dest_dir.iterdir()):
            return True

    from huggingface_hub import snapshot_download

    endpoint = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com")
    print(f"  → HF snapshot {repo} → {dest_dir}")
    for attempt in range(1, 4):
        try:
            snapshot_download(
                repo_id=repo,
                repo_type=repo_type,
                local_dir=str(dest_dir),
                endpoint=endpoint,
                max_workers=4,
            )
            print(f"  ✓ {desc}")
            return True
        except Exception as e:
            print(f"  ✗ HF snapshot 第 {attempt} 次失败: {e}")
            if attempt < 3:
                time.sleep(10 * attempt)
    if hf_cli_download(repo, dest_dir, repo_type):
        print(f"  ✓ {desc} (hf cli)")
        return True
    return False


def extract_zip(zip_path: Path, dest: Path) -> None:
    print(f"  → 解压 {zip_path.name} ...")
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as z:
        z.extractall(dest)


def extract_ava(ava: Path) -> None:
    if ava_has_images(ava):
        return
    images = ava / "images"
    for z in sorted(ava.rglob("*.zip"), key=lambda p: -p.stat().st_size):
        if z.name == "ava_meta_github.zip" or z.stat().st_size < AVA_MIN_ZIP:
            continue
        extract_zip(z, images)
        if ava_has_images(ava):
            return
