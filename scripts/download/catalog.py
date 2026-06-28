"""MVP / Full / Bonus download catalog (AVA, Swin, U2-Net, etc.)."""
from __future__ import annotations

import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

from . import fetch
from .paths import get_root

PHASES = {
    "mvp": {"mvp"},
    "full": {"mvp", "full"},
    "bonus": {"mvp", "full", "bonus"},
    "all": {"mvp", "full", "bonus"},
    "ava": {"ava_only"},
}


@dataclass
class Item:
    id: str
    name: str
    phase: str
    dest: Path
    size: int
    hf_repo: str = ""
    hf_file: str = ""
    hf_type: str = "model"
    url: str = ""
    urls: list[str] = field(default_factory=list)
    min_bytes: int = 1024
    manual: bool = False
    manual_note: str = ""
    done: Optional[Callable[[], bool]] = None

    def progress(self) -> int:
        if self.done and self.done():
            return self.size
        if self.id == "ava_images":
            ava = self.dest.parent.parent
            best = 0
            for sub in ("hf", "images"):
                best = max(best, fetch.dir_bytes(ava / sub))
            z = ava / "hf" / "AVA_dataset.zip"
            if z.is_file():
                best = max(best, z.stat().st_size)
            return best
        if self.hf_repo and self.dest.name == ".done":
            return fetch.dir_bytes(self.dest.parent)
        if self.dest.is_file():
            return self.dest.stat().st_size
        return 0

    def finished(self) -> bool:
        if self.done:
            return self.done()
        return fetch.file_ok(self.dest)


def manifest(root: Path | None = None) -> list[Item]:
    root = root or get_root()
    ava = root / "datasets" / "AVA"
    kupcp = root / "datasets" / "KU-PCP"
    unsplash = root / "datasets" / "Unsplash-Lite"
    swin = root / "weights" / "swin"
    u2net = root / "weights" / "u2net"
    rtdetr = root / "weights" / "rtdetr"
    qwen = root / "weights" / "qwen2.5-vl"
    pix2pix = root / "weights" / "instruct-pix2pix"

    return [
        Item(
            id="ava_meta",
            name="AVA 元数据",
            phase="mvp",
            dest=ava / "ava_meta_github.zip",
            size=15 * 1024**2,
            url="https://github.com/ylogx/aesthetics/archive/refs/heads/master.zip",
            done=lambda: (ava / "meta" / "aesthetics-master" / "data" / "ava").exists()
            or fetch.file_ok(ava / "ava_meta_github.zip", 1_000_000),
        ),
        Item(
            id="ava_images",
            name="AVA 全量图片 (~33GB zip)",
            phase="mvp",
            dest=ava / "images" / ".done",
            size=33 * 1024**3,
            hf_repo="Iceclear/AVA",
            hf_file="AVA_dataset.zip",
            hf_type="dataset",
            done=lambda: fetch.ava_has_images(ava),
        ),
        Item(
            id="swin_tiny",
            name="Swin-Tiny 预训练 (timm)",
            phase="mvp",
            dest=swin / "model.safetensors",
            size=110 * 1024**2,
            hf_repo="timm/swin_tiny_patch4_window7_224.ms_in1k",
            hf_file="model.safetensors",
        ),
        Item(
            id="u2net_onnx",
            name="U2-Net ONNX",
            phase="full",
            dest=u2net / "u2net.onnx",
            size=176 * 1024**2,
            hf_repo="fofr/comfyui",
            hf_file="rembg/u2net.onnx",
            urls=[
                "https://ghproxy.net/https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2net.onnx",
                "https://mirror.ghproxy.com/https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2net.onnx",
            ],
            min_bytes=100_000_000,
            done=lambda: fetch.file_ok(u2net / "u2net.onnx", 100_000_000),
        ),
        Item(
            id="u2net_pth",
            name="U2-Net pth (手动)",
            phase="full",
            dest=u2net / "u2net.pth",
            size=176 * 1024**2,
            manual=True,
            manual_note="百度网盘 https://pan.baidu.com/s/1WjwyEwDiaUjBbx_QxcXBwQ 提取码 pf9k",
            done=lambda: fetch.file_ok(u2net / "u2net.pth", 100_000_000)
            or fetch.file_ok(u2net / "u2net.onnx", 100_000_000),
        ),
        Item(
            id="kupcp",
            name="KU-PCP 构图数据集",
            phase="full",
            dest=kupcp / "KU_PCP_Dataset.zip",
            size=508 * 1024**2,
            url="http://mcl.korea.ac.kr/research/Submitted/jtlee_JVCIR2018/KU_PCP_Dataset.zip",
            done=lambda: (kupcp / "KU_PCP_Dataset").is_dir()
            or fetch.file_ok(kupcp / "KU_PCP_Dataset.zip", 400_000_000),
        ),
        Item(
            id="rtdetr",
            name="RT-DETR-L",
            phase="full",
            dest=rtdetr / "rtdetr-l.pt",
            size=65 * 1024**2,
            urls=[
                "https://ghproxy.net/https://github.com/ultralytics/assets/releases/download/v8.3.0/rtdetr-l.pt",
                "https://mirror.ghproxy.com/https://github.com/ultralytics/assets/releases/download/v8.3.0/rtdetr-l.pt",
                "https://github.com/ultralytics/assets/releases/download/v8.3.0/rtdetr-l.pt",
            ],
            min_bytes=50_000_000,
        ),
        Item(
            id="unsplash_lite",
            name="Unsplash Lite",
            phase="bonus",
            dest=unsplash / "unsplash-lite.tar",
            size=700 * 1024**2,
            urls=[
                "https://unsplash.com/data/lite/1.4.0",
                "https://unsplash.com/data/lite/1.3.0",
                "https://unsplash.com/data/lite/latest",
            ],
            min_bytes=500_000_000,
            done=lambda: fetch.file_ok(unsplash / "unsplash-lite.tar", 500_000_000)
            or any(f.stat().st_size > 500_000_000 for f in unsplash.glob("*.tar") if f.is_file()),
        ),
        Item(
            id="qwen_vl",
            name="Qwen2.5-VL-7B-Instruct",
            phase="bonus",
            dest=qwen / ".done",
            size=16 * 1024**3,
            hf_repo="Qwen/Qwen2.5-VL-7B-Instruct",
            hf_type="model",
            done=lambda: qwen.exists() and any(qwen.rglob("*.safetensors")),
        ),
        Item(
            id="instruct_pix2pix",
            name="InstructPix2Pix",
            phase="bonus",
            dest=pix2pix / ".done",
            size=8 * 1024**3,
            hf_repo="timbrooks/instruct-pix2pix",
            hf_type="model",
            done=lambda: pix2pix.exists() and any(pix2pix.rglob("*.safetensors")),
        ),
    ]


def download_one(item: Item) -> bool:
    if item.finished():
        print(f"⏭  已完成: {item.name}")
        return True
    if item.manual:
        print(f"⚠  需手动: {item.name}")
        print(f"   {item.manual_note}")
        return False

    print(f"\n▶ {item.name}  (~{fetch.fmt_size(item.size)})")
    ok = False
    min_sz = item.min_bytes

    if item.hf_file:
        if item.id == "ava_images":
            dest = item.dest.parent.parent / "hf"
            min_sz = fetch.AVA_MIN_ZIP
        else:
            dest = item.dest.parent
        ok = fetch.hf_download_file(
            item.hf_repo, item.hf_file, dest, item.hf_type, item.name, min_bytes=min_sz,
        )
        if ok:
            src = dest / item.hf_file
            if src.is_file() and src.resolve() != item.dest.resolve():
                shutil.copy2(src, item.dest)
            ok = fetch.file_ok(item.dest, min_sz)
    elif item.hf_repo:
        dest = item.dest.parent if item.dest.name == ".done" else item.dest.parent
        ok = fetch.hf_download_repo(item.hf_repo, dest, item.hf_type, item.name)
        if ok and item.hf_file == "" and item.dest.suffix in (".safetensors", ".pt", ".pth", ".onnx"):
            found = list(dest.rglob(f"*{item.dest.suffix}"))
            if found:
                shutil.copy2(found[0], item.dest)
        elif ok and item.id == "swin_tiny":
            found = list(dest.rglob("model.safetensors"))
            if found and not item.dest.exists():
                shutil.copy2(found[0], item.dest)

    if not ok:
        fallback = list(item.urls)
        if item.url:
            fallback.append(item.url)
        if fallback:
            hdrs = None
            if item.id == "unsplash_lite":
                hdrs = {"Referer": "https://unsplash.com/data"}
            ok = fetch.http_download_urls(fallback, item.dest, item.name, min_sz, extra_headers=hdrs)

    if not ok:
        print(f"  ✗ 失败: {item.name}")
        if item.id == "unsplash_lite":
            print("    Unsplash 官方近期常 403，可浏览器手动下载:")
            print("    https://unsplash.com/data/lite/1.4.0")
            print(f"    保存到: {item.dest}")
            print("    或跳过（训练/推理不依赖此项）")
        return False

    if item.dest.name == ".done" and item.hf_repo:
        item.dest.touch()

    if item.id == "ava_images":
        fetch.extract_ava(item.dest.parent.parent)
        if fetch.ava_has_images(item.dest.parent.parent):
            item.dest.parent.mkdir(parents=True, exist_ok=True)
            item.dest.touch()
    elif item.id == "ava_meta" and fetch.file_ok(item.dest, 100_000):
        fetch.extract_zip(item.dest, item.dest.parent / "meta")
    elif item.id == "kupcp" and fetch.file_ok(item.dest, 400_000_000):
        fetch.extract_zip(item.dest, item.dest.parent)

    return True


def print_status(items: list[Item], phases: set[str], root: Path) -> None:
    filtered = [i for i in items if i.phase in phases or (phases == {"ava_only"} and i.id == "ava_images")]
    print("\n" + "=" * 68)
    print(f"  AI Photo Coach — 基础数据  →  {root}")
    print(f"  HF_ENDPOINT = {__import__('os').environ.get('HF_ENDPOINT', 'https://hf-mirror.com')}")
    print("=" * 68)
    print(f"{'':3} {'项目':<32} {'进度':<22} {'大小'}")
    print("-" * 68)
    done_b = total_b = 0
    for item in filtered:
        total_b += item.size
        if item.finished():
            done_b += item.size
            st, prog = "✓", "100%"
        elif item.manual:
            st, prog = "手", "需手动"
        else:
            st = "…"
            got = item.progress()
            pct = got / item.size * 100 if item.size else 0
            prog = f"{pct:.1f}% ({fetch.fmt_size(got)})"
        print(f"{st:<3} {item.name:<32} {prog:<22} {fetch.fmt_size(item.size)}")
    print("-" * 68)
    if total_b:
        print(f"  已完成 {fetch.fmt_size(done_b)} / {fetch.fmt_size(total_b)} ({done_b/total_b*100:.1f}%)")
    print()


def run_phase(phase: str, items: list[Item]) -> None:
    if phase == "ava":
        targets = [i for i in items if i.id == "ava_images"]
    else:
        targets = [i for i in items if i.phase in PHASES[phase]]
    for item in targets:
        download_one(item)
