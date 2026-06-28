#!/usr/bin/env python3
"""检查并整理 ai_photo_coach 数据/权重目录。"""
from __future__ import annotations

import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def fmt(n: int) -> str:
    for u in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.1f}{u}" if u != "B" else f"{n}B"
        n /= 1024
    return f"{n:.1f}TB"


def ok_file(p: Path, min_b: int) -> bool:
    return p.is_file() and p.stat().st_size >= min_b


def clean_mac_junk(root: Path) -> int:
    n = 0
    for p in root.rglob("._*"):
        if p.is_file():
            p.unlink()
            n += 1
    for p in root.rglob(".DS_Store"):
        if p.is_file():
            p.unlink()
            n += 1
    for p in root.rglob("*.safetensors.*"):
        # HF 未完成的临时文件，如 .safetensors.WR8VoflrCu
        if p.is_file() and p.name.startswith("."):
            p.unlink()
            n += 1
    return n


def count_jpg(d: Path) -> int:
    return sum(1 for p in d.rglob("*") if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg") and not p.name.startswith("._"))


def fix_layout(root: Path) -> list[str]:
    actions: list[str] = []
    swin = root / "weights" / "swin"
    src = swin / "model.safetensors"
    dst = swin / "swin_tiny_patch4_window7_224.safetensors"
    if ok_file(src, 50_000_000) and not dst.exists():
        shutil.copy2(src, dst)
        actions.append(f"swin: 复制 model.safetensors → {dst.name}")
    elif ok_file(dst, 50_000_000):
        actions.append("swin: 标准文件名已存在")

    ava_img = root / "datasets" / "AVA" / "images" / "AVA_dataset" / "image"
    ava_flat = root / "datasets" / "AVA" / "images" / "image"
    if ava_img.is_dir() and not ava_flat.exists():
        actions.append(f"AVA 图片路径: datasets/AVA/images/AVA_dataset/image/ ({count_jpg(ava_img)} 张)")
    return actions


def check_all(root: Path) -> list[tuple[str, str, str]]:
    """返回 (名称, 状态✓/✗/△, 说明)"""
    ava = root / "datasets" / "AVA"
    kupcp = root / "datasets" / "KU-PCP"
    unsplash = root / "datasets" / "Unsplash-Lite"
    results: list[tuple[str, str, str]] = []

    meta_ok = (ava / "meta" / "aesthetics-master" / "data" / "ava").is_dir()
    n_ava = count_jpg(ava)
    ava_ok = n_ava >= 200_000
    results.append(("AVA 元数据", "✓" if meta_ok else "✗", "meta/aesthetics-master/data/ava"))
    results.append(("AVA 全量图片", "✓" if ava_ok else "✗", f"{n_ava:,} 张 jpg (期望 ~255,508)"))

    swin = root / "weights" / "swin"
    swin_ok = ok_file(swin / "swin_tiny_patch4_window7_224.safetensors", 50_000_000) or ok_file(
        swin / "model.safetensors", 50_000_000
    )
    results.append(("Swin-Tiny 预训练", "✓" if swin_ok else "✗", str(swin)))

    u2 = root / "weights" / "u2net" / "u2net.onnx"
    results.append(("U2-Net ONNX", "✓" if ok_file(u2, 100_000_000) else "✗", fmt(u2.stat().st_size) if u2.is_file() else "缺失"))

    kupcp_zip = ok_file(kupcp / "KU_PCP_Dataset.zip", 400_000_000)
    kupcp_dir = (kupcp / "train_img").is_dir() and (kupcp / "test_img").is_dir()
    n_train = count_jpg(kupcp / "train_img") if kupcp_dir else 0
    n_test = count_jpg(kupcp / "test_img") if kupcp_dir else 0
    kupcp_ok = kupcp_zip or (kupcp_dir and n_train > 1000)
    results.append(("KU-PCP", "✓" if kupcp_ok else "✗", f"zip={kupcp_zip}, train={n_train}, test={n_test}"))

    rtdetr = root / "weights" / "rtdetr" / "rtdetr-l.pt"
    results.append(("RT-DETR-L", "✓" if ok_file(rtdetr, 50_000_000) else "✗", fmt(rtdetr.stat().st_size) if rtdetr.is_file() else "缺失"))

    uns = root / "datasets" / "Unsplash-Lite" / "unsplash-lite.tar"
    results.append(("Unsplash Lite", "✓" if ok_file(uns, 200_000_000) else "△", fmt(uns.stat().st_size) if uns.is_file() else "缺失(可选)"))

    qwen = root / "weights" / "qwen2.5-vl"
    q_shards = list(qwen.glob("model-*-of-*.safetensors")) if qwen.is_dir() else []
    qwen_ok = len(q_shards) >= 5 and ok_file(qwen / "config.json", 100)
    results.append(("Qwen2.5-VL-7B", "✓" if qwen_ok else "✗", f"{len(q_shards)} 分片 safetensors"))

    pix = root / "weights" / "instruct-pix2pix"
    unet_w = pix / "unet" / "diffusion_pytorch_model.safetensors"
    vae_w = pix / "vae" / "diffusion_pytorch_model.safetensors"
    te_w = list((pix / "text_encoder").glob("*.safetensors")) if (pix / "text_encoder").is_dir() else []
    pix_full = ok_file(unet_w, 100_000_000) and ok_file(vae_w, 10_000_000) and len(te_w) >= 1
    ckpt = list(pix.glob("instruct-pix2pix*.safetensors")) if pix.is_dir() else []
    if pix_full:
        results.append(("InstructPix2Pix", "✓", "diffusers 完整 (unet+vae+text_encoder)"))
    elif ckpt:
        results.append(("InstructPix2Pix", "△", f"仅 checkpoint ({ckpt[0].name})，缺 unet/vae(加分项)"))
    else:
        results.append(("InstructPix2Pix", "✗", "缺失(加分项)"))

    places = root / "datasets" / "Places365"
    fl = places / "places365_train_standard.txt"
    if not fl.is_file():
        fl = places / "data" / "places365_train_standard.txt"
    val_n = count_jpg(places / "val_256") if (places / "val_256").is_dir() else 0
    train_n = count_jpg(places / "data_256") if (places / "data_256").is_dir() else 0
    pw = root / "weights" / "places365" / "resnet18_places365.pth"
    places_ok = fl.is_file() and val_n >= 30_000 and train_n >= 1_000_000
    if places_ok:
        results.append(("Places365", "✓", f"val={val_n:,}, train={train_n:,}, 权重={'✓' if pw.is_file() else '△'}"))
    elif fl.is_file() or val_n or train_n:
        results.append(("Places365", "△", f"进行中 filelist={fl.is_file()}, val={val_n:,}, train={train_n:,}"))
    else:
        results.append(("Places365", "✗", "未下载(场景头可选)"))

    fivek = root / "datasets" / "FiveK" / "MITAboveFiveK"
    tar = fivek / "raw" / "fivek_dataset.tar"
    extracted = (fivek / "raw" / "fivek_dataset" / "categories.txt").is_file()
    if extracted:
        results.append(("FiveK tar", "✓", "fivek_dataset 已解压"))
    elif ok_file(tar, 40 * 1024**3):
        results.append(("FiveK tar", "△", f"tar 已下，待解压 ({fmt(tar.stat().st_size)})"))
    elif tar.is_file() and tar.stat().st_size > 0:
        results.append(("FiveK tar", "△", f"下载中 ({fmt(tar.stat().st_size)})"))
    else:
        results.append(("FiveK tar", "✗", "未下载(3D-LUT 加分项)"))

    return results


def main() -> None:
    print(f"数据根目录: {ROOT}\n")
    n = clean_mac_junk(ROOT)
    if n:
        print(f"已清理 Mac 垃圾文件 {n} 个\n")
    for msg in fix_layout(ROOT):
        print(f"整理: {msg}")
    print()
    print("=" * 72)
    print(f"{'项目':<22} {'状态':<4} 说明")
    print("-" * 72)
    missing_required = []
    for name, st, note in check_all(ROOT):
        print(f"{name:<22} {st:<4} {note}")
        if st == "✗" and "可选" not in note and "加分项" not in note:
            missing_required.append(name)
    print("=" * 72)
    if missing_required:
        print(f"\n缺少必需项: {', '.join(missing_required)}")
    else:
        print("\n必需数据集/权重均已就绪，可以开始训练。")
    print("△ = 可选加分项，缺失不影响 MVP/完整版主流程。")


if __name__ == "__main__":
    main()
