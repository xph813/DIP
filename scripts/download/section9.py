"""§9 downloads: InstructPix2Pix, Places365, FiveK tar."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import Callable

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, **kwargs):  # type: ignore[misc]
        return iterable

from . import fetch
from .paths import get_root

PIP_MIRROR = "https://pypi.tuna.tsinghua.edu.cn/simple"
PLACES_MIT = "http://data.csail.mit.edu/places/places365"
PLACES_WEIGHTS = "http://places2.csail.mit.edu/models_places365"
FIVEK_ARCHIVE = "https://data.csail.mit.edu/graphics/fivek/fivek_dataset.tar"

EST = {
    "pix2pix": 18 * 1024**3,
    "places365": 25 * 1024**3,
    "fivek": 50 * 1024**3,
}

PLACES_TARS = [
    ("filelist_places365-standard.tar", 1_000_000),
    ("val_256.tar", 400_000_000),
    ("train_256_places365standard.tar", 20 * 1024**3),
]

PIX2PIX_FILES = [
    ("unet/diffusion_pytorch_model.safetensors", 100_000_000),
    ("vae/diffusion_pytorch_model.safetensors", 10_000_000),
    ("text_encoder/model.safetensors", 50_000_000),
    ("text_encoder/config.json", 100),
    ("tokenizer/tokenizer_config.json", 100),
    ("tokenizer/vocab.json", 100),
    ("scheduler/scheduler_config.json", 100),
    ("model_index.json", 100),
]


def _log(msg: str) -> None:
    print(msg, flush=True)
    log_path = get_root() / "logs" / "download.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(msg + "\n")


def _count_files(p: Path, suffixes: tuple[str, ...]) -> int:
    if not p.is_dir():
        return 0
    return sum(
        1 for f in p.rglob("*")
        if f.is_file() and f.suffix.lower() in suffixes and not f.name.startswith("._")
    )


def _item_bytes(key: str) -> int:
    root = get_root()
    if key == "pix2pix":
        pix = root / "weights" / "instruct-pix2pix"
        need = {"unet/diffusion_pytorch_model.safetensors", "vae/diffusion_pytorch_model.safetensors"}
        got = sum((pix / f).stat().st_size for f in need if (pix / f).is_file())
        return min(got, EST["pix2pix"])
    if key == "places365":
        p = root / "datasets" / "Places365"
        return sum(f.stat().st_size for f in p.glob("*.tar") if f.is_file())
    if key == "fivek":
        t = root / "datasets" / "FiveK" / "MITAboveFiveK" / "raw" / "fivek_dataset.tar"
        return t.stat().st_size if t.is_file() else 0
    return 0


def _extract_tar(tar_path: Path, dest: Path) -> None:
    if not tar_path.is_file():
        return
    marker = dest / f".extracted_{tar_path.name}"
    if marker.is_file():
        return
    _log(f"  → 解压 {tar_path.name} ...")
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "r") as tf:
        members = tf.getmembers()
        for m in tqdm(members, desc=f"解压 {tar_path.name[:24]}", unit="file", dynamic_ncols=True):
            tf.extract(m, dest)
    marker.write_text("ok\n")
    _log(f"  ✓ 解压完成 {tar_path.name}")


def pix2pix_ok() -> tuple[bool, str]:
    root = get_root()
    pix = root / "weights" / "instruct-pix2pix"
    unet = pix / "unet" / "diffusion_pytorch_model.safetensors"
    vae = pix / "vae" / "diffusion_pytorch_model.safetensors"
    te_dir = pix / "text_encoder"
    te = list(te_dir.glob("*.safetensors")) + list(te_dir.glob("*.bin")) if te_dir.is_dir() else []
    if fetch.file_ok(unet, 100_000_000) and fetch.file_ok(vae, 10_000_000) and te:
        return True, "diffusers 完整 (unet+vae+text_encoder)"
    ckpt = list(pix.glob("instruct-pix2pix*.safetensors")) if pix.is_dir() else []
    if ckpt:
        return False, f"仅 checkpoint，缺 unet/vae ({fetch.fmt_size(_item_bytes('pix2pix'))} 已下)"
    return False, "未开始"


def places365_ok() -> tuple[bool, str]:
    root = get_root()
    p = root / "datasets" / "Places365"
    fl = p / "places365_train_standard.txt"
    if not fl.is_file():
        fl = p / "data" / "places365_train_standard.txt"
    val_n = _count_files(p / "val_256", (".jpg",))
    train_n = _count_files(p / "data_256", (".jpg",))
    w = root / "weights" / "places365" / "resnet18_places365.pth"
    if fl.is_file() and val_n >= 30_000 and train_n >= 1_000_000:
        return True, f"val={val_n:,}, train={train_n:,}, 权重={'✓' if w.is_file() else '△'}"
    parts = []
    if fl.is_file():
        parts.append("filelist✓")
    if val_n:
        parts.append(f"val={val_n:,}")
    if train_n:
        parts.append(f"train={train_n:,}")
    tars = sum(f.stat().st_size for f in p.glob("*.tar") if f.is_file())
    if tars:
        parts.append(f"tar={fetch.fmt_size(tars)}")
    return False, ", ".join(parts) if parts else "未开始"


def fivek_ok() -> tuple[bool, str]:
    root = get_root()
    base = root / "datasets" / "FiveK" / "MITAboveFiveK"
    tar = base / "raw" / "fivek_dataset.tar"
    extracted = (base / "raw" / "fivek_dataset" / "categories.txt").is_file()
    if extracted:
        return True, "fivek_dataset.tar 已解压 ✓"
    if fetch.file_ok(tar, 40 * 1024**3):
        return False, f"tar 已下 ({fetch.fmt_size(tar.stat().st_size)})，待解压"
    if tar.is_file() and tar.stat().st_size > 0:
        pct = tar.stat().st_size / (50 * 1024**3) * 100
        return False, f"tar 下载中 {pct:.1f}% ({fetch.fmt_size(tar.stat().st_size)})"
    return False, "未开始"


def print_overview() -> None:
    root = get_root()
    _log(f"\n根目录: {root}")
    _log(f"{'项目':<18} {'状态':<4} {'进度':<22} 说明")
    _log("-" * 72)
    checks = [
        ("InstructPix2Pix", "pix2pix", pix2pix_ok),
        ("Places365", "places365", places365_ok),
        ("FiveK tar", "fivek", fivek_ok),
    ]
    total_est = sum(EST.values())
    total_got = sum(_item_bytes(k) for _, k, _ in checks)
    for name, key, fn in checks:
        ok, note = fn()
        got = _item_bytes(key)
        pct = got / EST[key] * 100 if EST[key] else 0
        prog = f"{pct:.0f}% ({fetch.fmt_size(got)})"
        _log(f"{name:<18} {'✓' if ok else '…' if got else '○':<4} {prog:<22} {note}")
    _log("-" * 72)
    overall = total_got / total_est * 100 if total_est else 0
    _log(f"总进度: {overall:.1f}% ({fetch.fmt_size(total_got)} / ~{fetch.fmt_size(total_est)})  |  磁盘可用: {fetch.fmt_size(shutil.disk_usage(root).free)}")


def modelscope_pix2pix(dest: Path) -> bool:
    _log("  [镜像 1/2] ModelScope 魔搭 (国内 CDN)")
    try:
        try:
            from modelscope import snapshot_download
        except ImportError:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "modelscope", "-i", PIP_MIRROR])
            from modelscope import snapshot_download
        _log("  → ModelScope 下载中（自带进度条）...")
        try:
            snapshot_download("AI-ModelScope/instruct-pix2pix", local_dir=str(dest))
        except TypeError:
            cache = dest.parent / ".modelscope_cache"
            path = snapshot_download("AI-ModelScope/instruct-pix2pix", cache_dir=str(cache))
            src = Path(path)
            for f in src.rglob("*"):
                if not f.is_file() or f.name.startswith("."):
                    continue
                rel = f.relative_to(src)
                out = dest / rel
                if out.is_file() and out.stat().st_size >= f.stat().st_size:
                    continue
                out.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, out)
        _log(f"  ✓ ModelScope 完成 → {dest}")
        return pix2pix_ok()[0]
    except Exception as e:
        _log(f"  ✗ ModelScope 失败: {e}")
        return False


def hf_mirror_pix2pix(dest: Path) -> bool:
    _log("  [镜像 2/2] hf-mirror 逐文件 (tqdm)")
    os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
    try:
        from huggingface_hub import hf_hub_download, hf_hub_url
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "huggingface_hub", "-i", PIP_MIRROR])
        from huggingface_hub import hf_hub_download, hf_hub_url

    endpoint = os.environ["HF_ENDPOINT"].rstrip("/")
    repo = "timbrooks/instruct-pix2pix"
    pending = [(f, m) for f, m in PIX2PIX_FILES if not fetch.file_ok(dest / f, m)]
    if not pending:
        return pix2pix_ok()[0]

    for fname, min_b in tqdm(pending, desc="Pix2Pix 文件", unit="file", dynamic_ncols=True):
        dest_f = dest / fname
        if fetch.file_ok(dest_f, min_b):
            continue
        url = hf_hub_url(repo, fname, repo_type="model").replace("https://huggingface.co", endpoint)
        if not fetch.download_url(url, dest_f, f"Pix2Pix/{fname.split('/')[-1]}", min_b):
            for attempt in range(1, 4):
                try:
                    hf_hub_download(repo_id=repo, filename=fname, local_dir=str(dest), endpoint=endpoint)
                    break
                except Exception as e:
                    _log(f"  ✗ hf_hub {fname}: {e}")
                    time.sleep(15 * attempt)
    return pix2pix_ok()[0]


def download_pix2pix() -> bool:
    dest = get_root() / "weights" / "instruct-pix2pix"
    dest.mkdir(parents=True, exist_ok=True)
    ok, note = pix2pix_ok()
    if ok:
        _log(f"⏭  InstructPix2Pix 已完成: {note}")
        return True
    _log(f"\n▶ InstructPix2Pix diffusers (~18GB) | 当前: {note}")
    if modelscope_pix2pix(dest):
        return True
    return hf_mirror_pix2pix(dest)


def _is_valid_tar(path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        with tarfile.open(path, "r:"):
            return True
    except tarfile.ReadError:
        return False


def _install_places365_weights(wdir: Path) -> bool:
    pth = wdir / "resnet18_places365.pth"
    if fetch.file_ok(pth, 40_000_000):
        return True
    wt = wdir / "resnet18_places365.pth.tar"
    if not fetch.file_ok(wt, 40_000_000):
        return False
    if _is_valid_tar(wt):
        _log("  → 解压 resnet18_places365.pth.tar …")
        with tarfile.open(wt, "r") as tf:
            tf.extractall(wdir)
        return fetch.file_ok(pth, 1_000_000)
    _log("  → resnet18 为 PyTorch pickle，torch.load → .pth")
    try:
        import torch
        state = torch.load(wt, map_location="cpu", weights_only=False)
        torch.save(state, pth)
        _log(f"  ✓ {pth.name} ({fetch.fmt_size(pth.stat().st_size)})")
        return fetch.file_ok(pth, 1_000_000)
    except Exception as e:
        _log(f"  ✗ 权重转换失败: {e}")
        return False


def openxlab_places365(dest: Path) -> bool:
    _log("  [镜像 1/2] OpenDataLab 国内 (openxlab，需 openxlab login)")
    try:
        try:
            from openxlab.dataset import get
        except ImportError:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "openxlab", "-i", PIP_MIRROR])
            from openxlab.dataset import get
        get(dataset_repo="OpenDataLab/Places365", target_path=str(dest))
        _log(f"  ✓ OpenDataLab 下载完成 → {dest}")
        return places365_ok()[0] or any(dest.glob("*.tar")) or any(dest.rglob("*.jpg"))
    except Exception as e:
        err = str(e)
        _log(f"  ✗ OpenDataLab 失败: {err}")
        if "login" in err.lower() or "ak/sk" in err.lower():
            _log("  → 请 openxlab login，或不加 --china 直接走 MIT")
        return False


def mit_places365(dest: Path) -> bool:
    root = get_root()
    _log("  [镜像 2/2] MIT 官方 (aria2/tqdm 断点续传)")
    for name, min_b in PLACES_TARS:
        tar = dest / name
        if fetch.file_ok(tar, min_b):
            _log(f"  ✓ 已有 {name}")
        else:
            url = f"{PLACES_MIT}/{name}"
            _log(f"\n  下载 {name} (~{fetch.fmt_size(min_b)})")
            if not fetch.download_url(url, tar, f"Places/{name[:20]}", min_b):
                return False
        _extract_tar(tar, dest)

    wdir = root / "weights" / "places365"
    wdir.mkdir(parents=True, exist_ok=True)
    wt = wdir / "resnet18_places365.pth.tar"
    if not fetch.file_ok(wt, 40_000_000):
        fetch.download_url(f"{PLACES_WEIGHTS}/resnet18_places365.pth.tar", wt, "Places/resnet18", 40_000_000)
    _install_places365_weights(wdir)
    ok, note = places365_ok()
    if ok:
        _log(f"  ✓ Places365 数据就绪: {note}")
        return True
    _log(f"  △ Places365 未完成: {note}")
    return False


def download_places365(use_china: bool = False) -> bool:
    dest = get_root() / "datasets" / "Places365"
    dest.mkdir(parents=True, exist_ok=True)
    ok, note = places365_ok()
    if ok:
        _log(f"⏭  Places365 已完成: {note}")
        return True
    _log(f"\n▶ Places365 256×256 (~25GB) | 当前: {note}")
    if use_china:
        if openxlab_places365(dest):
            for name, min_b in PLACES_TARS:
                tar = dest / name
                if tar.is_file():
                    _extract_tar(tar, dest)
            wdir = get_root() / "weights" / "places365"
            wdir.mkdir(parents=True, exist_ok=True)
            if places365_ok()[0]:
                return True
        _log("  OpenDataLab 未成功，回退 MIT …")
    return mit_places365(dest)


def download_fivek() -> bool:
    base = get_root() / "datasets" / "FiveK" / "MITAboveFiveK"
    raw = base / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    tar = raw / "fivek_dataset.tar"

    ok, note = fivek_ok()
    if ok:
        _log(f"⏭  FiveK tar 已完成: {note}")
        return True

    _log(f"\n▶ FiveK 官方 tar (~50GB) | 当前: {note}")
    if not fetch.file_ok(tar, 40 * 1024**3):
        if not fetch.download_url(FIVEK_ARCHIVE, tar, "FiveK/dataset.tar", 40 * 1024**3):
            _log("  ✗ tar 未完成，重跑可断点续传")
            return False

    if not (raw / "fivek_dataset" / "categories.txt").is_file():
        _extract_tar(tar, raw)

    ok, note = fivek_ok()
    _log(f"{'✓' if ok else '△'} FiveK: {note}")
    return ok or fetch.file_ok(tar, 40 * 1024**3)


TASKS: dict[str, Callable[[], bool]] = {
    "pix2pix": download_pix2pix,
    "places365": download_places365,
    "fivek": download_fivek,
}

ORDER = ["pix2pix", "places365", "fivek"]


def run(tasks: list[str], use_china: bool = False) -> dict[str, bool]:
    if use_china:
        TASKS["places365"] = lambda: download_places365(use_china=True)
    else:
        TASKS["places365"] = lambda: download_places365(use_china=False)

    results: dict[str, bool] = {}
    for name in tasks:
        _log(f"\n{'─' * 72}")
        results[name] = TASKS[name]()
        print_overview()
    return results


def cmd_watch(interval: int = 15) -> None:
    try:
        while True:
            os.system("clear")
            print_overview()
            print(f"\n刷新间隔 {interval}s，Ctrl+C 退出。详细日志: tail -f logs/download.log")
            time.sleep(interval)
    except KeyboardInterrupt:
        print("\n已停止监视。")
