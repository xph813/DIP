"""3D-LUT 训练数据集：FiveK DNG 或 AVA JPG + 增强伪标签。"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from dip.auto_enhance import auto_enhance


def _read_dng_rgb(path: Path, size: int = 512) -> np.ndarray | None:
    try:
        import rawpy
    except ImportError:
        return None
    try:
        with rawpy.imread(str(path)) as raw:
            rgb = raw.postprocess(use_camera_wb=True, output_bps=8, no_auto_bright=True)
        rgb = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        h, w = rgb.shape[:2]
        scale = size / min(h, w)
        if scale < 1:
            rgb = cv2.resize(rgb, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        return rgb
    except Exception:
        return None


class LUTDataset(Dataset):
    def __init__(self, pairs: list[tuple[str, str]], crop_size: int = 256):
        self.pairs = pairs
        self.crop_size = crop_size

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int):
        inp_path, tgt_path = self.pairs[idx]
        inp = cv2.imread(inp_path)
        tgt = cv2.imread(tgt_path)
        if inp is None or tgt is None:
            raise RuntimeError(f"读图失败: {inp_path}")
        inp, tgt = self._align(inp, tgt)
        inp_t = torch.from_numpy(inp).permute(2, 0, 1).float() / 255.0
        tgt_t = torch.from_numpy(tgt).permute(2, 0, 1).float() / 255.0
        return inp_t, tgt_t, Path(inp_path).name

    def _align(self, inp: np.ndarray, tgt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        h = min(inp.shape[0], tgt.shape[0])
        w = min(inp.shape[1], tgt.shape[1])
        inp = cv2.resize(inp[:h, :w], (self.crop_size, self.crop_size))
        tgt = cv2.resize(tgt[:h, :w], (self.crop_size, self.crop_size))
        return inp, tgt


def build_fivek_expert_pairs(
    cache_dir: Path,
    max_pairs: int = 0,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """专家修图真标签：cache/input + cache/target（由 download_fivek_expert.py 导出）。"""
    cache_in = cache_dir / "input"
    cache_tgt = cache_dir / "target"
    if not cache_in.is_dir():
        raise FileNotFoundError(f"未找到专家缓存 {cache_in}，请先运行 scripts/download_fivek_expert.py")
    pairs: list[tuple[str, str]] = []
    for ip in sorted(cache_in.glob("*.jpg")):
        tp = cache_tgt / ip.name
        if tp.is_file():
            pairs.append((str(ip), str(tp)))
    if max_pairs and len(pairs) > max_pairs:
        pairs = pairs[:max_pairs]
    if not pairs:
        raise RuntimeError(f"{cache_dir} 无有效 input/target 对")
    rng = np.random.default_rng(seed)
    idx = np.arange(len(pairs))
    rng.shuffle(idx)
    n_val = max(1, int(len(pairs) * val_ratio))
    val_idx = set(idx[:n_val].tolist())
    train, val = [], []
    for i, p in enumerate(pairs):
        (val if i in val_idx else train).append(p)
    return train, val


def build_fivek_pairs(
    fivek_root: Path,
    cache_dir: Path,
    max_pairs: int = 0,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """DNG → 开发 RGB + auto_enhance 伪目标，缓存为 jpg。"""
    raw_root = fivek_root / "MITAboveFiveK/raw/fivek_dataset/raw_photos"
    cache_in = cache_dir / "input"
    cache_tgt = cache_dir / "target"
    cache_in.mkdir(parents=True, exist_ok=True)
    cache_tgt.mkdir(parents=True, exist_ok=True)

    dngs = sorted(raw_root.rglob("*.dng"))
    if max_pairs:
        dngs = dngs[:max_pairs]
    pairs: list[tuple[str, str]] = []
    for dng in dngs:
        stem = dng.stem
        ip, tp = cache_in / f"{stem}.jpg", cache_tgt / f"{stem}.jpg"
        if not ip.is_file() or not tp.is_file():
            bgr = _read_dng_rgb(dng)
            if bgr is None:
                continue
            enhanced, _ = auto_enhance(bgr)
            cv2.imwrite(str(ip), bgr)
            cv2.imwrite(str(tp), enhanced)
        pairs.append((str(ip), str(tp)))

    rng = np.random.default_rng(seed)
    idx = np.arange(len(pairs))
    rng.shuffle(idx)
    n_val = max(1, int(len(pairs) * val_ratio))
    val_idx = set(idx[:n_val].tolist())
    train, val = [], []
    for i, p in enumerate(pairs):
        (val if i in val_idx else train).append(p)
    return train, val


def build_ava_pairs(
    image_dir: Path,
    meta_dir: Path,
    test_list_path: Path,
    cache_dir: Path,
    subset_size: int = 5000,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """AVA JPG + auto_enhance 伪目标（无 FiveK 专家图时的快速方案）。"""
    from data.ava_dataset import build_train_val_ids

    cache_in = cache_dir / "ava_input"
    cache_tgt = cache_dir / "ava_target"
    cache_in.mkdir(parents=True, exist_ok=True)
    cache_tgt.mkdir(parents=True, exist_ok=True)

    train_ids, _ = build_train_val_ids(meta_dir, test_list_path, subset_size=subset_size, seed=seed)
    pairs: list[tuple[str, str]] = []
    for iid in train_ids:
        src = image_dir / f"{iid}.jpg"
        if not src.is_file():
            continue
        ip, tp = cache_in / f"{iid}.jpg", cache_tgt / f"{iid}.jpg"
        if not tp.is_file():
            bgr = cv2.imread(str(src))
            if bgr is None:
                continue
            enhanced, _ = auto_enhance(bgr)
            if not ip.is_file():
                cv2.imwrite(str(ip), bgr)
            cv2.imwrite(str(tp), enhanced)
        pairs.append((str(ip), str(tp)))

    rng = np.random.default_rng(seed)
    idx = np.arange(len(pairs))
    rng.shuffle(idx)
    n_val = max(1, int(len(pairs) * val_ratio))
    val_idx = set(idx[:n_val].tolist())
    train, val = [], []
    for i, p in enumerate(pairs):
        (val if i in val_idx else train).append(p)
    return train, val
