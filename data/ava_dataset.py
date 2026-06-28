"""AVA 美学评分数据集。"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageFile
from torch.utils.data import Dataset
from torchvision import transforms

# 部分 AVA 图 EXIF 内嵌 TIFF 元数据不完整会触发 warn，JPEG 像素本身通常正常
ImageFile.LOAD_TRUNCATED_IMAGES = False


def _open_rgb(path: Path) -> Image.Image:
    """打开并校验 RGB；仅忽略 EXIF 截断 warn，不吞掉真正的读图失败。"""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*Truncated File Read.*", category=UserWarning)
        img = Image.open(path)
        img.load()
        rgb = img.convert("RGB")
        rgb.load()
        return rgb


def is_readable_image(path: Path) -> bool:
    try:
        im = _open_rgb(path)
        return im.width > 0 and im.height > 0
    except Exception:
        return False


def load_ava_table(meta_dir: str | Path) -> pd.DataFrame:
    cols = (
        "Index ImageId r1 r2 r3 r4 r5 r6 r7 r8 r9 r10 "
        "SemanticTag1 SemanticTag2 ChallengeId"
    ).split()
    path = Path(meta_dir) / "AVA.txt"
    return pd.read_csv(path, sep=r"\s+", names=cols, engine="python")


def load_test_ids(test_list_path: str | Path) -> set[int]:
    ids: set[int] = set()
    with open(test_list_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                ids.add(int(line))
    return ids


def votes_to_distribution(votes: np.ndarray) -> np.ndarray:
    votes = votes.astype(np.float64)
    s = votes.sum()
    if s <= 0:
        return np.ones(10, dtype=np.float32) / 10.0
    return (votes / s).astype(np.float32)


def distribution_mean(dist: np.ndarray) -> float:
    scores = np.arange(1, 11, dtype=np.float32)
    return float((dist * scores).sum())


class AVADataset(Dataset):
    """AVA：10 维评分分布 + ImageNet 风格增强。"""

    def __init__(
        self,
        image_dir: str | Path,
        meta_dir: str | Path,
        image_ids: list[int],
        train: bool = True,
        resize_short: int = 256,
        crop_size: int = 224,
    ):
        self.image_dir = Path(image_dir)
        self.df = load_ava_table(meta_dir).set_index("ImageId")
        candidates = [i for i in image_ids if i in self.df.index and self._exists(i)]
        self.ids, skipped = self._filter_readable(candidates)
        if skipped:
            print(f"  [AVA] 跳过 {skipped} 张无法读图的样本（缺失或像素损坏）")
        if not self.ids:
            raise RuntimeError("AVA 数据集为空，请检查路径与 split")

        t: list = [transforms.Resize(resize_short), transforms.CenterCrop(crop_size)]
        if train:
            t.insert(1, transforms.RandomHorizontalFlip(p=0.5))
        t += [
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
        self.transform = transforms.Compose(t)

    def _exists(self, image_id: int) -> bool:
        return (self.image_dir / f"{image_id}.jpg").is_file()

    def _filter_readable(self, image_ids: list[int]) -> tuple[list[int], int]:
        ok: list[int] = []
        skipped = 0
        for iid in image_ids:
            path = self.image_dir / f"{iid}.jpg"
            if is_readable_image(path):
                ok.append(iid)
            else:
                skipped += 1
        return ok, skipped

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, idx: int):
        image_id = self.ids[idx]
        row = self.df.loc[image_id]
        votes = row[["r1", "r2", "r3", "r4", "r5", "r6", "r7", "r8", "r9", "r10"]].values
        dist = votes_to_distribution(np.asarray(votes))
        mean = distribution_mean(dist)
        img = _open_rgb(self.image_dir / f"{image_id}.jpg")
        return self.transform(img), torch.from_numpy(dist), float(mean), int(image_id)


def build_train_val_ids(
    meta_dir: str | Path,
    test_list_path: str | Path,
    subset_size: int = 0,
    seed: int = 42,
) -> tuple[list[int], list[int]]:
    df = load_ava_table(meta_dir)
    all_ids = df["ImageId"].astype(int).tolist()
    test_ids = load_test_ids(test_list_path)
    train_ids = [i for i in all_ids if i not in test_ids]
    val_ids = sorted(test_ids)

    if subset_size and subset_size < len(train_ids):
        rng = np.random.default_rng(seed)
        train_ids = rng.choice(train_ids, size=subset_size, replace=False).tolist()
        train_ids = [int(i) for i in train_ids]

    return train_ids, val_ids
