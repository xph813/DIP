"""KU-PCP 构图规则多标签数据集。"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

COMPOSITION_LABELS = (
    "RoT", "vertical", "horizontal", "diagonal", "curved",
    "triangle", "center", "symmetric", "pattern",
)

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class KUPCPDataset(Dataset):
    def __init__(
        self,
        root: str | Path,
        split: str = "train",
        resize_short: int = 256,
        crop_size: int = 224,
    ):
        self.root = Path(root)
        self.img_dir = self.root / f"{split}_img"
        label_file = self.root / f"{split}_label.txt"
        if not label_file.is_file():
            raise FileNotFoundError(label_file)

        self.ids: list[str] = []
        self.labels: list[np.ndarray] = []
        with open(label_file, encoding="utf-8") as f:
            for i, line in enumerate(f):
                parts = line.strip().split()
                if len(parts) != 9:
                    continue
                name = f"{i + 1:04d}.jpg"
                if not (self.img_dir / name).is_file():
                    name = f"{i + 1}.jpg"
                if not (self.img_dir / name).is_file():
                    continue
                self.ids.append(name)
                self.labels.append(np.array([int(x) for x in parts], dtype=np.float32))

        t: list = [transforms.Resize(resize_short), transforms.RandomHorizontalFlip(p=0.5),
                   transforms.CenterCrop(crop_size)] if split == "train" else [
            transforms.Resize(resize_short), transforms.CenterCrop(crop_size),
        ]
        t += [
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
        self.transform = transforms.Compose(t)

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, idx: int):
        name = self.ids[idx]
        img = Image.open(self.img_dir / name).convert("RGB")
        y = torch.from_numpy(self.labels[idx])
        return self.transform(img), y, name
