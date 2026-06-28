"""Places365 粗场景分类数据集。"""
from __future__ import annotations

from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from data.places365_scene import build_coarse_mapping

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class Places365SceneDataset(Dataset):
    def __init__(
        self,
        root: str | Path,
        split: str = "train",
        resize_short: int = 256,
        crop_size: int = 224,
        subset_size: int = 0,
        seed: int = 42,
    ):
        self.root = Path(root)
        self.split = split
        cat_file = self.root / "categories_places365.txt"
        self.coarse_map = build_coarse_mapping(cat_file)

        if split == "train":
            list_file = self.root / "places365_train_standard.txt"
            self.img_root = self.root / "data_256"
        else:
            list_file = self.root / "places365_val.txt"
            self.img_root = self.root / "val_256"

        self.samples: list[tuple[Path, int]] = []
        with open(list_file, encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) != 2:
                    continue
                rel, cls = parts[0], int(parts[1])
                if split == "train":
                    path = self.img_root / rel.lstrip("/")
                else:
                    path = self.img_root / rel
                if not path.is_file():
                    continue
                y = self.coarse_map.get(cls, 7)
                self.samples.append((path, y))

        if subset_size and subset_size < len(self.samples):
            import random
            rng = random.Random(seed)
            self.samples = rng.sample(self.samples, subset_size)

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
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, y = self.samples[idx]
        img = Image.open(path).convert("RGB")
        return self.transform(img), y, path.name
