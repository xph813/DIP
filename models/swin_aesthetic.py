"""Swin 美学评分模型（MVP：单任务）。"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import timm
from safetensors.torch import load_file
from torchvision import transforms
from PIL import Image

from train.metrics import distribution_to_score


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class SwinAesthetic(nn.Module):
    """Swin 骨干 + 10 维美学分布头。"""

    def __init__(self, backbone: str = "swin_tiny_patch4_window7_224", pretrained_path: Optional[str] = None):
        super().__init__()
        self.backbone = timm.create_model(backbone, pretrained=False, num_classes=0, global_pool="avg")
        feat_dim = self.backbone.num_features
        self.head = nn.Linear(feat_dim, 10)
        if pretrained_path:
            self.load_pretrained_backbone(pretrained_path)

    def load_pretrained_backbone(self, path: str | Path) -> None:
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(path)
        if path.suffix == ".safetensors":
            state = load_file(str(path))
        else:
            state = torch.load(path, map_location="cpu", weights_only=True)
        missing, unexpected = self.backbone.load_state_dict(state, strict=False)
        if missing:
            print(f"  预训练加载: missing keys={len(missing)} (head 未加载属正常)")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.backbone(x)
        logits = self.head(feat)
        return torch.softmax(logits, dim=1)

    @torch.inference_mode()
    def predict_image(self, image: Image.Image, device: torch.device, resize_short: int = 256, crop: int = 224):
        tf = transforms.Compose([
            transforms.Resize(resize_short),
            transforms.CenterCrop(crop),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
        x = tf(image.convert("RGB")).unsqueeze(0).to(device)
        probs = self.forward(x)
        score = distribution_to_score(probs)[0].item()
        return score, probs[0].cpu().numpy()

    @torch.inference_mode()
    def extract_features(
        self, image: Image.Image, device: torch.device, resize_short: int = 256, crop: int = 224,
    ) -> np.ndarray:
        tf = transforms.Compose([
            transforms.Resize(resize_short),
            transforms.CenterCrop(crop),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
        x = tf(image.convert("RGB")).unsqueeze(0).to(device)
        feat = self.backbone(x)
        feat = torch.nn.functional.normalize(feat, dim=1)
        return feat[0].cpu().numpy().astype(np.float32)


def load_aesthetic_model(checkpoint_path: str | Path, device: Optional[torch.device] = None) -> SwinAesthetic:
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    cfg = ckpt.get("config", {})
    backbone = cfg.get("model", {}).get("backbone", "swin_tiny_patch4_window7_224")
    pretrained = cfg.get("paths", {}).get("swin_pretrained")
    model = SwinAesthetic(backbone=backbone, pretrained_path=None)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()
    return model
