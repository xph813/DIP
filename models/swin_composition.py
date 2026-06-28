"""Swin 构图多标签头（KU-PCP 9 类）。"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import timm
from safetensors.torch import load_file
from torchvision import transforms
from PIL import Image

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

COMPOSITION_LABELS = (
    "RoT", "vertical", "horizontal", "diagonal", "curved",
    "triangle", "center", "symmetric", "pattern",
)


class SwinComposition(nn.Module):
    def __init__(self, backbone: str, pretrained_path: Optional[str] = None, num_classes: int = 9):
        super().__init__()
        self.backbone = timm.create_model(backbone, pretrained=False, num_classes=0, global_pool="avg")
        feat = self.backbone.num_features
        self.head = nn.Linear(feat, num_classes)
        if pretrained_path:
            self.load_pretrained_backbone(pretrained_path)

    def load_pretrained_backbone(self, path: str | Path) -> None:
        path = Path(path)
        if path.suffix == ".safetensors":
            state = load_file(str(path))
        else:
            state = torch.load(path, map_location="cpu", weights_only=True)
        self.backbone.load_state_dict(state, strict=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(x))

    @torch.inference_mode()
    def predict_image(
        self, image: Image.Image, device: torch.device, resize_short: int = 256, crop: int = 224,
    ) -> tuple[list[str], list[float]]:
        tf = transforms.Compose([
            transforms.Resize(resize_short),
            transforms.CenterCrop(crop),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
        x = tf(image.convert("RGB")).unsqueeze(0).to(device)
        logits = self.forward(x)[0]
        probs = torch.sigmoid(logits).cpu().tolist()
        active = [COMPOSITION_LABELS[i] for i, p in enumerate(probs) if p >= 0.5]
        return active, probs


def load_composition_model(checkpoint: str | Path, device: Optional[torch.device] = None) -> SwinComposition:
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    cfg = ckpt.get("config", {})
    backbone = cfg.get("model", {}).get("backbone", "swin_base_patch4_window7_224")
    model = SwinComposition(backbone=backbone, pretrained_path=None)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()
    return model
