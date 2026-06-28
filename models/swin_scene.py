"""Swin 场景粗分类头（Places365 → 8 类）。"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import timm
from safetensors.torch import load_file
from torchvision import transforms
from PIL import Image

from data.places365_scene import SCENE_LABELS, SCENE_ZH

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class SwinScene(nn.Module):
    def __init__(self, backbone: str, pretrained_path: Optional[str] = None, num_classes: int = 8):
        super().__init__()
        self.backbone = timm.create_model(backbone, pretrained=False, num_classes=0, global_pool="avg")
        self.head = nn.Linear(self.backbone.num_features, num_classes)
        if pretrained_path:
            self._load_pretrained(pretrained_path)

    def _load_pretrained(self, path: str | Path) -> None:
        path = Path(path)
        state = load_file(str(path)) if path.suffix == ".safetensors" else torch.load(path, map_location="cpu", weights_only=True)
        self.backbone.load_state_dict(state, strict=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(x))

    @torch.inference_mode()
    def predict_image(
        self, image: Image.Image, device: torch.device, resize_short: int = 256, crop: int = 224,
    ) -> tuple[str, str, float]:
        tf = transforms.Compose([
            transforms.Resize(resize_short),
            transforms.CenterCrop(crop),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
        x = tf(image.convert("RGB")).unsqueeze(0).to(device)
        logits = self.forward(x)[0]
        prob = torch.softmax(logits, dim=0)
        idx = int(prob.argmax().item())
        label = SCENE_LABELS[idx]
        return label, SCENE_ZH.get(label, label), float(prob[idx].item())


def load_scene_model(checkpoint: str | Path, device: Optional[torch.device] = None) -> SwinScene:
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    cfg = ckpt.get("config", {})
    backbone = cfg.get("model", {}).get("backbone", "swin_base_patch4_window7_224")
    n_cls = len(SCENE_LABELS)
    model = SwinScene(backbone=backbone, pretrained_path=None, num_classes=n_cls)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()
    return model
