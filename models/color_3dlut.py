"""Image-Adaptive 3D LUT 调色网络（Zeng et al. 简化版）。"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def _make_identity_lut(size: int) -> torch.Tensor:
    step = 2.0 / (size - 1)
    coords = torch.arange(size, dtype=torch.float32) * step - 1.0
    r, g, b = torch.meshgrid(coords, coords, coords, indexing="ij")
    lut = torch.stack([r, g, b], dim=-1)
    return lut


class LUT3D(nn.Module):
    """N 个 basis 3D LUT + 小 CNN 预测权重。"""

    def __init__(self, n_luts: int = 3, lut_size: int = 33):
        super().__init__()
        self.n_luts = n_luts
        self.lut_size = lut_size
        identity = _make_identity_lut(lut_size)
        self.basis = nn.Parameter(identity.unsqueeze(0).repeat(n_luts, 1, 1, 1, 1).clone())
        self.predictor = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 32, 3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(64, n_luts),
        )

    def predict_weights(self, x: torch.Tensor) -> torch.Tensor:
        w = self.predictor(x)
        return F.softmax(w, dim=1)

    def apply_lut(self, img: torch.Tensor, lut: torch.Tensor) -> torch.Tensor:
        """img: BCHW [0,1], lut: B x L x L x L x 3 output RGB."""
        lut_vol = lut.permute(0, 4, 1, 2, 3)
        grid = img.permute(0, 2, 3, 1).contiguous() * 2.0 - 1.0
        grid = grid.unsqueeze(1)
        out = F.grid_sample(lut_vol, grid, mode="bilinear", padding_mode="border", align_corners=True)
        return out.squeeze(2).clamp(0, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.predict_weights(x)
        lut = (self.basis.unsqueeze(0) * w.view(-1, self.n_luts, 1, 1, 1, 1)).sum(dim=1)
        lut = (lut + 1.0) / 2.0
        return self.apply_lut(x, lut)

    @torch.inference_mode()
    def enhance_bgr(self, bgr, device: Optional[torch.device] = None) -> "np.ndarray":
        import cv2
        import numpy as np
        device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        h, w = rgb.shape[:2]
        infer_side = min(max(h, w), 768)
        scale = infer_side / max(h, w)
        ih, iw = max(1, int(h * scale)), max(1, int(w * scale))
        small = cv2.resize(rgb, (iw, ih), interpolation=cv2.INTER_AREA)
        x = torch.from_numpy(small).permute(2, 0, 1).unsqueeze(0).to(device)
        out_small = self.forward(x)[0].permute(1, 2, 0).cpu().numpy()
        if (ih, iw) != (h, w):
            out_rgb = cv2.resize(out_small, (w, h), interpolation=cv2.INTER_LINEAR)
        else:
            out_rgb = out_small
        return cv2.cvtColor((np.clip(out_rgb, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)


def load_3dlut(checkpoint: str | Path, device: Optional[torch.device] = None) -> LUT3D:
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    cfg = ckpt.get("config", {}).get("model", {})
    model = LUT3D(n_luts=int(cfg.get("n_luts", 3)), lut_size=int(cfg.get("lut_size", 33)))
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()
    return model
