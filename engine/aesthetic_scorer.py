"""Swin 美学模型：对 BGR 图或批量候选打分。"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from models.loader import ModelManager
from models.swin_aesthetic import SwinAesthetic, load_aesthetic_model
from train.metrics import distribution_to_score

_IMAGENET_MEAN = [0.485, 0.456, 0.406]
_IMAGENET_STD = [0.229, 0.224, 0.225]


class AestheticScorer:
    """按需加载 Swin，对候选图批量打分。"""

    def __init__(
        self,
        checkpoint: str,
        mgr: ModelManager | None = None,
        resize_short: int = 256,
        input_size: int = 224,
    ):
        self.checkpoint = checkpoint
        self.mgr = mgr or ModelManager()
        self.resize_short = resize_short
        self.input_size = input_size
        self._model: SwinAesthetic | None = None
        self._owns_model = mgr is None
        self._transform = transforms.Compose([
            transforms.Resize(resize_short),
            transforms.CenterCrop(input_size),
            transforms.ToTensor(),
            transforms.Normalize(_IMAGENET_MEAN, _IMAGENET_STD),
        ])

    def _ensure(self) -> SwinAesthetic:
        if self._model is not None:
            return self._model
        ckpt = Path(self.checkpoint)
        if not ckpt.is_file():
            raise FileNotFoundError(f"美学权重不存在: {ckpt}")
        if self.mgr._aesthetic is not None:
            self._model = self.mgr._aesthetic
        else:
            self._model = self.mgr.load_aesthetic(str(ckpt))
        return self._model

    @torch.inference_mode()
    def score_bgr(self, bgr: np.ndarray) -> float:
        scores = self.score_many([bgr])
        return scores[0] if scores else 0.0

    @torch.inference_mode()
    def score_many(self, bgr_list: list[np.ndarray]) -> list[float]:
        if not bgr_list:
            return []
        model = self._ensure()
        device = self.mgr.device
        tensors = []
        for bgr in bgr_list:
            if bgr is None or bgr.size == 0:
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            tensors.append(self._transform(Image.fromarray(rgb)))
        if not tensors:
            return []
        x = torch.stack(tensors).to(device)
        probs = model.forward(x)
        return distribution_to_score(probs).cpu().tolist()

    def close(self) -> None:
        if self._owns_model:
            self.mgr.unload_aesthetic()
        self._model = None


def scorer_from_config(cfg: dict | None = None) -> AestheticScorer | None:
    from configs.loader import load_config
    cfg = cfg or load_config("default.yaml")
    ckpt = Path(cfg["project_root"]) / cfg["inference"]["checkpoint"]
    if not ckpt.is_file():
        return None
    m = cfg.get("model", {})
    return AestheticScorer(
        str(ckpt),
        resize_short=int(m.get("resize_short", 256)),
        input_size=int(m.get("input_size", 224)),
    )
