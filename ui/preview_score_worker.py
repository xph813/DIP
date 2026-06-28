"""预览图快速美学评分（仅评分，不改图）。"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from PySide6.QtCore import QThread, Signal

from configs.loader import load_config
from models.loader import ModelManager


class PreviewScoreWorker(QThread):
    finished = Signal(float)
    error = Signal(str)

    def __init__(self, bgr: np.ndarray, checkpoint: str):
        super().__init__()
        self.bgr = bgr
        self.checkpoint = checkpoint
        self._mgr = ModelManager()

    def run(self) -> None:
        try:
            ckpt = Path(self.checkpoint)
            if not ckpt.is_file():
                raise RuntimeError("未找到美学权重")
            cfg = load_config("default.yaml")
            rgb = cv2.cvtColor(self.bgr, cv2.COLOR_BGR2RGB)
            pil = Image.fromarray(rgb)
            model = self._mgr.load_aesthetic(str(ckpt))
            score, _ = model.predict_image(
                pil, self._mgr.device,
                cfg["model"]["resize_short"], cfg["model"]["input_size"],
            )
            self._mgr.unload_aesthetic()
            self.finished.emit(float(score))
        except Exception as e:
            self.error.emit(str(e))
