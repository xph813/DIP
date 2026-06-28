"""U2-Net 显著性（ONNX，按需加载）。"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np


class U2NetSaliency:
    def __init__(self, onnx_path: str | Path):
        self.path = Path(onnx_path)
        self._session = None

    def _ensure(self):
        if self._session is not None:
            return
        if not self.path.is_file():
            raise FileNotFoundError(self.path)
        import onnxruntime as ort
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        self._session = ort.InferenceSession(str(self.path), providers=providers)

    @property
    def input_name(self) -> str:
        self._ensure()
        return self._session.get_inputs()[0].name

    def predict_map(self, bgr: np.ndarray) -> np.ndarray:
        self._ensure()
        h, w = bgr.shape[:2]
        inp = cv2.resize(bgr, (320, 320))
        rgb = cv2.cvtColor(inp, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        rgb = (rgb - mean) / std
        x = rgb.transpose(2, 0, 1)[None].astype(np.float32)
        out = self._session.run(None, {self.input_name: x})[0]
        sal = out.squeeze()
        if sal.ndim > 2:
            sal = sal[0]
        sal = cv2.resize(sal, (w, h), interpolation=cv2.INTER_LINEAR)
        sal = np.clip(sal, 0, None)
        if sal.max() > 0:
            sal /= sal.max()
        return sal.astype(np.float32)

    def close(self) -> None:
        self._session = None
