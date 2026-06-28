"""预览图只读深度分析（无检索，对比雷达）。"""
from __future__ import annotations

import tempfile
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QThread, Signal

from engine.analyze_core import analyze_image
from models.loader import ModelManager


class PreviewAnalyzeWorker(QThread):
    finished = Signal(dict)
    error = Signal(str)

    def __init__(self, bgr: np.ndarray, checkpoint: str):
        super().__init__()
        self.bgr = bgr
        self.checkpoint = checkpoint
        self._mgr = ModelManager()
        self._tmp: str | None = None

    def run(self) -> None:
        try:
            fd, self._tmp = tempfile.mkstemp(suffix=".jpg", prefix="coach_preview_")
            import os
            os.close(fd)
            cv2.imwrite(self._tmp, self.bgr)
            result = analyze_image(self._tmp, self.checkpoint, self._mgr, skip_retrieval=True)
            self.finished.emit(result)
        except Exception as e:
            self.error.emit(str(e))
        finally:
            if self._tmp and Path(self._tmp).is_file():
                Path(self._tmp).unlink(missing_ok=True)
