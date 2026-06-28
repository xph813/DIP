"""后台分析线程 — 只读诊断，不修改图片。"""
from __future__ import annotations

from PySide6.QtCore import QThread, Signal

from engine.analyze_core import analyze_image
from models.loader import ModelManager


# 兼容旧引用
from engine.analyze_core import bgr_to_qimage  # noqa: F401


class AnalyzeWorker(QThread):
    finished = Signal(dict)
    error = Signal(str)

    def __init__(self, image_path: str, checkpoint: str):
        super().__init__()
        self.image_path = image_path
        self.checkpoint = checkpoint
        self._mgr = ModelManager()

    def run(self) -> None:
        try:
            result = analyze_image(self.image_path, self.checkpoint, self._mgr)
            self.finished.emit(result)
        except Exception as e:
            self.error.emit(str(e))
