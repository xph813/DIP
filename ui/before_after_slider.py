"""原图/预览滑块对比。"""
from __future__ import annotations

import cv2
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import QLabel, QSlider, QVBoxLayout, QWidget


class BeforeAfterSlider(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._before: np.ndarray | None = None
        self._after: np.ndarray | None = None
        layout = QVBoxLayout(self)
        self.lbl = QLabel("滑块对比")
        self.lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl.setMinimumSize(160, 140)
        self.lbl.setMaximumHeight(200)
        self.lbl.setStyleSheet("border:1px solid #444; background:#222;")
        layout.addWidget(self.lbl)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, 100)
        self.slider.setValue(50)
        self.slider.valueChanged.connect(self._refresh)
        layout.addWidget(self.slider)

    def set_images(self, before: np.ndarray | None, after: np.ndarray | None) -> None:
        self._before = before
        self._after = after
        self.setVisible(before is not None and after is not None)
        self._refresh()

    def _refresh(self) -> None:
        if self._before is None or self._after is None:
            self.lbl.setPixmap(QPixmap())
            return
        h = min(self._before.shape[0], self._after.shape[0])
        w = min(self._before.shape[1], self._after.shape[1])
        b = cv2.resize(self._before, (w, h))
        a = cv2.resize(self._after, (w, h))
        split = int(w * self.slider.value() / 100)
        out = a.copy()
        out[:, :split] = b[:, :split]
        cv2.line(out, (split, 0), (split, h), (255, 255, 255), 2)
        rgb = cv2.cvtColor(out, cv2.COLOR_BGR2RGB)
        qimg = QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()
        self.lbl.setPixmap(QPixmap.fromImage(qimg).scaled(
            self.lbl.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation,
        ))

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._refresh()
