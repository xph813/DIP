"""创意改图面板 — 生成式模型，默认关闭，明确警告。"""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

GENERATIVE_HINTS = (
    "make it look like a watercolor painting",
    "turn the sky into sunset colors",
    "add snow to the scene",
)


class CreativePanel(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._image_path: str | None = None
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)

        warn = QLabel(
            "⚠ ③ 创意改图：使用扩散模型重绘画面，可能改变细节（手/脸/文字易失真）。"
            " 摄影后期请用「编辑」Tab；此处仅适合创意效果。"
        )
        warn.setWordWrap(True)
        warn.setStyleSheet("color: #c60; font-weight: bold; padding: 6px;")
        layout.addWidget(warn)

        box = QGroupBox("生成式改图 (InstructPix2Pix)")
        bl = QVBoxLayout(box)

        self.chk_generative = QCheckBox("启用生成式模型（我已了解可能失真）")
        bl.addWidget(self.chk_generative)

        row = QHBoxLayout()
        row.addWidget(QLabel("英文创意指令:"))
        self.instruction = QComboBox()
        self.instruction.setEditable(True)
        self.instruction.addItems(GENERATIVE_HINTS)
        self.instruction.setMinimumWidth(320)
        row.addWidget(self.instruction, stretch=1)
        bl.addLayout(row)

        self.btn_run = QPushButton("生成创意预览")
        self.btn_run.setEnabled(False)
        bl.addWidget(self.btn_run)
        layout.addWidget(box)

        self.lbl_preview = QLabel("生成结果")
        self.lbl_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_preview.setMinimumSize(400, 400)
        self.lbl_preview.setStyleSheet("border:1px solid #444; background:#222; color:#888;")
        layout.addWidget(self.lbl_preview, stretch=1)

    def set_image(self, path: str | None) -> None:
        self._image_path = path
        self.btn_run.setEnabled(bool(path))
        self.lbl_preview.setText("生成结果")
        self.lbl_preview.setPixmap(QPixmap())

    def show_result(self, qimage) -> None:
        pix = QPixmap.fromImage(qimage).scaled(
            self.lbl_preview.size(), Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.lbl_preview.setPixmap(pix)
