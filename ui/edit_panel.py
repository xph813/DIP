"""编辑面板 — 用户勾选后才生成预览。"""
from __future__ import annotations

import cv2
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from dip.preset_lut import PRESETS
from engine.edit_pipeline import EditOptions, apply_edits, suggest_from_diagnosis

INSTRUCTION_HINTS = (
    "让画面更通透一点",
    "调暖一点，增加阳光感",
    "更电影感，提高对比度",
    "清新日系，略微过曝",
    "尺寸减半",
)


def bgr_to_qimage(bgr):
    rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    h, w, ch = rgb.shape
    return QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()


class EditPanel(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._image_path: str | None = None
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        hint = QLabel(
            "② 编辑：勾选要应用的修正，点击「生成预览」。不会自动改图。"
        )
        hint.setWordWrap(True)
        layout.addWidget(hint)

        opts_box = QGroupBox("编辑选项")
        ol = QVBoxLayout(opts_box)
        self.chk_straighten = QCheckBox("拉直地平线（勾选即执行，风光照推荐）")
        self.chk_exposure = QCheckBox("曝光补偿 (CLAHE)")
        self.chk_wb = QCheckBox("白平衡校正")
        self.chk_clarity = QCheckBox("通透感 / 锐化")
        for c in (self.chk_straighten, self.chk_exposure, self.chk_wb, self.chk_clarity):
            ol.addWidget(c)

        row = QHBoxLayout()
        row.addWidget(QLabel("风格预设:"))
        self.preset_combo = QComboBox()
        self.preset_combo.addItems(list(PRESETS.keys()))
        row.addWidget(self.preset_combo, stretch=1)
        ol.addLayout(row)

        row2 = QHBoxLayout()
        row2.addWidget(QLabel("附加指令:"))
        self.instruction_combo = QComboBox()
        self.instruction_combo.setEditable(True)
        self.instruction_combo.addItems(INSTRUCTION_HINTS)
        le = self.instruction_combo.lineEdit()
        if le is not None:
            le.setPlaceholderText("可选，留空则仅应用上方勾选项")
        self.instruction_combo.setCurrentIndex(-1)
        self.instruction_combo.setEditText("")
        row2.addWidget(self.instruction_combo, stretch=1)
        ol.addLayout(row2)
        layout.addWidget(opts_box)

        self.btn_preview = QPushButton("生成预览")
        self.btn_preview.setEnabled(False)
        layout.addWidget(self.btn_preview)

        img_row = QHBoxLayout()
        img_box_l = QGroupBox("原图")
        ll = QVBoxLayout(img_box_l)
        self.lbl_orig = QLabel("—")
        self.lbl_orig.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_orig.setMinimumSize(280, 280)
        self.lbl_orig.setStyleSheet("border:1px solid #444; background:#222; color:#888;")
        ll.addWidget(self.lbl_orig)
        img_row.addWidget(img_box_l)

        img_box_r = QGroupBox("编辑预览")
        rl = QVBoxLayout(img_box_r)
        self.lbl_preview = QLabel("勾选选项后点「生成预览」")
        self.lbl_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_preview.setMinimumSize(280, 280)
        self.lbl_preview.setStyleSheet("border:1px solid #444; background:#222; color:#888;")
        rl.addWidget(self.lbl_preview)
        img_row.addWidget(img_box_r)
        layout.addLayout(img_row)

        self.txt_steps = QTextEdit()
        self.txt_steps.setReadOnly(True)
        self.txt_steps.setMaximumHeight(80)
        self.txt_steps.setPlaceholderText("执行的步骤将显示在这里…")
        layout.addWidget(self.txt_steps)

    def set_image(self, path: str | None) -> None:
        self._image_path = path
        self.btn_preview.setEnabled(bool(path))
        self.lbl_preview.setText("勾选选项后点「生成预览」")
        self.lbl_preview.setPixmap(QPixmap())
        self.txt_steps.clear()
        self.instruction_combo.setEditText("")
        if not path:
            self.lbl_orig.setText("—")
            self.lbl_orig.setPixmap(QPixmap())
            return
        pix = QPixmap(path).scaled(
            self.lbl_orig.size(), Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.lbl_orig.setPixmap(pix)

    def apply_diagnosis_hints(self, diag) -> None:
        opts = suggest_from_diagnosis(diag)
        self.chk_straighten.setChecked(opts.straighten)
        self.chk_exposure.setChecked(opts.exposure)
        self.chk_wb.setChecked(opts.white_balance)
        self.chk_clarity.setChecked(opts.clarity)
        hints = []
        if opts.straighten:
            hints.append("建议拉直")
        if opts.exposure:
            hints.append("曝光")
        if opts.white_balance:
            hints.append("白平衡")
        if opts.clarity:
            hints.append("通透")
        if hints:
            self.txt_steps.setPlaceholderText("已根据诊断预选：" + "、".join(hints) + "（可取消勾选）")
        self.instruction_combo.setEditText("")

    def collect_options(self) -> EditOptions:
        return EditOptions(
            straighten=self.chk_straighten.isChecked(),
            exposure=self.chk_exposure.isChecked(),
            white_balance=self.chk_wb.isChecked(),
            clarity=self.chk_clarity.isChecked(),
            preset=self.preset_combo.currentText(),
            instruction=self.instruction_combo.currentText().strip(),
        )

    def run_preview(self) -> list[str] | None:
        if not self._image_path:
            return None
        bgr = cv2.imread(self._image_path)
        if bgr is None:
            return None
        out, steps = apply_edits(bgr, self.collect_options())
        pix = QPixmap.fromImage(bgr_to_qimage(out)).scaled(
            self.lbl_preview.size(), Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.lbl_preview.setPixmap(pix)
        self.txt_steps.setText("；".join(steps))
        return steps
