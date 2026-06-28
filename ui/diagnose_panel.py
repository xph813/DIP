"""诊断面板 — 只读，分析时不改图。"""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSplitter,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from ui.radar_widget import RadarWidget


class DiagnosePanel(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        splitter = QSplitter(Qt.Orientation.Horizontal)

        left = QWidget()
        llay = QVBoxLayout(left)
        img_box = QGroupBox("原图（分析不修改）")
        il = QVBoxLayout(img_box)
        self.lbl_preview = QLabel("请先选择图片并开始分析")
        self.lbl_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_preview.setMinimumSize(360, 360)
        self.lbl_preview.setStyleSheet("border:1px solid #ccc; background:#222; color:#aaa;")
        il.addWidget(self.lbl_preview)
        llay.addWidget(img_box)

        ref_box = QGroupBox("相似参考图 (FAISS)")
        ref_lay = QHBoxLayout(ref_box)
        self.ref_labels: list[QLabel] = []
        for i in range(3):
            lb = QLabel(f"参考{i + 1}")
            lb.setAlignment(Qt.AlignmentFlag.AlignCenter)
            lb.setMinimumSize(160, 120)
            lb.setStyleSheet("border:1px solid #444; background:#222; color:#888;")
            ref_lay.addWidget(lb)
            self.ref_labels.append(lb)
        llay.addWidget(ref_box)
        splitter.addWidget(left)

        right_tabs = QTabWidget()
        tab_main = QWidget()
        rlayout = QVBoxLayout(tab_main)

        score_box = QGroupBox("美学评分")
        sl = QVBoxLayout(score_box)
        self.lbl_score = QLabel("—")
        self.lbl_score.setStyleSheet("font-size: 28px; font-weight: bold;")
        sl.addWidget(self.lbl_score)
        rlayout.addWidget(score_box)

        radar_box = QGroupBox("六维雷达")
        rb = QVBoxLayout(radar_box)
        self.radar = RadarWidget()
        self.radar.setMinimumSize(260, 260)
        rb.addWidget(self.radar)
        rlayout.addWidget(radar_box)

        diag_box = QGroupBox("诊断摘要")
        self.txt_diag = QTextEdit()
        self.txt_diag.setReadOnly(True)
        db = QVBoxLayout(diag_box)
        db.addWidget(self.txt_diag)
        rlayout.addWidget(diag_box)

        sug_box = QGroupBox("改进建议")
        self.txt_sug = QTextEdit()
        self.txt_sug.setReadOnly(True)
        sb = QVBoxLayout(sug_box)
        sb.addWidget(self.txt_sug)
        scroll = QScrollArea()
        scroll.setWidget(sug_box)
        scroll.setWidgetResizable(True)
        rlayout.addWidget(scroll, stretch=1)
        right_tabs.addTab(tab_main, "结构化诊断")

        tab_vlm = QWidget()
        vlay = QVBoxLayout(tab_vlm)
        self.btn_vlm = QPushButton("生成 AI 自然语言点评 (Qwen2.5-VL)")
        self.btn_vlm.setEnabled(False)
        vlay.addWidget(self.btn_vlm)
        self.txt_vlm = QTextEdit()
        self.txt_vlm.setReadOnly(True)
        self.txt_vlm.setPlaceholderText("分析完成后点击上方按钮，首次加载约 1–2 分钟…")
        vlay.addWidget(self.txt_vlm)
        right_tabs.addTab(tab_vlm, "AI 点评")

        splitter.addWidget(right_tabs)
        splitter.setSizes([520, 420])
        layout.addWidget(splitter)

    def show_image(self, path: str) -> None:
        pix = QPixmap(path).scaled(
            self.lbl_preview.size(), Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.lbl_preview.setPixmap(pix)

    def clear_results(self) -> None:
        self.lbl_score.setText("—")
        self.radar.set_scores({})
        self.txt_diag.clear()
        self.txt_sug.clear()
        self.txt_vlm.clear()
        self.btn_vlm.setEnabled(False)
        for lb in self.ref_labels:
            lb.setText("参考图")
            lb.setPixmap(QPixmap())

    def fill_results(self, result: dict) -> None:
        diag = result["diagnosis"]
        if diag.aesthetic_score is not None:
            self.lbl_score.setText(f"{diag.aesthetic_score:.2f} / 10")
        elif result.get("has_model"):
            self.lbl_score.setText("—")
        else:
            self.lbl_score.setText("未训练")

        if diag.radar:
            self.radar.set_scores(diag.radar)

        lines = [diag.summary, ""]
        for it in diag.items:
            lines.append(f"• {it['text']}")
        self.txt_diag.setText("\n".join(lines))

        sug_lines = []
        for s in result.get("suggestions", []):
            sug_lines.append(s["title"])
            sug_lines.append(f"  原因: {s['reason']}")
            for a in s["actions"]:
                sug_lines.append(f"  → {a}")
            sug_lines.append("")
        self.txt_sug.setText("\n".join(sug_lines))

        refs = result.get("references", [])
        for i, lb in enumerate(self.ref_labels):
            if i < len(refs) and Path(refs[i]["path"]).is_file():
                pix = QPixmap(refs[i]["path"]).scaled(
                    lb.size(), Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
                lb.setPixmap(pix)
                lb.setToolTip(f"AVA 美学 {refs[i]['score']:.1f}")
            else:
                lb.setText("无索引" if i == 0 and not refs else "—")
                lb.setPixmap(QPixmap())

        if "original_qimage" in result:
            pix = QPixmap.fromImage(result["original_qimage"]).scaled(
                self.lbl_preview.size(), Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            self.lbl_preview.setPixmap(pix)

        self.btn_vlm.setEnabled(True)
