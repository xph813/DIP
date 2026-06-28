"""连拍对比：2–3 张并排雷达对比。"""
from __future__ import annotations

from pathlib import Path

from dip.image_io import read_bgr
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from ui.coach_canvas import bgr_to_qpixmap
from ui.radar_widget import RadarWidget


class CompareDialog(QDialog):
    def __init__(self, results: list[dict], parent=None):
        super().__init__(parent)
        self.setWindowTitle("连拍对比")
        self.resize(900, 520)
        layout = QVBoxLayout(self)

        row = QHBoxLayout()
        self.radars: list[RadarWidget] = []
        for i, r in enumerate(results[:3]):
            box = QVBoxLayout()
            name = Path(r["path"]).name
            lbl = QLabel(name)
            lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            lbl.setWordWrap(True)
            img = read_bgr(r["path"])
            il = QLabel()
            il.setAlignment(Qt.AlignmentFlag.AlignCenter)
            il.setMinimumSize(220, 180)
            if img is not None:
                il.setPixmap(bgr_to_qpixmap(img, il.size()))
            radar = RadarWidget()
            radar.setMinimumSize(160, 160)
            if r.get("radar"):
                radar.set_scores(r["radar"])
            box.addWidget(lbl)
            box.addWidget(il)
            box.addWidget(radar)
            row.addLayout(box)
            self.radars.append(radar)
        layout.addLayout(row)

        best_i = max(range(len(results)), key=lambda i: results[i].get("aesthetic") or 0)
        tips = [
            f"推荐选第 {best_i + 1} 张（美学 {results[best_i].get('aesthetic', 0):.2f}）",
        ]
        for i, r in enumerate(results):
            if i != best_i and r.get("radar") and results[best_i].get("radar"):
                weak = min(r["radar"], key=r["radar"].get)
                tips.append(f"第{i + 1}张弱项：{weak} ({r['radar'][weak]:.1f})")
        layout.addWidget(QLabel(" · ".join(tips)))

        table = QTableWidget(len(results), 4)
        table.setHorizontalHeaderLabels(["文件", "美学", "场景", "摘要"])
        for i, r in enumerate(results):
            table.setItem(i, 0, QTableWidgetItem(Path(r["path"]).name))
            table.setItem(i, 1, QTableWidgetItem(
                f"{r['aesthetic']:.2f}" if r.get("aesthetic") else "—"))
            table.setItem(i, 2, QTableWidgetItem(r.get("scene_zh", "—")))
            table.setItem(i, 3, QTableWidgetItem(r.get("summary", "")[:60]))
        layout.addWidget(table)

        btn = QPushButton("关闭")
        btn.clicked.connect(self.accept)
        layout.addWidget(btn)
