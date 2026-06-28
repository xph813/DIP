"""相册项目对话框。"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
)

from engine.album_project import build_album_summary, format_album_report


class AlbumProjectDialog(QDialog):
    def __init__(self, results: list[dict], parent=None):
        super().__init__(parent)
        self.setWindowTitle("相册 Coach 项目")
        self.resize(640, 480)
        self._results = results
        self._summary = build_album_summary(results)
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(
            f"文件夹: {self._summary.get('folder_hint', '—')} · "
            f"{self._summary.get('count', 0)} 张 · "
            f"平均美学 {self._summary.get('avg_aesthetic', 0):.2f}"
        ))
        self.txt = QTextEdit()
        self.txt.setReadOnly(True)
        self.txt.setText(format_album_report(self._summary))
        layout.addWidget(self.txt)
        row = QHBoxLayout()
        btn_best = QPushButton("打开最佳 → Coach")
        btn_best.clicked.connect(self._open_best)
        btn_export = QPushButton("导出项目报告")
        btn_export.clicked.connect(self._export)
        btn_close = QPushButton("关闭")
        btn_close.clicked.connect(self.accept)
        row.addWidget(btn_best)
        row.addWidget(btn_export)
        row.addStretch()
        row.addWidget(btn_close)
        layout.addLayout(row)

    def _open_best(self) -> None:
        best = self._summary.get("best3", [])
        if not best:
            return
        parent = self.parent()
        if parent and hasattr(parent, "load_image_and_analyze"):
            parent.load_image_and_analyze(best[0]["path"])
        self.accept()

    def _export(self) -> None:
        from PySide6.QtWidgets import QFileDialog
        path, _ = QFileDialog.getSaveFileName(
            self, "导出相册报告", str(Path.home() / "album_coach.md"), "Markdown (*.md)",
        )
        if path:
            Path(path).write_text(self.txt.toPlainText(), encoding="utf-8")
