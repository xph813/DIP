"""批量分析结果对话框。"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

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


class BatchResultDialog(QDialog):
    def __init__(self, results: list[dict], parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"批量点评 ({len(results)} 张)")
        self.resize(720, 420)
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("按美学分排序 · 只读分析，未修改任何图片"))

        table = QTableWidget(len(results), 5)
        table.setHorizontalHeaderLabels(["#", "文件", "美学", "场景", "摘要"])
        for i, r in enumerate(results):
            table.setItem(i, 0, QTableWidgetItem(str(i + 1)))
            table.setItem(i, 1, QTableWidgetItem(Path(r["path"]).name))
            aes = f"{r['aesthetic']:.2f}" if r.get("aesthetic") is not None else "—"
            table.setItem(i, 2, QTableWidgetItem(aes))
            table.setItem(i, 3, QTableWidgetItem(r.get("scene_zh", "—")))
            table.setItem(i, 4, QTableWidgetItem(r.get("summary", "")))
        table.resizeColumnsToContents()
        layout.addWidget(table)

        row = QHBoxLayout()
        btn_close = QPushButton("关闭")
        btn_close.clicked.connect(self.accept)
        self._results = results
        self._table = table
        btn_open = QPushButton("打开选中 → Coach 详析")
        btn_open.clicked.connect(self._open_selected)
        btn_export = QPushButton("导出本批摘要")
        btn_export.clicked.connect(self._export_summary)
        btn_album = QPushButton("相册项目报告")
        btn_album.clicked.connect(self._open_album)
        row.addWidget(btn_open)
        row.addWidget(btn_export)
        row.addWidget(btn_album)
        row.addStretch()
        row.addWidget(btn_close)
        layout.addLayout(row)

    def _open_selected(self) -> None:
        rows = self._table.selectionModel().selectedRows()
        if not rows:
            rows = [self._table.model().index(0, 0)]
        row = rows[0].row()
        path = self._results[row]["path"]
        parent = self.parent()
        if parent and hasattr(parent, "load_image_and_analyze"):
            parent.load_image_and_analyze(path)
        self.accept()

    def _export_summary(self) -> None:
        from PySide6.QtWidgets import QFileDialog
        folder = QFileDialog.getExistingDirectory(self, "选择导出文件夹")
        if not folder:
            return
        out = Path(folder) / f"batch_summary_{datetime.now().strftime('%Y%m%d_%H%M')}.md"
        lines = ["# 批量点评摘要", "", f"共 {len(self._results)} 张", ""]
        for i, r in enumerate(self._results, 1):
            aes = f"{r['aesthetic']:.2f}" if r.get("aesthetic") is not None else "—"
            lines.append(f"## {i}. {Path(r['path']).name}")
            lines.append(f"- 美学: {aes}")
            lines.append(f"- 场景: {r.get('scene_zh', '—')}")
            lines.append(f"- {r.get('summary', '')}")
            lines.append("")
        out.write_text("\n".join(lines), encoding="utf-8")

    def _open_album(self) -> None:
        from ui.album_project_dialog import AlbumProjectDialog
        AlbumProjectDialog(self._results, self.parent()).exec()
        self.accept()
