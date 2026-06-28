"""Coach 设置：用户参考库、检索参数。"""
from __future__ import annotations

from pathlib import Path

import yaml
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QLabel,
    QLineEdit,
    QVBoxLayout,
)

from configs.loader import ROOT, load_config


def _local_config_path() -> Path:
    return ROOT / "configs" / "local.yaml"


def load_local_overrides() -> dict:
    path = _local_config_path()
    if not path.is_file():
        return {}
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def save_local_overrides(data: dict) -> None:
    path = _local_config_path()
    path.write_text(yaml.dump(data, allow_unicode=True, default_flow_style=False), encoding="utf-8")


class SettingsDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Coach 设置")
        self.resize(480, 220)
        cfg = load_config("default.yaml")
        local = load_local_overrides()
        ret = {**cfg.get("retrieval", {}), **local.get("retrieval", {})}

        layout = QVBoxLayout(self)
        form = QFormLayout()

        self.chk_user_index = QCheckBox("启用我的参考图索引")
        self.chk_user_index.setChecked(bool(ret.get("use_user_index", False)))
        form.addRow(self.chk_user_index)

        self.folder = QLineEdit(local.get("user_ref_folder", ""))
        btn_browse = QLabel('<a href="#">选择文件夹…</a>')
        btn_browse.linkActivated.connect(self._pick_folder)
        form.addRow("参考图文件夹", self.folder)
        form.addRow("", btn_browse)

        layout.addLayout(form)
        layout.addWidget(QLabel(
            "提示：选文件夹后运行\n"
            "python data/build_user_faiss_index.py --folder <路径>\n"
            "然后勾选启用。"
        ))

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _pick_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "选择参考图文件夹")
        if folder:
            self.folder.setText(folder)

    def apply(self) -> None:
        data = {
            "retrieval": {
                "use_user_index": self.chk_user_index.isChecked(),
            },
            "user_ref_folder": self.folder.text().strip(),
        }
        save_local_overrides(data)
