"""换一批参考图（不重新全量分析）。"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import QThread, Signal

from configs.loader import load_config
from engine.retrieval import FaissRetriever


class RefRefreshWorker(QThread):
    finished = Signal(list)
    error = Signal(str)

    def __init__(
        self,
        retrieval_feat: np.ndarray,
        *,
        scene_label: str | None,
        composition_rules: list[str],
        exclude_paths: set[str],
        image_path: str,
    ):
        super().__init__()
        self.feat = retrieval_feat
        self.scene_label = scene_label
        self.composition_rules = composition_rules
        self.exclude_paths = exclude_paths
        self.image_path = image_path

    def run(self) -> None:
        try:
            cfg = load_config("default.yaml")
            paths = cfg["paths"]
            ret_cfg = cfg.get("retrieval", {})
            same_k = int(ret_cfg.get("same_scene_k", 3))
            inspire_k = int(ret_cfg.get("inspire_k", 2))
            primary = (paths["faiss_index"], paths["faiss_meta"])
            secondary = None
            if ret_cfg.get("use_user_index", False):
                ui, um = paths.get("user_faiss_index", ""), paths.get("user_faiss_meta", "")
                if ui and um and Path(ui).is_file() and Path(um).is_file():
                    secondary = (ui, um)
            refs = FaissRetriever(*primary).search_from_paths(
                primary, secondary, self.feat,
                same_k=same_k, inspire_k=inspire_k,
                exclude_path=self.image_path,
                exclude_paths=self.exclude_paths,
                scene_label=self.scene_label,
                composition_rules=self.composition_rules,
                pool=160,
            )
            self.finished.emit(refs)
        except Exception as e:
            self.error.emit(str(e))
