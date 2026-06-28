"""连拍对比分析（2–3 张）。"""
from __future__ import annotations

from pathlib import Path

from dip.image_io import open_pil, read_bgr
from PySide6.QtCore import QThread, Signal

from configs.loader import load_config
from dip.clarity import analyze_clarity
from dip.color_harmony import analyze_color_harmony
from dip.composition import analyze_composition
from dip.exposure import analyze_exposure
from dip.horizon import analyze_horizon
from dip.white_balance import analyze_white_balance
from engine.diagnosis import build_diagnosis
from models.loader import ModelManager


class CompareAnalyzeWorker(QThread):
    finished = Signal(list)
    error = Signal(str)

    def __init__(self, paths: list[str], checkpoint: str):
        super().__init__()
        self.paths = paths[:3]
        self.checkpoint = checkpoint
        self._mgr = ModelManager()

    def run(self) -> None:
        try:
            cfg = load_config("default.yaml")
            ckpt = Path(self.checkpoint)
            out: list[dict] = []
            for p in self.paths:
                bgr = read_bgr(p)
                if bgr is None:
                    continue
                pil = open_pil(p)
                aesthetic = None
                if ckpt.is_file():
                    model = self._mgr.load_aesthetic(str(ckpt))
                    aesthetic, _ = model.predict_image(
                        pil, self._mgr.device,
                        cfg["model"]["resize_short"], cfg["model"]["input_size"],
                    )
                    self._mgr.unload_aesthetic()
                diag = build_diagnosis(
                    aesthetic,
                    analyze_exposure(bgr),
                    analyze_white_balance(bgr),
                    analyze_horizon(bgr),
                    analyze_color_harmony(bgr, analyze_white_balance(bgr)),
                    analyze_composition(bgr),
                    analyze_clarity(bgr),
                )
                out.append({
                    "path": p,
                    "aesthetic": diag.aesthetic_score,
                    "scene_zh": diag.scene_zh or "—",
                    "summary": diag.summary,
                    "radar": diag.radar,
                })
            if len(out) < 2:
                raise RuntimeError("至少需要 2 张有效图片")
            self.finished.emit(out)
        except Exception as e:
            self.error.emit(str(e))
