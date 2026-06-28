"""相册批量只读分析。"""
from __future__ import annotations

from pathlib import Path

import cv2
from PIL import Image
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

from dip.image_io import ALL_IMAGE_EXTENSIONS, read_bgr, open_pil

_IMAGE_EXTS = ALL_IMAGE_EXTENSIONS


class BatchAnalyzeWorker(QThread):
    progress = Signal(int, int, str)
    finished = Signal(list)
    error = Signal(str)

    def __init__(self, folder: str, checkpoint: str, *, max_images: int = 50):
        super().__init__()
        self.folder = folder
        self.checkpoint = checkpoint
        self.max_images = max_images
        self._mgr = ModelManager()

    def run(self) -> None:
        try:
            cfg = load_config("default.yaml")
            inf = cfg.get("inference", {})
            paths = cfg["paths"]
            files = sorted(
                p for p in Path(self.folder).iterdir()
                if p.suffix.lower() in _IMAGE_EXTS
            )[: self.max_images]
            if not files:
                raise RuntimeError("文件夹内没有图片")
            ckpt = Path(self.checkpoint)
            results: list[dict] = []
            for i, fp in enumerate(files):
                self.progress.emit(i + 1, len(files), fp.name)
                bgr = read_bgr(str(fp))
                if bgr is None:
                    continue
                pil = open_pil(fp)
                aesthetic = None
                if ckpt.is_file():
                    model = self._mgr.load_aesthetic(str(ckpt))
                    aesthetic, _ = model.predict_image(
                        pil, self._mgr.device,
                        cfg["model"]["resize_short"], cfg["model"]["input_size"],
                    )
                    self._mgr.unload_aesthetic()
                exposure = analyze_exposure(bgr)
                wb = analyze_white_balance(bgr)
                horizon = analyze_horizon(bgr)
                color = analyze_color_harmony(bgr, wb)
                clarity = analyze_clarity(bgr)
                composition = analyze_composition(bgr)
                scene = None
                scene_ckpt = paths.get("scene_checkpoint", "")
                if inf.get("use_scene_head") and scene_ckpt and Path(scene_ckpt).is_file():
                    scene = self._mgr.run_scene(
                        pil, scene_ckpt, cfg["model"]["resize_short"], cfg["model"]["input_size"],
                    )
                    self._mgr.unload_scene()
                diag = build_diagnosis(
                    aesthetic, exposure, wb, horizon, color, composition, clarity, scene=scene,
                )
                results.append({
                    "path": str(fp),
                    "aesthetic": diag.aesthetic_score,
                    "scene_zh": diag.scene_zh or "—",
                    "summary": diag.summary[:80],
                    "radar_min": min(diag.radar.values()) if diag.radar else 0,
                    "radar": dict(diag.radar or {}),
                })
            results.sort(key=lambda x: (x["aesthetic"] or 0), reverse=True)
            self.finished.emit(results)
        except Exception as e:
            self.error.emit(str(e))
