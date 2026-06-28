"""批量应用编辑配方。"""
from __future__ import annotations

from pathlib import Path

import cv2
from PySide6.QtCore import QThread, Signal

from engine.edit_recipe import EditRecipe, apply_recipe

from dip.image_io import ALL_IMAGE_EXTENSIONS, read_bgr

_IMAGE_EXTS = ALL_IMAGE_EXTENSIONS


class RecipeBatchWorker(QThread):
    progress = Signal(int, int, str)
    finished = Signal(list)
    error = Signal(str)

    def __init__(self, folder: str, recipe: EditRecipe, output_dir: str):
        super().__init__()
        self.folder = folder
        self.recipe = recipe
        self.output_dir = Path(output_dir)

    def run(self) -> None:
        try:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            files = sorted(
                p for p in Path(self.folder).iterdir()
                if p.suffix.lower() in _IMAGE_EXTS
            )
            if not files:
                raise RuntimeError("文件夹内没有图片")
            done: list[str] = []
            for i, fp in enumerate(files):
                self.progress.emit(i + 1, len(files), fp.name)
                bgr = read_bgr(str(fp))
                if bgr is None:
                    continue
                out, _ = apply_recipe(bgr, self.recipe)
                dest = self.output_dir / f"{fp.stem}_coach{fp.suffix}"
                cv2.imwrite(str(dest), out)
                done.append(str(dest))
            self.finished.emit(done)
        except Exception as e:
            self.error.emit(str(e))
