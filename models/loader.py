"""按需加载/释放模型，避免显存常驻。"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import torch
from PIL import Image

from engine.retrieval import FaissRetriever
from models.color_3dlut import LUT3D, load_3dlut
from models.detection import RTDetrDetector
from models.retrieval_features import build_retrieval_vector, color_hist_feature
from models.saliency import U2NetSaliency
from models.swin_aesthetic import SwinAesthetic, load_aesthetic_model
from models.swin_composition import SwinComposition, load_composition_model
from models.swin_scene import SwinScene, load_scene_model


class ModelManager:
    def __init__(self):
        self._aesthetic: Optional[SwinAesthetic] = None
        self._composition: Optional[SwinComposition] = None
        self._scene: Optional[SwinScene] = None
        self._saliency: Optional[U2NetSaliency] = None
        self._detector: Optional[RTDetrDetector] = None
        self._lut3d: Optional[LUT3D] = None
        self._retriever: Optional[FaissRetriever] = None
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    @property
    def device(self) -> torch.device:
        return self._device

    def load_aesthetic(self, checkpoint: str) -> SwinAesthetic:
        self.unload_aesthetic()
        self._aesthetic = load_aesthetic_model(checkpoint, self._device)
        return self._aesthetic

    def unload_aesthetic(self) -> None:
        self._aesthetic = None
        self._clear_cuda()

    def extract_retrieval_features(
        self,
        image: Image.Image,
        bgr: np.ndarray,
        aesthetic_ckpt: str,
        resize_short: int,
        crop: int,
        composition_ckpt: str = "",
    ) -> Optional[np.ndarray]:
        model = self.load_aesthetic(aesthetic_ckpt)
        aes_f = model.extract_features(image, self._device, resize_short, crop)
        self.unload_aesthetic()

        comp_p = None
        if composition_ckpt and Path(composition_ckpt).is_file():
            _, comp_p = self.run_composition(image, composition_ckpt, resize_short, crop)
            self.unload_composition()

        return build_retrieval_vector(aes_f, comp_p, color_hist_feature(bgr))

    def get_retriever(self, index_path: str, meta_path: str) -> FaissRetriever:
        self._retriever = FaissRetriever(index_path, meta_path)
        return self._retriever

    def run_saliency(self, bgr: np.ndarray, onnx_path: str) -> Optional[np.ndarray]:
        if not onnx_path or not Path(onnx_path).is_file():
            return None
        try:
            self._saliency = U2NetSaliency(onnx_path)
            return self._saliency.predict_map(bgr)
        except Exception:
            return None

    def unload_saliency(self) -> None:
        if self._saliency:
            self._saliency.close()
        self._saliency = None

    def run_composition(
        self, image: Image.Image, checkpoint: str, resize_short: int, crop: int,
    ) -> tuple[list[str], list[float]]:
        self.unload_composition()
        self._composition = load_composition_model(checkpoint, self._device)
        return self._composition.predict_image(image, self._device, resize_short, crop)

    def unload_composition(self) -> None:
        self._composition = None
        self._clear_cuda()

    def run_scene(
        self, image: Image.Image, checkpoint: str, resize_short: int, crop: int,
    ) -> tuple[str, str, float]:
        self.unload_scene()
        self._scene = load_scene_model(checkpoint, self._device)
        return self._scene.predict_image(image, self._device, resize_short, crop)

    def unload_scene(self) -> None:
        self._scene = None
        self._clear_cuda()

    def run_detection(self, bgr: np.ndarray, weights: str) -> list:
        self.unload_detection()
        try:
            self._detector = RTDetrDetector(weights)
            return self._detector.detect(bgr)
        except Exception:
            return []

    def unload_detection(self) -> None:
        if self._detector:
            self._detector.close()
        self._detector = None
        self._clear_cuda()

    def run_lut3d(self, bgr: np.ndarray, checkpoint: str) -> np.ndarray:
        self.unload_lut3d()
        self._lut3d = load_3dlut(checkpoint, self._device)
        return self._lut3d.enhance_bgr(bgr, self._device)

    def unload_lut3d(self) -> None:
        self._lut3d = None
        self._clear_cuda()

    def _clear_cuda(self) -> None:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
