"""检索特征：Swin 美学 + 构图概率 + 色彩直方图（避免单一美学向量总命中同一批图）。"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def color_hist_feature(bgr: np.ndarray, h_bins: int = 32, s_bins: int = 16) -> np.ndarray:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0], None, [h_bins], [0, 180]).flatten()
    s = cv2.calcHist([hsv], [1], None, [s_bins], [0, 256]).flatten()
    v = cv2.calcHist([hsv], [2], None, [s_bins], [0, 256]).flatten()
    feat = np.concatenate([h, s, v]).astype(np.float32)
    n = np.linalg.norm(feat)
    return feat / n if n > 1e-8 else feat


def build_retrieval_vector(
    aesthetic_feat: np.ndarray,
    composition_probs: np.ndarray | None,
    color_feat: np.ndarray,
    *,
    w_aes: float = 1.0,
    w_comp: float = 0.45,
    w_color: float = 0.35,
) -> np.ndarray:
    parts = [w_aes * aesthetic_feat.astype(np.float32)]
    if composition_probs is not None and len(composition_probs):
        parts.append(w_comp * np.asarray(composition_probs, dtype=np.float32))
    parts.append(w_color * color_feat)
    vec = np.concatenate(parts)
    n = np.linalg.norm(vec)
    return (vec / n if n > 1e-8 else vec).astype(np.float32)
