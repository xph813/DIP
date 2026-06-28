"""白平衡 / 色温偏冷偏暖诊断。"""
from __future__ import annotations

import cv2
import numpy as np


def analyze_white_balance(bgr: np.ndarray) -> dict:
    b, g, r = cv2.split(bgr.astype(np.float32))
    rb = (r.mean() + 1) / (b.mean() + 1)
    rg = (r.mean() + 1) / (g.mean() + 1)
    bg = (b.mean() + 1) / (g.mean() + 1)

    issues = []
    score = 7.5
    cast = "中性"
    if rb > 1.08:
        cast = "偏暖"
        issues.append("色温偏暖")
        score -= min(2.0, (rb - 1) * 3)
    elif rb < 0.92:
        cast = "偏冷"
        issues.append("色温偏冷")
        score -= min(2.0, (1 - rb) * 3)

    if abs(rg - 1) > 0.12 or abs(bg - 1) > 0.12:
        issues.append("色彩不平衡")
        score -= 0.8

    return {
        "cast": cast,
        "issues": issues,
        "score": float(np.clip(score, 1, 10)),
        "rb_ratio": float(rb),
    }


def simple_white_balance(bgr: np.ndarray) -> np.ndarray:
    """灰度世界法简单校正。"""
    result = bgr.astype(np.float32)
    avg_b, avg_g, avg_r = [c.mean() + 1e-6 for c in cv2.split(result)]
    gray = (avg_b + avg_g + avg_r) / 3.0
    result[:, :, 0] *= gray / avg_b
    result[:, :, 1] *= gray / avg_g
    result[:, :, 2] *= gray / avg_r
    return np.clip(result, 0, 255).astype(np.uint8)
