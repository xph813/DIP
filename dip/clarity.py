"""清晰度 / 锐度：拉普拉斯方差。"""
from __future__ import annotations

import cv2
import numpy as np


def analyze_clarity(bgr: np.ndarray) -> dict:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    side = min(h, w, 512)
    if side < h or side < w:
        y0, x0 = (h - side) // 2, (w - side) // 2
        gray = gray[y0 : y0 + side, x0 : x0 + side]

    lap = cv2.Laplacian(gray, cv2.CV_64F)
    var = float(lap.var())
    # 经验映射：模糊 <80，一般 80–400，清晰 >400
    score = float(np.clip((var - 40) / 60, 1, 10))
    if var >= 500:
        score = min(10.0, 7.5 + (var - 500) / 400)
    elif var >= 150:
        score = 5.5 + (var - 150) / 100

    issues = []
    if var < 80:
        issues.append("偏模糊/抖动")
    elif var < 150:
        issues.append("锐度一般")

    return {
        "laplacian_var": var,
        "score": float(np.clip(score, 1, 10)),
        "issues": issues,
        "level": "清晰" if var >= 200 else ("一般" if var >= 80 else "偏糊"),
    }
