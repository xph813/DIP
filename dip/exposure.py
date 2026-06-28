"""曝光诊断：直方图分析过曝/欠曝/动态范围。"""
from __future__ import annotations

import cv2
import numpy as np


def analyze_exposure(bgr: np.ndarray) -> dict:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).flatten()
    total = hist.sum() + 1e-6
    dark = hist[:30].sum() / total
    bright = hist[220:].sum() / total
    mid = hist[80:180].sum() / total

    issues = []
    score = 7.0
    if dark > 0.15:
        issues.append("欠曝")
        score -= min(2.5, dark * 8)
    if bright > 0.12:
        issues.append("过曝")
        score -= min(2.5, bright * 8)
    if mid < 0.25:
        issues.append("动态范围不足")
        score -= 1.0

    level = "正常"
    if "过曝" in issues and "欠曝" in issues:
        level = "反差过大"
    elif "过曝" in issues:
        level = "偏亮/过曝"
    elif "欠曝" in issues:
        level = "偏暗/欠曝"
    elif "动态范围不足" in issues:
        level = "对比度偏低"

    return {
        "level": level,
        "issues": issues,
        "score": float(np.clip(score, 1, 10)),
        "dark_ratio": float(dark),
        "bright_ratio": float(bright),
    }
