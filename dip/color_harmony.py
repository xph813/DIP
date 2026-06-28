"""色彩和谐：饱和度分布 + 与白平衡联动。"""
from __future__ import annotations

import cv2
import numpy as np


def analyze_color_harmony(bgr: np.ndarray, white_balance: dict | None = None) -> dict:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    s = hsv[:, :, 1].astype(np.float32) / 255.0
    h = hsv[:, :, 0].astype(np.float32)

    sat_mean = float(s.mean())
    sat_std = float(s.std())
    # 过灰或过饱和都扣分
    score = 7.0
    issues = []
    if sat_mean < 0.12:
        issues.append("整体偏灰")
        score -= 2.0
    elif sat_mean > 0.72:
        issues.append("饱和度过高")
        score -= 1.5
    if sat_std < 0.08:
        issues.append("色彩层次不足")
        score -= 1.0
    elif sat_std > 0.35:
        issues.append("色彩杂乱")
        score -= 0.8

    # 色相集中度（排除低饱和像素）
    mask = s > 0.15
    if mask.sum() > 100:
        hues = h[mask]
        hist = np.bincount(hues.astype(int), minlength=180)[:180]
        peak = hist.max() / max(hist.sum(), 1)
        if peak > 0.55:
            issues.append("色调单一")
            score -= 0.5

    if white_balance:
        wb_score = white_balance.get("score", 7)
        score = 0.55 * score + 0.45 * wb_score
        if white_balance.get("issues"):
            issues.extend(white_balance["issues"][:1])

    level = "和谐"
    if "偏灰" in issues or "饱和度过高" in issues:
        level = "需调整"
    elif issues:
        level = "尚可"

    return {
        "sat_mean": sat_mean,
        "sat_std": sat_std,
        "score": float(np.clip(score, 1, 10)),
        "issues": list(dict.fromkeys(issues)),
        "level": level,
    }
