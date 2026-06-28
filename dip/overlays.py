"""预览叠加：三分法网格、水平仪。"""
from __future__ import annotations

import cv2
import numpy as np

from dip.horizon import detect_horizon_angle


def draw_guide_overlay(bgr: np.ndarray, *, show_thirds: bool = True, show_horizon: bool = True) -> np.ndarray:
    out = bgr.copy()
    h, w = out.shape[:2]

    if show_thirds:
        c = (0, 255, 180)
        for i in (1, 2):
            x, y = w * i // 3, h * i // 3
            cv2.line(out, (x, 0), (x, h), c, 1, cv2.LINE_AA)
            cv2.line(out, (0, y), (w, y), c, 1, cv2.LINE_AA)

    if show_horizon:
        angle = detect_horizon_angle(bgr)
        cx, cy = w // 2, h // 2
        length = int(w * 0.42)
        rad = np.radians(angle)
        x1 = int(cx - length * np.cos(rad))
        y1 = int(cy - length * np.sin(rad))
        x2 = int(cx + length * np.cos(rad))
        y2 = int(cy + length * np.sin(rad))
        color = (80, 200, 255) if abs(angle) <= 2 else (80, 80, 255)
        cv2.line(out, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
        cv2.putText(
            out, f"{angle:+.1f} deg", (10, h - 12),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA,
        )
    return out
