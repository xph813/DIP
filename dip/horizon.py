"""地平线检测与自动拉直（从画面内裁切，不镜像扩边）。"""
from __future__ import annotations

from typing import Optional

import cv2
import numpy as np


def detect_horizon_angle(bgr: np.ndarray) -> float:
    """估计近水平线相对图像 x 轴的偏角（度）。正值表示线条右端偏高。"""
    from dip.image_io import is_valid_bgr
    if not is_valid_bgr(bgr):
        return 0.0
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=80, minLineLength=80, maxLineGap=10)
    if lines is None:
        return 0.0
    angles = []
    for x1, y1, x2, y2 in lines[:, 0]:
        dx, dy = x2 - x1, y2 - y1
        if abs(dx) < 1e-3:
            continue
        ang = np.degrees(np.arctan2(dy, dx))
        if abs(ang) < 45:
            angles.append(ang)
    if not angles:
        return 0.0
    return float(np.median(angles))


def is_likely_spurious_tilt(bgr: np.ndarray, angle: float) -> bool:
    h, w = bgr.shape[:2]
    if h >= w * 0.92 and abs(angle) > 3.0:
        return True
    return h > w * 1.12 and abs(angle) > 6.0


def analyze_horizon(bgr: np.ndarray) -> dict:
    angle = detect_horizon_angle(bgr)
    issues = []
    score = 8.0
    if is_likely_spurious_tilt(bgr, angle):
        issues.append(f"检测到倾斜约 {angle:.1f}°（竖构图，可能非地平线）")
        score -= min(1.5, abs(angle) * 0.15)
    elif abs(angle) > 2.0:
        issues.append(f"地平线倾斜约 {angle:.1f}°")
        score -= min(3.0, abs(angle) * 0.4)
    return {"angle_deg": angle, "issues": issues, "score": float(np.clip(score, 1, 10))}


def straighten(bgr: np.ndarray, angle: Optional[float] = None) -> np.ndarray:
    """拉直地平线：旋转后从画面内裁切（与 Lightroom 裁剪框一致）。"""
    from dip.transform import rotate_from_frame

    if angle is None:
        angle = detect_horizon_angle(bgr)
    if abs(angle) < 0.3:
        return bgr.copy()
    # 检测角为 OpenCV/CCW 校正方向；rotate_from_frame 正=顺时针
    return rotate_from_frame(bgr, -angle, keep_aspect=True)


def try_straighten(
    bgr: np.ndarray,
    *,
    force: bool = False,
    min_angle: float = 0.5,
) -> tuple[np.ndarray, str]:
    angle = detect_horizon_angle(bgr)
    if abs(angle) < min_angle:
        return bgr, "无需拉直（角度过小）"
    if not force and is_likely_spurious_tilt(bgr, angle):
        return bgr, f"跳过拉直：竖构图疑似误检 ({angle:.1f}°)，可勾选强制拉直"
    out = straighten(bgr, angle)
    return out, f"拉直地平线 {angle:.1f}°（从画面内裁切）"
