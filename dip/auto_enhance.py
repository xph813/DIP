"""MVP 一键优化：曝光 + 白平衡 + 拉直。"""
from __future__ import annotations

import cv2
import numpy as np

from dip.exposure import analyze_exposure
from dip.horizon import try_straighten
from dip.white_balance import analyze_white_balance, simple_white_balance


def auto_enhance(bgr: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """返回优化后图像与执行步骤说明（保守：只做必要修正，保留有意为之的暖色调）。"""
    steps: list[str] = []
    out = bgr.copy()

    exp = analyze_exposure(out)
    if exp["issues"]:
        lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l = clahe.apply(l)
        out = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)
        steps.append("CLAHE 曝光补偿")

    wb = analyze_white_balance(out)
    rb = wb.get("rb_ratio", 1.0)
    # 仅明显偏色时才校正；轻微暖色（如日落、室内暖光）保留
    needs_wb = wb.get("score", 10) < 6.0 or rb > 1.18 or rb < 0.82
    if needs_wb:
        corrected = simple_white_balance(out)
        if not np.array_equal(corrected, out):
            blend = 0.55 if wb.get("score", 10) >= 5.0 else 1.0
            out = cv2.addWeighted(corrected, blend, out, 1.0 - blend, 0)
            steps.append("白平衡校正")

    out, msg = try_straighten(out, force=False, min_angle=1.0)
    if "拉直" in msg:
        steps.append(msg)

    if not steps:
        steps.append("无需调整")
    return out, steps
