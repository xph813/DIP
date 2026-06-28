"""RT-DETR 检测结果 → 中文构图建议。"""
from __future__ import annotations

from typing import Any


def detection_tips(detections: list[dict[str, Any]], img_w: int, img_h: int) -> list[str]:
    if not detections:
        return []
    tips: list[str] = []
    primary = detections[0]
    label = primary.get("label_zh") or primary.get("class", "主体")
    cx, cy = primary.get("centroid_x", 0.5), primary.get("centroid_y", 0.5)

    horiz = []
    if cx < 0.33:
        horiz.append("偏左")
    elif cx > 0.67:
        horiz.append("偏右")
    vert = []
    if cy < 0.33:
        vert.append("偏上")
    elif cy > 0.67:
        vert.append("偏下")

    if horiz or vert:
        pos = "、".join(horiz + vert)
        tips.append(f"检测到{label}位于画面{pos}，可移至三分线交点附近。")
    else:
        tips.append(f"检测到{label}位于画面中心区域，可尝试偏置构图增加张力。")

    if len(detections) > 3:
        tips.append(f"画面内检测到 {len(detections)} 个目标，背景可能较杂，可简化或靠近拍摄。")

    return tips[:2]
