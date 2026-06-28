"""过滤 RT-DETR 误检（小框、低置信度、与场景不符）。"""
from __future__ import annotations

from typing import Any

# 风光/夜景/建筑里常见误检
_ANIMAL = frozenset({
    "cow", "sheep", "horse", "dog", "cat", "bird", "bear", "elephant",
    "zebra", "giraffe",
})
_SCENE_STRICT = frozenset({"landscape", "night", "architecture", "street"})


def filter_detections(
    detections: list[dict[str, Any]],
    *,
    scene_label: str | None = None,
    image_wh: tuple[int, int] | None = None,
) -> list[dict[str, Any]]:
    if not detections:
        return []
    w, h = image_wh or (1, 1)
    area_img = max(w * h, 1)
    out: list[dict[str, Any]] = []
    for d in detections:
        conf = float(d.get("conf", 0))
        if conf < 0.42:
            continue
        bbox = d.get("bbox") or [0, 0, 0, 0]
        if len(bbox) < 4:
            continue
        box_area = max(0.0, (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])) / area_img
        if box_area < 0.008:
            continue
        cls = str(d.get("class", "")).lower()
        if scene_label in _SCENE_STRICT and cls in _ANIMAL:
            if conf < 0.72 or box_area < 0.025:
                continue
        out.append(d)
    return out
