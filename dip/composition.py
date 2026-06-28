"""构图辅助：显著性重心 vs 三分法。"""
from __future__ import annotations

from typing import Optional

import cv2
import numpy as np


def _centroid_from_saliency(sal: np.ndarray) -> tuple[float, float]:
    sal = sal.astype(np.float64)
    total = sal.sum()
    if total < 1e-6:
        h, w = sal.shape
        return w / 2, h / 2
    ys, xs = np.indices(sal.shape)
    cx = (xs * sal).sum() / total
    cy = (ys * sal).sum() / total
    return float(cx), float(cy)


def _score_thirds(cx: float, cy: float, w: int, h: int) -> tuple[float, list[str]]:
    tx = [w / 3, 2 * w / 3]
    ty = [h / 3, 2 * h / 3]
    dx = min(abs(cx - t) for t in tx) / w
    dy = min(abs(cy - t) for t in ty) / h
    dist = (dx**2 + dy**2) ** 0.5
    score = float(np.clip(10 - dist * 22, 1, 10))
    issues = []
    if dist > 0.22:
        side = []
        if cx < w * 0.35:
            side.append("偏左")
        elif cx > w * 0.65:
            side.append("偏右")
        if cy < h * 0.35:
            side.append("偏上")
        elif cy > h * 0.65:
            side.append("偏下")
        if side:
            issues.append(f"主体重心{'/'.join(side)}，可移至三分点附近")
        else:
            issues.append("主体偏中心，可尝试三分构图")
    return score, issues


def get_thirds_geometry(w: int, h: int) -> dict:
    """三分法交点与网格线（像素坐标）。"""
    tx = [w / 3, 2 * w / 3]
    ty = [h / 3, 2 * h / 3]
    points = [(tx[0], ty[0]), (tx[1], ty[0]), (tx[0], ty[1]), (tx[1], ty[1])]
    return {"vertical_lines": tx, "horizontal_lines": ty, "intersections": points}


def composition_overlay_info(bgr, saliency_map=None, composition_rules: list[str] | None = None) -> dict:
    """供 UI 叠加：重心、最近三分交点、建议移动方向、RoT 高亮。"""
    base = analyze_composition(bgr, saliency_map)
    h, w = bgr.shape[:2]
    cx = base["centroid_x"] * w
    cy = base["centroid_y"] * h
    geom = get_thirds_geometry(w, h)
    best_pt, best_d = geom["intersections"][0], 1e18
    for pt in geom["intersections"]:
        d = (pt[0] - cx) ** 2 + (pt[1] - cy) ** 2
        if d < best_d:
            best_d, best_pt = d, pt
    rules = composition_rules or []
    has_rot = "RoT" in rules
    rot_target = best_pt if has_rot else None
    from dip.horizon import detect_horizon_angle
    horizon_angle = detect_horizon_angle(bgr)
    move_dist = ((best_pt[0] - cx) ** 2 + (best_pt[1] - cy) ** 2) ** 0.5
    return {
        **base,
        "centroid_px": (cx, cy),
        "thirds_points": geom["intersections"],
        "nearest_third": best_pt,
        "rot_highlight": rot_target,
        "has_rot": has_rot,
        "move_dx": best_pt[0] - cx,
        "move_dy": best_pt[1] - cy,
        "move_dist_px": move_dist,
        "horizon_angle": horizon_angle,
        "width": w,
        "height": h,
    }


def analyze_composition(bgr: np.ndarray, saliency_map: Optional[np.ndarray] = None) -> dict:
    h, w = bgr.shape[:2]
    if saliency_map is not None and saliency_map.shape[:2] == (h, w):
        sal = saliency_map
    else:
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        sal = cv2.GaussianBlur(gray, (0, 0), 3).astype(np.float32)
        sal = np.abs(cv2.Laplacian(sal, cv2.CV_32F))

    cx, cy = _centroid_from_saliency(sal)
    score, issues = _score_thirds(cx, cy, w, h)
    nx, ny = cx / w, cy / h
    nx = max(0.0, min(1.0, nx))
    ny = max(0.0, min(1.0, ny))

    return {
        "centroid_x": nx,
        "centroid_y": ny,
        "image_w": w,
        "image_h": h,
        "score": score,
        "issues": issues,
        "level": "良好" if score >= 6.5 else ("一般" if score >= 5 else "待改进"),
    }
