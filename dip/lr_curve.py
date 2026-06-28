"""Lightroom 风格：直方图 + 点曲线 LUT（亮度 / R / G / B）。"""
from __future__ import annotations

import cv2
import numpy as np

CURVE_CHANNEL_KEYS = ("curve_points", "curve_points_l", "curve_points_r", "curve_points_g", "curve_points_b")


def compute_histogram(bgr: np.ndarray) -> dict[str, list[float]]:
    """返回归一化 RGB + 亮度直方图（256 bins）。"""
    out: dict[str, list[float]] = {}
    for key, ch in (("r", 2), ("g", 1), ("b", 0)):
        h = cv2.calcHist([bgr], [ch], None, [256], [0, 256]).flatten()
        m = float(h.max()) or 1.0
        out[key] = (h / m).tolist()
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    hl = cv2.calcHist([gray], [0], None, [256], [0, 256]).flatten()
    m = float(hl.max()) or 1.0
    out["l"] = (hl / m).tolist()
    return out


def _legacy_curve_points(params: dict) -> list[list[float]] | None:
    keys = (
        ("curve_black", 0.0),
        ("curve_shadow", 0.25),
        ("curve_midtone", 0.5),
        ("curve_highlight", 0.75),
        ("curve_white", 1.0),
    )
    active = False
    pts: list[list[float]] = []
    for key, base in keys:
        try:
            v = float(params.get(key, 0) or 0)
        except (TypeError, ValueError):
            v = 0.0
        if abs(v) > 0.5:
            active = True
        y = float(np.clip(base + v / 100.0 * 0.22, 0.0, 1.0))
        pts.append([base * 255.0, y * 255.0])
    return pts if active else None


def normalize_curve_points(raw) -> list[list[float]] | None:
    if not raw:
        return None
    pts: list[list[float]] = []
    for p in raw:
        if not isinstance(p, (list, tuple)) or len(p) < 2:
            continue
        x = float(np.clip(float(p[0]), 0.0, 255.0))
        y = float(np.clip(float(p[1]), 0.0, 255.0))
        pts.append([x, y])
    if len(pts) < 2:
        return None
    pts.sort(key=lambda t: t[0])
    pts[0][0] = 0.0
    pts[-1][0] = 255.0
    for i in range(1, len(pts)):
        pts[i][0] = max(pts[i][0], pts[i - 1][0])
        pts[i][1] = max(pts[i][1], pts[i - 1][1] + 0.5)
    pts[-1][1] = min(255.0, pts[-1][1])
    return pts


def _points_for_channel(params: dict, channel: str) -> list[list[float]] | None:
    ch = channel.lower()
    if ch == "l":
        raw = params.get("curve_points_l") or params.get("curve_points")
        pts = normalize_curve_points(raw)
        if pts:
            return pts
        return _legacy_curve_points(params)
    key = f"curve_points_{ch}"
    return normalize_curve_points(params.get(key))


def build_curve_lut_for_channel(params: dict, channel: str) -> np.ndarray | None:
    pts = _points_for_channel(params, channel)
    if not pts:
        return None
    xs = np.array([p[0] for p in pts], dtype=np.float32)
    ys = np.array([p[1] for p in pts], dtype=np.float32)
    xi = np.arange(256, dtype=np.float32)
    yi = np.interp(xi, xs, ys)
    return np.clip(yi, 0, 255).astype(np.uint8)


def build_curve_lut(params: dict) -> np.ndarray | None:
    """兼容旧接口：亮度曲线。"""
    return build_curve_lut_for_channel(params, "l")


def has_active_curves(params: dict) -> bool:
    for ch in ("l", "r", "g", "b"):
        if build_curve_lut_for_channel(params, ch) is not None:
            return True
    return False


def apply_curves(bgr: np.ndarray, params: dict) -> np.ndarray:
    """亮度(LAB L) + 红/绿/蓝(BGR) 分通道点曲线。"""
    out = bgr
    lut_l = build_curve_lut_for_channel(params, "l")
    if lut_l is not None:
        lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l = cv2.LUT(l, lut_l)
        out = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)

    for ch, idx in (("b", 0), ("g", 1), ("r", 2)):
        lut = build_curve_lut_for_channel(params, ch)
        if lut is None:
            continue
        channel = out[:, :, idx]
        out = out.copy()
        out[:, :, idx] = cv2.LUT(channel, lut)
    return out


def apply_curve_to_l(l: np.ndarray, params: dict) -> np.ndarray:
    lut = build_curve_lut_for_channel(params, "l")
    if lut is None:
        return l
    return cv2.LUT(l, lut)
