"""几何变换：旋转/裁切均从原图内取像素，不镜像、不扩边、不填充假像素。"""
from __future__ import annotations

import math
import re

import cv2
import numpy as np


def parse_rotate_deg(raw) -> float:
    """解析旋转角度（度）。正=顺时针，负=逆时针。"""
    if raw is None:
        return 0.0
    if isinstance(raw, (int, float)):
        if not math.isfinite(raw):
            return 0.0
        return float(raw)
    s = str(raw).strip()
    if not s:
        return 0.0
    s = s.replace("°", "").replace("度", "").strip()
    s = re.sub(r"^(顺时针|逆时针)\s*", "", s)
    if s.startswith("逆时针"):
        s = "-" + s[3:].strip()
    elif s.startswith("顺时针"):
        s = s[3:].strip()
    try:
        v = float(s)
    except ValueError:
        return 0.0
    return v if math.isfinite(v) else 0.0


def normalize_rotate_deg(raw) -> float:
    return parse_rotate_deg(raw)


def format_rotate_deg(deg: float) -> str:
    if abs(deg - round(deg)) < 1e-4:
        return str(int(round(deg)))
    text = f"{deg:.4f}".rstrip("0").rstrip(".")
    return text or "0"


def rotate_message(deg: float) -> str:
    if abs(deg) < 1e-6:
        return "无需旋转"
    direction = "顺时针" if deg > 0 else "逆时针"
    return f"{direction}旋转 {format_rotate_deg(abs(deg))}°，从画面内裁切"


def _max_crop_same_aspect(w: int, h: int, theta_deg: float) -> tuple[int, int]:
    """旋转后可保留的最大内接矩形（保持原图宽高比）。"""
    t = math.radians(abs(theta_deg))
    c, s = math.cos(t), math.sin(t)
    bound_w = w * c + h * s
    bound_h = w * s + h * c
    ar = w / max(h, 1)
    if bound_w / max(bound_h, 1e-6) >= ar:
        ch = bound_h
        cw = ch * ar
    else:
        cw = bound_w
        ch = cw / ar
    return max(2, int(cw)), max(2, int(ch))


def _max_inscribed_rect(w: int, h: int, theta_deg: float) -> tuple[int, int]:
    """任意角度下最大内接矩形（不强制原比例，拉直小角度用）。"""
    t = math.radians(abs(theta_deg))
    c, s = math.cos(t), math.sin(t)
    cw = int(w * c + h * s)
    ch = int(w * s + h * c)
    return max(2, cw), max(2, ch)


def _warp_rotate_crop(
    bgr: np.ndarray,
    deg: float,
    out_w: int,
    out_h: int,
) -> np.ndarray:
    """逆变换采样：每个输出像素只从原图范围内取值，不镜像、不补边。"""
    from dip.image_io import ensure_uint8_bgr

    bgr = ensure_uint8_bgr(bgr)
    h, w = bgr.shape[:2]
    cx, cy = w / 2.0, h / 2.0
    m_fwd = cv2.getRotationMatrix2D((cx, cy), -deg, 1.0)
    m_fwd[0, 2] += out_w / 2.0 - cx
    m_fwd[1, 2] += out_h / 2.0 - cy
    m_inv = cv2.invertAffineTransform(m_fwd)
    yy, xx = np.mgrid[0:out_h, 0:out_w].astype(np.float32)
    ones = np.ones_like(xx)
    pts = np.stack([xx, yy, ones], axis=-1).reshape(-1, 3)
    src = pts @ m_inv.T
    sx = np.clip(src[:, 0], 0, w - 1).astype(np.float32).reshape(out_h, out_w)
    sy = np.clip(src[:, 1], 0, h - 1).astype(np.float32).reshape(out_h, out_w)
    return cv2.remap(bgr, sx, sy, interpolation=cv2.INTER_LINEAR)


def _rotate_right_angle(bgr: np.ndarray, deg: float) -> np.ndarray | None:
    if abs(deg - 90) < 1e-4:
        return cv2.rotate(bgr, cv2.ROTATE_90_CLOCKWISE)
    if abs(deg + 90) < 1e-4:
        return cv2.rotate(bgr, cv2.ROTATE_90_COUNTERCLOCKWISE)
    if abs(abs(deg) - 180) < 1e-4:
        return cv2.rotate(bgr, cv2.ROTATE_180)
    return None


def _parse_aspect(raw: str | None, w: int, h: int) -> float:
    if not raw or str(raw).strip().lower() in ("original", "原图", "keep", ""):
        return w / max(h, 1)
    s = str(raw).strip().lower().replace("：", ":")
    mapping = {
        "16:9": 16 / 9, "16x9": 16 / 9,
        "4:3": 4 / 3, "4x3": 4 / 3,
        "3:2": 3 / 2, "3x2": 3 / 2,
        "1:1": 1.0, "1x1": 1.0, "square": 1.0,
        "5:4": 5 / 4, "2:3": 2 / 3,
    }
    if s in mapping:
        return mapping[s]
    if ":" in s:
        a, b = s.split(":", 1)
        try:
            return float(a) / float(b)
        except ValueError:
            pass
    try:
        return float(s)
    except ValueError:
        return w / max(h, 1)


def crop_from_frame(
    bgr: np.ndarray,
    aspect: str | float | None = "original",
    *,
    anchor: str = "center",
) -> tuple[np.ndarray, str]:
    """从当前画面内按比例裁切（不放大、不补边）。"""
    from dip.image_io import ensure_uint8_bgr

    bgr = ensure_uint8_bgr(bgr)
    h, w = bgr.shape[:2]
    ar = _parse_aspect(str(aspect) if aspect is not None else "original", w, h)
    if ar <= 0:
        return bgr, "crop 比例无效"
    img_ar = w / h
    if img_ar >= ar:
        ch = h
        cw = min(w, max(2, int(ch * ar)))
    else:
        cw = w
        ch = min(h, max(2, int(cw / ar)))
    anchor = str(anchor or "center").lower()
    if anchor in ("top", "上"):
        x0, y0 = (w - cw) // 2, 0
    elif anchor in ("bottom", "下"):
        x0, y0 = (w - cw) // 2, h - ch
    elif anchor in ("left", "左"):
        x0, y0 = 0, (h - ch) // 2
    elif anchor in ("right", "右"):
        x0, y0 = w - cw, (h - ch) // 2
    else:
        x0, y0 = (w - cw) // 2, (h - ch) // 2
    x0 = max(0, min(x0, w - cw))
    y0 = max(0, min(y0, h - ch))
    out = bgr[y0 : y0 + ch, x0 : x0 + cw].copy()
    label = aspect if isinstance(aspect, str) else f"{ar:.2f}"
    return out, f"从画面内裁切 {label} → {cw}×{ch}"


def rotate_from_frame(
    bgr: np.ndarray,
    deg: float,
    *,
    keep_aspect: bool = True,
) -> np.ndarray:
    """旋转后从画面内裁切：只保留原图内的像素区域。"""
    from dip.image_io import ensure_uint8_bgr

    bgr = ensure_uint8_bgr(bgr)
    h, w = bgr.shape[:2]
    deg = parse_rotate_deg(deg)
    if abs(deg) < 1e-6:
        return bgr.copy()
    fast = _rotate_right_angle(bgr, deg)
    if fast is not None:
        return ensure_uint8_bgr(fast)
    if keep_aspect:
        cw, ch = _max_crop_same_aspect(w, h, deg)
    else:
        cw, ch = _max_inscribed_rect(w, h, deg)
    return ensure_uint8_bgr(_warp_rotate_crop(bgr, deg, cw, ch))


def rotate_image(
    bgr: np.ndarray,
    deg: float,
    *,
    crop_aspect: bool = True,
    keep_aspect: bool | None = None,
) -> tuple[np.ndarray, str]:
    from dip.image_io import ensure_uint8_bgr, is_blank_bgr

    bgr = ensure_uint8_bgr(bgr)
    deg = parse_rotate_deg(deg)
    if abs(deg) < 1e-6:
        return bgr.copy(), rotate_message(0.0)
    ka = crop_aspect if keep_aspect is None else keep_aspect
    out = rotate_from_frame(bgr, deg, keep_aspect=ka)
    if is_blank_bgr(out):
        return bgr.copy(), f"{rotate_message(deg)}（结果异常，已保留原图）"
    return out, rotate_message(deg)


def crop_to_aspect(bgr: np.ndarray, aspect: str | float | None = "original", **kwargs) -> tuple[np.ndarray, str]:
    return crop_from_frame(bgr, aspect, **kwargs)


def rotate_fixed(bgr: np.ndarray, deg: float, **kwargs) -> tuple[np.ndarray, str]:
    return rotate_image(bgr, deg, **kwargs)
