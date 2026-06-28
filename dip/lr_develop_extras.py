"""Lightroom Develop 扩展：点曲线、HSL、颜色分级、黑白混合、高级锐化/降噪。"""
from __future__ import annotations

import cv2
import numpy as np

from dip.lr_develop import _clip_u8, _norm_lr, _smoothstep

HSL_COLORS: list[tuple[str, list[tuple[int, int]]]] = [
    ("red", [(0, 8), (172, 179)]),
    ("orange", [(8, 25)]),
    ("yellow", [(25, 35)]),
    ("green", [(35, 85)]),
    ("aqua", [(85, 100)]),
    ("blue", [(100, 130)]),
    ("purple", [(130, 145)]),
    ("magenta", [(145, 172)]),
]

_LEGACY_CURVE_KEYS = (
    ("curve_black", 0.0),
    ("curve_shadow", 0.25),
    ("curve_midtone", 0.5),
    ("curve_highlight", 0.75),
    ("curve_white", 1.0),
)


def _hue_mask(h: np.ndarray, ranges: list[tuple[int, int]]) -> np.ndarray:
    m = np.zeros(h.shape, dtype=np.float32)
    for lo, hi in ranges:
        if lo <= hi:
            core = ((h >= lo) & (h <= hi)).astype(np.float32)
        else:
            core = ((h >= lo) | (h <= hi)).astype(np.float32)
        m = np.maximum(m, core)
    if m.max() > 0:
        m = cv2.GaussianBlur(m, (0, 0), 2.5)
    return np.clip(m, 0.0, 1.0)


def _apply_lights_darks(l: np.ndarray, lights: float, darks: float) -> np.ndarray:
    if abs(lights) < 0.5 and abs(darks) < 0.5:
        return l
    x = l.astype(np.float32) / 255.0
    if abs(lights) > 0.5:
        mask = _smoothstep(0.52, 0.80, x)
        x = x + mask * (lights / 100.0) * 0.32
    if abs(darks) > 0.5:
        mask = 1.0 - _smoothstep(0.20, 0.48, x)
        x = x + mask * (darks / 100.0) * 0.32
    return np.clip(x * 255.0, 0, 255).astype(np.uint8)


def _build_point_curve_lut(params: dict) -> np.ndarray | None:
    from dip.lr_curve import build_curve_lut
    return build_curve_lut(params)


def _apply_point_curve(l: np.ndarray, params: dict) -> np.ndarray:
    from dip.lr_curve import apply_curve_to_l
    return apply_curve_to_l(l, params)


def _apply_hsl(bgr: np.ndarray, params: dict) -> np.ndarray:
    if _norm_lr(params.get("treatment_bw"), 0.0) >= 0.5:
        return bgr
    active = any(
        abs(_norm_lr(params.get(f"hsl_{kind}_{name}"), 0.0)) > 0.5
        for kind in ("hue", "sat", "lum")
        for name, _ in HSL_COLORS
    )
    if not active:
        return bgr
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    for name, ranges in HSL_COLORS:
        mask = _hue_mask(h, ranges)
        if mask.max() < 0.01:
            continue
        dh = _norm_lr(params.get(f"hsl_hue_{name}"), 0.0)
        ds = _norm_lr(params.get(f"hsl_sat_{name}"), 0.0)
        dl = _norm_lr(params.get(f"hsl_lum_{name}"), 0.0)
        if abs(dh) > 0.5:
            h = h + mask * (dh / 100.0) * 18.0
        if abs(ds) > 0.5:
            s = s + mask * (ds / 100.0) * 80.0
        if abs(dl) > 0.5:
            v = v + mask * (dl / 100.0) * 55.0
    hsv[:, :, 0] = np.mod(h, 180.0)
    hsv[:, :, 1] = np.clip(s, 0, 255)
    hsv[:, :, 2] = np.clip(v, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def _apply_color_grading(bgr: np.ndarray, params: dict) -> np.ndarray:
    keys = (
        "cg_shadow_hue", "cg_shadow_sat", "cg_shadow_lum",
        "cg_mid_hue", "cg_mid_sat", "cg_mid_lum",
        "cg_high_hue", "cg_high_sat", "cg_high_lum",
        "cg_balance", "cg_blending",
    )
    if not any(abs(_norm_lr(params.get(k), 0.0)) > 0.5 for k in keys):
        return bgr
    if _norm_lr(params.get("treatment_bw"), 0.0) >= 0.5:
        return bgr
    bal = _norm_lr(params.get("cg_balance"), 0.0) / 100.0 * 0.12
    blend = max(0.18, 0.35 + _norm_lr(params.get("cg_blending"), 50.0) / 100.0 * 0.45)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    l, a, b = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]
    x = l / 255.0
    sh = 1.0 - _smoothstep(0.10 + bal, 0.42 + bal, x)
    hi = _smoothstep(0.58 - bal, 0.92 - bal, x)
    mid = np.clip(1.0 - sh - hi, 0.0, 1.0)
    sh = np.power(sh, blend)
    hi = np.power(hi, blend)
    mid = np.power(mid, blend)

    def _tint_plane(ch_a, ch_b, hue_v, sat_v, lum_v, weight):
        if abs(hue_v) < 0.5 and abs(sat_v) < 0.5 and abs(lum_v) < 0.5:
            return ch_a, ch_b
        angle = hue_v / 100.0 * np.pi
        amp = sat_v / 100.0 * 28.0
        da = np.cos(angle) * amp * weight
        db = np.sin(angle) * amp * weight
        return ch_a + da, ch_b + db

    regions = (
        ("cg_shadow", sh),
        ("cg_mid", mid),
        ("cg_high", hi),
    )
    for prefix, weight in regions:
        hue = _norm_lr(params.get(f"{prefix}_hue"), 0.0)
        sat = _norm_lr(params.get(f"{prefix}_sat"), 0.0)
        lum = _norm_lr(params.get(f"{prefix}_lum"), 0.0)
        a, b = _tint_plane(a, b, hue, sat, 0.0, weight)
        if abs(lum) > 0.5:
            l = l + weight * (lum / 100.0) * 35.0

    merged = cv2.merge([
        np.clip(l, 0, 255).astype(np.uint8),
        np.clip(a, 0, 255).astype(np.uint8),
        np.clip(b, 0, 255).astype(np.uint8),
    ])
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def _apply_bw_mix(bgr: np.ndarray, params: dict) -> np.ndarray:
    if _norm_lr(params.get("treatment_bw"), 0.0) < 0.5:
        return bgr
    active_bw = any(abs(_norm_lr(params.get(f"bw_{name}"), 0.0)) > 0.5 for name, _ in HSL_COLORS)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    if not active_bw:
        return cv2.cvtColor(gray.astype(np.uint8), cv2.COLOR_GRAY2BGR)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    h = hsv[:, :, 0]
    out = gray.copy()
    for name, ranges in HSL_COLORS:
        v = _norm_lr(params.get(f"bw_{name}"), 0.0)
        if abs(v) < 0.5:
            continue
        mask = _hue_mask(h, ranges)
        out = out + mask * (v / 100.0) * 45.0
    out_u8 = np.clip(out, 0, 255).astype(np.uint8)
    return cv2.cvtColor(out_u8, cv2.COLOR_GRAY2BGR)


def _apply_sharpen_advanced(bgr: np.ndarray, params: dict) -> np.ndarray:
    amount = _norm_lr(params.get("sharpen"), 0.0)
    radius = _norm_lr(params.get("sharpen_radius"), 0.0)
    detail = _norm_lr(params.get("sharpen_detail"), 0.0)
    masking = _norm_lr(params.get("sharpen_masking"), 0.0)
    if abs(amount) < 0.5:
        return bgr
    sigma = 0.6 + max(radius, 0.0) / 100.0 * 2.8
    blur = cv2.GaussianBlur(bgr, (0, 0), sigma)
    high = bgr.astype(np.float32) - blur.astype(np.float32)
    detail_w = 0.55 + max(detail, 0.0) / 100.0 * 0.65
    mask_thresh = 4.0 + max(masking, 0.0) / 100.0 * 24.0
    edge = np.max(np.abs(high), axis=2)
    edge_mask = np.clip((edge - mask_thresh) / 20.0, 0.0, 1.0)
    amt = amount / 100.0 * detail_w
    out = bgr.astype(np.float32) + high * (amt * 0.85) * edge_mask[:, :, np.newaxis]
    return _clip_u8(out)


def _apply_nr_advanced(bgr: np.ndarray, params: dict) -> np.ndarray:
    lum_amt = _norm_lr(params.get("noise_reduction"), 0.0)
    lum_detail = _norm_lr(params.get("nr_luminance_detail"), 0.0)
    lum_contrast = _norm_lr(params.get("nr_luminance_contrast"), 0.0)
    col_amt = _norm_lr(params.get("nr_color"), 0.0)
    col_detail = _norm_lr(params.get("nr_color_detail"), 0.0)
    col_smooth = _norm_lr(params.get("nr_color_smoothness"), 0.0)
    if all(abs(v) < 0.5 for v in (lum_amt, col_amt)):
        return bgr
    out = bgr.astype(np.float32)
    if abs(lum_amt) > 0.5:
        d = int(3 + abs(lum_amt) / 22) | 1
        sigma_c = 18 + abs(lum_amt) * 0.35 + max(lum_contrast, 0) * 0.15
        sigma_s = 18 + abs(lum_amt) * 0.35 + max(lum_detail, 0) * 0.12
        out = cv2.bilateralFilter(out.astype(np.uint8), d, sigma_c, sigma_s).astype(np.float32)
    if abs(col_amt) > 0.5:
        lab = cv2.cvtColor(out.astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32)
        l, a, b = cv2.split(lab)
        ds = int(3 + abs(col_amt) / 28) | 1
        sc = 12 + abs(col_amt) * 0.25 + max(col_detail, 0) * 0.1
        ss = 12 + abs(col_amt) * 0.25 + max(col_smooth, 0) * 0.15
        a = cv2.bilateralFilter(a.astype(np.uint8), ds, sc, ss).astype(np.float32)
        b = cv2.bilateralFilter(b.astype(np.uint8), ds, sc, ss).astype(np.float32)
        out = cv2.cvtColor(cv2.merge([
            np.clip(l, 0, 255).astype(np.uint8),
            np.clip(a, 0, 255).astype(np.uint8),
            np.clip(b, 0, 255).astype(np.uint8),
        ]), cv2.COLOR_LAB2BGR).astype(np.float32)
    return _clip_u8(out)


def apply_extras_before_tone(bgr: np.ndarray, params: dict) -> np.ndarray:
    out = _apply_bw_mix(bgr, params)
    return out


def apply_extras_tone(l: np.ndarray, params: dict) -> np.ndarray:
    lights = _norm_lr(params.get("lights"), 0.0)
    darks = _norm_lr(params.get("darks"), 0.0)
    return _apply_lights_darks(l, lights, darks)


def apply_extras_color(bgr: np.ndarray, params: dict) -> np.ndarray:
    out = _apply_hsl(bgr, params)
    out = _apply_color_grading(out, params)
    return out


def apply_extras_detail(bgr: np.ndarray, params: dict) -> np.ndarray:
    out = _apply_sharpen_advanced(bgr, params)
    out = _apply_nr_advanced(out, params)
    return out
