"""Lightroom Develop 面板：统一滑块 → 图像处理。"""
from __future__ import annotations

import cv2
import numpy as np


def _clip_u8(bgr: np.ndarray) -> np.ndarray:
    return np.clip(bgr, 0, 255).astype(np.uint8)


def _norm_lr(v, default=0.0) -> float:
    if v is None:
        return default
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def _apply_exposure(bgr: np.ndarray, ev: float) -> np.ndarray:
    if abs(ev) < 0.02:
        return bgr
    x = bgr.astype(np.float32) / 255.0
    x = x * (2.0 ** ev)
    return _clip_u8(x * 255.0)


def _apply_contrast(bgr: np.ndarray, amount: float) -> np.ndarray:
    if abs(amount) < 0.5:
        return bgr
    f = 1.0 + amount / 100.0
    x = bgr.astype(np.float32) / 255.0
    x = (x - 0.5) * f + 0.5
    return _clip_u8(x * 255.0)


def _smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / max(edge1 - edge0, 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _apply_parametric_tone(
    l: np.ndarray,
    highlights: float,
    shadows: float,
    whites: float,
    blacks: float,
) -> np.ndarray:
    """Lightroom 色调曲线四滑块：高光/阴影/白色/黑色（LAB L 通道）。"""
    if not any(abs(v) > 0.5 for v in (highlights, shadows, whites, blacks)):
        return l
    x = l.astype(np.float32) / 255.0

    # 黑色：正=抬黑位（褪色），负=压黑
    if abs(blacks) > 0.5:
        b = blacks / 100.0
        if b > 0:
            lift = b * 0.14
            x = x * (1.0 - lift) + lift
        else:
            crush = (-b) * 0.12
            x = np.clip((x - crush * 0.35) / max(1.0 - crush, 0.05), 0.0, 1.0)

    # 白色：正=更亮更白，负=收回过曝白区
    if abs(whites) > 0.5:
        w = whites / 100.0
        mask = _smoothstep(0.62, 0.98, x)
        x = x + mask * w * 0.42

    # 高光：正=提亮高光，负=压高光/找回细节
    if abs(highlights) > 0.5:
        mask = _smoothstep(0.48, 0.88, x)
        x = x + mask * (highlights / 100.0) * 0.36

    # 阴影：正=提亮阴影，负=压暗阴影
    if abs(shadows) > 0.5:
        mask = 1.0 - _smoothstep(0.06, 0.52, x)
        x = x + mask * (shadows / 100.0) * 0.36

    return np.clip(x * 255.0, 0, 255).astype(np.uint8)


def _apply_dehaze(bgr: np.ndarray, amount: float) -> np.ndarray:
    """Lightroom 去朦胧：正=去雾增透，负=加雾。"""
    if abs(amount) < 0.5:
        return bgr
    t = amount / 100.0
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    l, a, b = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]
    blur = cv2.GaussianBlur(l, (0, 0), 12.0)
    detail = l - blur
    chroma = np.sqrt((a - 128.0) ** 2 + (b - 128.0) ** 2)
    haze_w = np.clip(1.0 - chroma / 90.0, 0.12, 1.0)

    if t > 0:
        l2 = l + t * 60.0 * detail * haze_w
        l2 = l2 - t * 14.0 * np.clip(blur / 255.0 - 0.32, 0.0, 0.68) * haze_w
        sat = 1.0 + t * 0.55 * haze_w
    else:
        t = -t
        l2 = l - t * 40.0 * detail
        l2 = l2 + t * 18.0 * (1.0 - blur / 255.0) * haze_w
        sat = 1.0 - t * 0.40

    a2 = 128.0 + (a - 128.0) * sat
    b2 = 128.0 + (b - 128.0) * sat
    merged = cv2.merge([
        np.clip(l2, 0, 255).astype(np.uint8),
        np.clip(a2, 0, 255).astype(np.uint8),
        np.clip(b2, 0, 255).astype(np.uint8),
    ])
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def _apply_vignette(bgr: np.ndarray, amount: float) -> np.ndarray:
    """Lightroom 暗角：正=四角压暗，负=四角提亮（亮角）。"""
    if abs(amount) < 0.5:
        return bgr
    h, w = bgr.shape[:2]
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = (w - 1) * 0.5, (h - 1) * 0.5
    nx = (x - cx) / max(cx, 1.0)
    ny = (y - cy) / max(cy, 1.0)
    r = np.sqrt(np.clip(nx * nx + ny * ny, 0.0, 2.0)) / np.sqrt(2.0)
    falloff = np.clip(r, 0.0, 1.0) ** 1.75
    strength = amount / 100.0 * 0.72
    factor = 1.0 - falloff * strength
    factor = np.clip(factor, 0.15, 1.85)
    out = bgr.astype(np.float32) * factor[:, :, np.newaxis]
    return _clip_u8(out)


def _apply_temp_tint(bgr: np.ndarray, temp: float, tint: float) -> np.ndarray:
    if abs(temp) < 0.5 and abs(tint) < 0.5:
        return bgr
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    l, a, b = cv2.split(lab)
    # OpenCV LAB: a/b 128 中性；软压缩减少 +100 clip
    a = 128.0 + np.tanh((a - 128.0 + temp * 0.34 + tint * 0.06) / 88.0) * 88.0
    b = 128.0 + np.tanh((b - 128.0 + temp * 0.11 + tint * 0.36) / 88.0) * 88.0
    merged = cv2.merge([
        np.clip(l, 0, 255).astype(np.uint8),
        np.clip(a, 0, 255).astype(np.uint8),
        np.clip(b, 0, 255).astype(np.uint8),
    ])
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def _apply_saturation(bgr: np.ndarray, sat: float, vibrance: float, *, treatment_bw: float = 0.0) -> np.ndarray:
    if treatment_bw >= 0.5:
        return bgr
    if abs(sat) < 0.5 and abs(vibrance) < 0.5:
        return bgr
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    s = hsv[:, :, 1]
    if abs(sat) > 0.5:
        f = 1.0 + sat / 100.0
        s = np.clip(s * f, 0, 255)
    if abs(vibrance) > 0.5:
        boost = 1.0 + vibrance / 100.0
        weight = 1.0 - s / 255.0
        s = np.clip(s * (1.0 + weight * (boost - 1.0)), 0, 255)
    hsv[:, :, 1] = s
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def _apply_clarity_dehaze_texture(bgr: np.ndarray, clarity: float, dehaze: float, texture: float) -> np.ndarray:
    out = bgr
    if abs(clarity) > 0.5 or abs(texture) > 0.5:
        if abs(clarity) > 0.5:
            amt = clarity / 100.0
            blur = cv2.GaussianBlur(out, (0, 0), 2.5)
            out = cv2.addWeighted(out, 1.0 + amt * 0.45, blur, -amt * 0.45, 0)
        if abs(texture) > 0.5:
            amt = texture / 100.0
            blur = cv2.GaussianBlur(out, (0, 0), 0.8)
            out = cv2.addWeighted(out, 1.0 + amt * 0.35, blur, -amt * 0.35, 0)
    if abs(dehaze) > 0.5:
        out = _apply_dehaze(out, dehaze)
    return out


def _apply_sharpen_nr(bgr: np.ndarray, sharpen: float, nr: float) -> np.ndarray:
    out = bgr
    if abs(nr) > 0.5:
        d = int(3 + abs(nr) / 25) | 1
        out = cv2.bilateralFilter(out, d, 20 + abs(nr) * 0.3, 20 + abs(nr) * 0.3)
    if abs(sharpen) > 0.5:
        from engine.instruction_edit import _apply_sharpen
        out = _apply_sharpen(out, sharpen / 50.0)
    return out


def _apply_vignette_grain(bgr: np.ndarray, vignette: float, grain: float) -> np.ndarray:
    out = bgr
    if abs(vignette) > 0.5:
        out = _apply_vignette(out, vignette)
    if grain > 0.5:
        h, w = out.shape[:2]
        seed = int(out[: min(8, h), : min(8, w)].sum()) & 0x7FFFFFFF
        rng = np.random.default_rng(seed ^ 0xC0FFEE)
        noise = rng.standard_normal((h, w)).astype(np.float32) * (grain / 100.0) * 12.0
        x = out.astype(np.float32)
        for c in range(3):
            x[:, :, c] += noise
        out = _clip_u8(x)
    return out


def apply_develop(bgr: np.ndarray, params: dict) -> tuple[np.ndarray, list[str]]:
    """应用 Lightroom 风格参数字典；只处理非零项。"""
    from dip.lr_develop_extras import apply_extras_before_tone, apply_extras_tone, apply_extras_color, apply_extras_detail
    from dip.lr_curve import apply_curves, build_curve_lut_for_channel, has_active_curves

    out = np.ascontiguousarray(bgr)
    if out.dtype != np.uint8:
        out = _clip_u8(out.astype(np.float32))
    else:
        out = out.copy()
    steps: list[str] = []
    bw_on = _norm_lr(params.get("treatment_bw"), 0.0) >= 0.5

    ev = _norm_lr(params.get("exposure"), 0.0)
    if abs(ev) > 0.02:
        out = _apply_exposure(out, ev)
        steps.append(f"曝光 {ev:+.2f} EV")

    c = _norm_lr(params.get("contrast"), 0.0)
    if abs(c) > 0.5:
        out = _apply_contrast(out, c)
        steps.append(f"对比度 {c:+.0f}")

    out = apply_extras_before_tone(out, params)
    if bw_on:
        steps.append("黑白模式")

    temp = _norm_lr(params.get("temperature"), 0.0)
    tint = _norm_lr(params.get("tint"), 0.0)
    if abs(temp) > 0.5 or abs(tint) > 0.5:
        out = _apply_temp_tint(out, temp, tint)
        steps.append(f"白平衡 色温{temp:+.0f} 色调{tint:+.0f}")

    hi = _norm_lr(params.get("highlights"), 0.0)
    sh = _norm_lr(params.get("shadows"), 0.0)
    wh = _norm_lr(params.get("whites"), 0.0)
    bl = _norm_lr(params.get("blacks"), 0.0)
    has_curve = has_active_curves(params)
    has_tone = any(abs(v) > 0.5 for v in (hi, sh, wh, bl)) or has_curve or any(
        abs(_norm_lr(params.get(k), 0.0)) > 0.5 for k in ("lights", "darks")
    )
    if has_tone:
        lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l = apply_extras_tone(l, params)
        l = _apply_parametric_tone(l, hi, sh, wh, bl)
        out = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)
        if has_curve:
            out = apply_curves(out, params)
        parts = []
        if has_curve:
            chs = [
                label
                for label, ch in (("L", "l"), ("R", "r"), ("G", "g"), ("B", "b"))
                if build_curve_lut_for_channel(params, ch) is not None
            ]
            parts.append("点曲线" + (f"({''.join(chs)})" if chs else ""))
        if abs(hi) > 0.5:
            parts.append(f"高光{hi:+.0f}")
        if abs(sh) > 0.5:
            parts.append(f"阴影{sh:+.0f}")
        if abs(wh) > 0.5:
            parts.append(f"白色{wh:+.0f}")
        if abs(bl) > 0.5:
            parts.append(f"黑色{bl:+.0f}")
        lt = _norm_lr(params.get("lights"), 0.0)
        dk = _norm_lr(params.get("darks"), 0.0)
        if abs(lt) > 0.5:
            parts.append(f"亮调{lt:+.0f}")
        if abs(dk) > 0.5:
            parts.append(f"暗调{dk:+.0f}")
        if parts:
            steps.append(" ".join(parts))

    out = apply_extras_color(out, params)
    if not bw_on and any(abs(_norm_lr(params.get(k), 0.0)) > 0.5 for kind in ("hue", "sat", "lum") for k in (
        f"hsl_{kind}_red", f"hsl_{kind}_orange", f"hsl_{kind}_yellow", f"hsl_{kind}_green",
        f"hsl_{kind}_aqua", f"hsl_{kind}_blue", f"hsl_{kind}_purple", f"hsl_{kind}_magenta",
    )):
        steps.append("HSL 调整")
    if not bw_on and any(abs(_norm_lr(params.get(k), 0.0)) > 0.5 for k in (
        "cg_shadow_hue", "cg_shadow_sat", "cg_shadow_lum",
        "cg_mid_hue", "cg_mid_sat", "cg_mid_lum",
        "cg_high_hue", "cg_high_sat", "cg_high_lum", "cg_balance", "cg_blending",
    )):
        steps.append("颜色分级")

    sat = _norm_lr(params.get("saturation"), 0.0)
    vib = _norm_lr(params.get("vibrance"), 0.0)
    if abs(sat) > 0.5 or abs(vib) > 0.5:
        out = _apply_saturation(out, sat, vib, treatment_bw=bw_on)
        steps.append(f"色彩 饱和{sat:+.0f} 自然饱和{vib:+.0f}")

    clar = _norm_lr(params.get("clarity"), 0.0)
    deh = _norm_lr(params.get("dehaze"), 0.0)
    tex = _norm_lr(params.get("texture"), 0.0)
    if any(abs(v) > 0.5 for v in (clar, deh, tex)):
        out = _apply_clarity_dehaze_texture(out, clar, deh, tex)
        steps.append(f"细节 清晰{clar:+.0f} 去雾{deh:+.0f} 纹理{tex:+.0f}")

    sharp = _norm_lr(params.get("sharpen"), 0.0)
    nr = _norm_lr(params.get("noise_reduction"), 0.0)
    if any(abs(_norm_lr(params.get(k), 0.0)) > 0.5 for k in (
        "sharpen", "sharpen_radius", "sharpen_detail", "sharpen_masking",
        "noise_reduction", "nr_luminance_detail", "nr_luminance_contrast",
        "nr_color", "nr_color_detail", "nr_color_smoothness",
    )):
        out = apply_extras_detail(out, params)
        steps.append(f"锐化/降噪 锐{sharp:+.0f} 亮噪{nr:+.0f}")

    vig = _norm_lr(params.get("vignette"), 0.0)
    gr = max(0.0, _norm_lr(params.get("grain"), 0.0))
    if abs(vig) > 0.5 or gr > 0.5:
        out = _apply_vignette_grain(out, vig, gr)
        if abs(vig) > 0.5:
            steps.append(f"暗角 {vig:+.0f}")
        if gr > 0.5:
            steps.append(f"颗粒 {gr:.0f}")

    if not steps:
        steps.append("develop 无有效参数")
    return out, steps
