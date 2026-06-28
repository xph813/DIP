"""改前/改后 → 完整 Lightroom Develop 等效报告。"""
from __future__ import annotations

import cv2
import numpy as np

# HSL 色彩分区（OpenCV H: 0–179）
_HSL_BANDS: list[tuple[str, int, int]] = [
    ("红", 0, 10),
    ("红", 170, 179),
    ("橙", 10, 25),
    ("黄", 25, 35),
    ("绿", 35, 85),
    ("青", 85, 100),
    ("蓝", 100, 130),
    ("紫", 130, 170),
]


def _py_scalar(val) -> float:
    if isinstance(val, (np.floating, np.integer)):
        return float(val)
    return float(val)


def _json_safe(obj):
    """FastAPI JSON 序列化：numpy 标量 → Python float。"""
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (np.floating, np.integer)):
        return float(obj)
    if isinstance(obj, float):
        return float(obj)
    if isinstance(obj, int):
        return int(obj)
    if isinstance(obj, str):
        return obj
    return obj


def _align(before: np.ndarray, after: np.ndarray) -> np.ndarray:
    if before.shape != after.shape:
        return cv2.resize(after, (before.shape[1], before.shape[0]), interpolation=cv2.INTER_AREA)
    return after


def _lab(bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    l, a, b = cv2.split(lab)
    return l, a - 128.0, b - 128.0


def _hsv(bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    return hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]


def _lap_var(gray: np.ndarray) -> float:
    lap = cv2.Laplacian(gray, cv2.CV_32F)
    return float(lap.var())


def fit_develop_params(before: np.ndarray, after: np.ndarray) -> dict:
    """从像素差反推等效 Develop 滑块（与 dip/lr_develop.py 量纲一致）。"""
    after = _align(before, after)
    l0, a0, b0 = _lab(before)
    l1, a1, b1 = _lab(after)
    h0, s0, v0 = _hsv(before)
    h1, s1, v1 = _hsv(after)
    g0 = cv2.cvtColor(before, cv2.COLOR_BGR2GRAY).astype(np.float32)
    g1 = cv2.cvtColor(after, cv2.COLOR_BGR2GRAY).astype(np.float32)

    dl = float(l1.mean() - l0.mean())
    exposure = round(dl / 18.0, 2)

    dstd = float(l1.std() - l0.std())
    contrast = round(np.clip(dstd * 4.5, -100, 100), 0)

    hi_m = g0 > np.percentile(g0, 85)
    sh_m = g0 < np.percentile(g0, 15)
    highlights = round(np.clip(-(g1[hi_m].mean() - g0[hi_m].mean()) * 1.8, -100, 100), 0) if hi_m.any() else 0.0
    shadows = round(np.clip((g1[sh_m].mean() - g0[sh_m].mean()) * 2.2, -100, 100), 0) if sh_m.any() else 0.0
    whites = round(np.clip((np.percentile(g1, 99) - np.percentile(g0, 99)) * 0.8, -100, 100), 0)
    blacks = round(np.clip(-(np.percentile(g1, 1) - np.percentile(g0, 1)) * 0.8, -100, 100), 0)

    da, db = float(a1.mean() - a0.mean()), float(b1.mean() - b0.mean())
    temperature = round(np.clip(da * 2.8 - db * 1.2, -100, 100), 0)
    tint = round(np.clip(db * 1.8 + da * 0.6, -100, 100), 0)

    ds = float(s1.mean() - s0.mean())
    saturation = round(np.clip(ds * 1.4, -100, 100), 0)
    low_sat = s0 < 80
    vib_boost = float(s1[low_sat].mean() - s0[low_sat].mean()) if low_sat.any() else ds * 0.6
    vibrance = round(np.clip(vib_boost * 1.6, -100, 100), 0)

    clarity = round(np.clip((_lap_var(g1) - _lap_var(g0)) * 0.015, -100, 100), 0)
    dehaze = round(np.clip((l1.std() - l0.std()) * 0.8 + dl * 0.05, -100, 100), 0)
    texture = round(clarity * 0.65, 0)

    sharp = round(np.clip((_lap_var(g1) - _lap_var(g0)) * 0.025, 0, 100), 0)
    noise = round(np.clip(-(g1.std() - g0.std()) * 0.5, 0, 100), 0) if g1.std() > g0.std() else 0.0

    hsl_raw: dict[str, dict[str, list[float]]] = {}
    for name, lo, hi in _HSL_BANDS:
        if lo <= hi:
            m = (h0 >= lo) & (h0 <= hi)
        else:
            m = (h0 >= lo) | (h0 <= hi)
        if m.sum() < 50:
            continue
        dh = float(((h1[m].mean() - h0[m].mean() + 90) % 180) - 90)
        dsv = float(s1[m].mean() - s0[m].mean())
        dvv = float(v1[m].mean() - v0[m].mean())
        bucket = hsl_raw.setdefault(name, {"hue": [], "saturation": [], "luminance": []})
        bucket["hue"].append(dh * 2)
        bucket["saturation"].append(dsv * 1.2)
        bucket["luminance"].append(dvv * 0.5)
    hsl: dict[str, dict[str, float]] = {}
    for name, ch in hsl_raw.items():
        hsl[name] = {
            "hue": round(_py_scalar(np.mean(ch["hue"])), 0),
            "saturation": round(_py_scalar(np.mean(ch["saturation"])), 0),
            "luminance": round(_py_scalar(np.mean(ch["luminance"])), 0),
        }

    return _json_safe({
        "exposure": exposure,
        "contrast": contrast,
        "highlights": highlights,
        "shadows": shadows,
        "whites": whites,
        "blacks": blacks,
        "temperature": temperature,
        "tint": tint,
        "saturation": saturation,
        "vibrance": vibrance,
        "clarity": clarity,
        "dehaze": dehaze,
        "texture": texture,
        "sharpen": sharp,
        "noise_reduction": noise,
        "vignette": 0.0,
        "grain": 0.0,
        "hsl": hsl,
    })


_CALIB_KEYS = (
    "exposure", "temperature", "tint", "saturation", "vibrance",
    "contrast", "highlights", "shadows", "whites", "blacks",
    "clarity", "dehaze", "texture", "sharpen", "noise_reduction",
    "vignette", "grain",
)
_CALIB_RANGES: dict[str, tuple[float, float]] = {
    "exposure": (-3.0, 3.0),
    "grain": (0.0, 100.0),
}


def _resize_pair(before: np.ndarray, after: np.ndarray, max_side: int = 480) -> tuple[np.ndarray, np.ndarray]:
    h, w = before.shape[:2]
    m = max(h, w)
    if m <= max_side:
        return before, after
    scale = max_side / float(m)
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    b = cv2.resize(before, (nw, nh), interpolation=cv2.INTER_AREA)
    a = cv2.resize(after, (nw, nh), interpolation=cv2.INTER_AREA)
    return b, a


def _develop_mse(before: np.ndarray, target: np.ndarray, params: dict) -> float:
    from dip.lr_develop import apply_develop

    b, t = _resize_pair(before, target)
    out, _ = apply_develop(b, params)
    d = out.astype(np.float32) - t.astype(np.float32)
    return float(np.mean(d * d))


def calibrate_develop_params(
    before: np.ndarray,
    after: np.ndarray,
    init: dict | None = None,
    *,
    passes: int = 4,
) -> dict:
    """在 fit 初值上迭代，使 apply_develop(before, params) 逼近 after。"""
    after = _align(before, after)
    init = init or fit_develop_params(before, after)
    best = {k: float(init.get(k, 0) or 0) for k in _CALIB_KEYS}
    best_loss = _develop_mse(before, after, best)

    for _ in range(max(1, passes)):
        for key in _CALIB_KEYS:
            lo, hi = _CALIB_RANGES.get(key, (-100.0, 100.0))
            step = 0.05 if key == "exposure" else 1.0
            cur = best[key]
            improved = True
            while improved:
                improved = False
                for mult in (-2, -1, 1, 2):
                    trial = best.copy()
                    trial[key] = round(
                        np.clip(cur + mult * step, lo, hi),
                        2 if key == "exposure" else 0,
                    )
                    if abs(trial[key] - cur) < 1e-6:
                        continue
                    loss = _develop_mse(before, after, trial)
                    if loss < best_loss - 0.05:
                        best, best_loss = trial, loss
                        cur = best[key]
                        improved = True
                        break

    out = dict(init)
    out.update(best)
    return _json_safe(out)


def _fmt_val(label: str, val: float, *, is_ev: bool = False) -> str:
    if is_ev:
        return f"  {label}：{val:+.2f} EV"
    if abs(val) < 0.5:
        return f"  {label}：0（未调整）"
    return f"  {label}：{val:+.0f}"


def format_develop_report(
    params: dict,
    *,
    method: str = "",
    recipe: str = "",
    reference: str = "",
) -> dict:
    """返回 {text, lines, params} 供前端 advancedLine 展示。"""
    lines: list[str] = []
    if method:
        lines.append(f"【调整方式】{method}")
    if recipe:
        lines.append(f"【选用方案】{recipe}")
    if reference:
        lines.append(f"【参考图】{reference}")
    lines.append("")

    lines.append("【基本】")
    lines.append(_fmt_val("曝光", float(params.get("exposure", 0)), is_ev=True))
    lines.append(_fmt_val("对比度", float(params.get("contrast", 0))))
    lines.append("")
    lines.append("（报告仅含基本 Develop 参数估计；点曲线/HSL/颜色分级等请用微调面板）")
    lines.append("")

    lines.append("【色调曲线区】")
    for key, label in (
        ("highlights", "高光"), ("shadows", "阴影"),
        ("whites", "白色"), ("blacks", "黑色"),
    ):
        lines.append(_fmt_val(label, float(params.get(key, 0))))
    lines.append("")

    temp = float(params.get("temperature", 0))
    tint = float(params.get("tint", 0))
    lines.append("【白平衡】")
    warm = "偏暖" if temp > 3 else ("偏冷" if temp < -3 else "中性")
    lines.append(f"  色温：{temp:+.0f}（{warm}）")
    lines.append(f"  色调：{tint:+.0f}")
    lines.append("")

    lines.append("【色彩】")
    lines.append(_fmt_val("饱和度", float(params.get("saturation", 0))))
    lines.append(_fmt_val("自然饱和", float(params.get("vibrance", 0))))
    lines.append("")

    hsl = params.get("hsl") or {}
    lines.append("【HSL / 颜色】")
    if hsl:
        for color, ch in hsl.items():
            h, s, l = ch.get("hue", 0), ch.get("saturation", 0), ch.get("luminance", 0)
            parts = []
            if abs(h) >= 1:
                parts.append(f"色相{h:+.0f}")
            if abs(s) >= 1:
                parts.append(f"饱和{s:+.0f}")
            if abs(l) >= 1:
                parts.append(f"明度{l:+.0f}")
            if parts:
                lines.append(f"  {color}：{' '.join(parts)}")
            else:
                lines.append(f"  {color}：无明显变化")
    else:
        lines.append("  各色彩通道：无明显分离变化")
    lines.append("")

    lines.append("【细节】")
    for key, label in (
        ("clarity", "清晰度"), ("dehaze", "去雾"), ("texture", "纹理"),
        ("sharpen", "锐化"), ("noise_reduction", "降噪"),
    ):
        lines.append(_fmt_val(label, float(params.get(key, 0))))
    lines.append("")

    lines.append("【效果】")
    lines.append(_fmt_val("暗角", float(params.get("vignette", 0))))
    lines.append(_fmt_val("颗粒", float(params.get("grain", 0))))

    text = "\n".join(lines)
    safe_params = _json_safe(params)
    return _json_safe({"text": text, "lines": lines, "params": safe_params})


def build_develop_report(
    before: np.ndarray,
    after: np.ndarray,
    *,
    method: str = "",
    recipe: str = "",
    reference: str = "",
    calibrate: bool = True,
) -> dict:
    init = fit_develop_params(before, after)
    params = calibrate_develop_params(before, after, init) if calibrate else init
    return format_develop_report(
        params, method=method, recipe=recipe, reference=reference,
    )


def describe_color_delta(before: np.ndarray, after: np.ndarray) -> list[str]:
    """兼容旧接口：返回摘要行。"""
    rep = build_develop_report(before, after)
    return [ln for ln in rep["lines"] if ln.startswith("  ") and "未调整" not in ln]
