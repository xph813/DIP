"""InstructPix2Pix 中文指令 → 英文 prompt（模型 CLIP 以英文为主）。"""
from __future__ import annotations

# 常见中文 → 英文模板
_ZH_TO_EN = {
    "调暖一点，增加阳光感": "make the photo warmer and sunnier with golden tones",
    "更电影感，提高对比度": "make it cinematic with higher contrast and teal-orange grading",
    "清新日系，略微过曝": "bright airy Japanese style, slightly overexposed and soft",
    "黑白高对比艺术风": "convert to high contrast black and white artistic photo",
    "增强天空蓝色和云朵细节": "enhance blue sky and cloud details, vivid colors",
    "调暖一点": "make it warmer and sunnier",
    "调冷一点": "make it cooler with blue tones",
    "增加对比度": "increase contrast and punch",
    "降低饱和度": "reduce saturation for a muted look",
    "提高饱和度": "increase saturation for vivid colors",
    "更明亮": "make the image brighter and well exposed",
    "更暗": "make the image darker and moody",
    "电影感": "cinematic color grading with film look",
    "日系": "soft Japanese photography style, bright and clean",
    "胶片": "film photography look with grain and faded blacks",
    "黑白": "black and white high quality photo",
}


def translate_pix2pix_prompt(text: str) -> str:
    t = text.strip()
    if not t:
        return t
    if t in _ZH_TO_EN:
        return _ZH_TO_EN[t]
    # 已含大量 ASCII 则视为英文
    ascii_ratio = sum(c.isascii() and c.isalpha() for c in t) / max(len(t), 1)
    if ascii_ratio > 0.5:
        return t

    parts = []
    if any(k in t for k in ("暖", "warm")):
        parts.append("warmer golden tones")
    if any(k in t for k in ("冷", "cool", "蓝")):
        parts.append("cooler blue tones")
    if any(k in t for k in ("对比", "contrast", "电影")):
        parts.append("higher contrast cinematic look")
    if any(k in t for k in ("饱和", "鲜艳", "vivid")):
        parts.append("more vivid saturated colors")
    if any(k in t for k in ("灰", "muted", "低饱和")):
        parts.append("muted desaturated colors")
    if any(k in t for k in ("亮", "bright", "曝光")):
        parts.append("brighter exposure")
    if any(k in t for k in ("暗", "dark", " moody")):
        parts.append("darker moody tones")
    if any(k in t for k in ("锐", "sharp", "清晰")):
        parts.append("sharper details")
    if any(k in t for k in ("模糊", "soft", "柔")):
        parts.append("softer dreamy look")
    if any(k in t for k in ("黑白", "mono", "黑白")):
        parts.append("black and white")
    if any(k in t for k in ("天空", "云", "sky")):
        parts.append("enhance sky and clouds")
    if any(k in t for k in ("人像", "皮肤", "portrait")):
        parts.append("flattering portrait tones")

    if parts:
        return "make the photo " + ", ".join(parts)
    # 兜底：前缀说明，CLIP 对纯中文 token 几乎无响应
    return f"edit the photo: {t} (warmth, color, contrast adjustment)"
