"""按自然语言指令做保守图像编辑（裁切 / 拉直 / 调色 / 通透），不重绘画面。"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from dip.horizon import try_straighten
from dip.preset_lut import PRESETS, apply_preset
from engine.goal_parser import _parse_crop_fraction


@dataclass
class EditPlan:
    preset: str | None = None
    warmth: float = 0.0
    saturation: float = 1.0
    brightness: float = 0.0
    contrast: float = 1.0
    clarity: bool = False
    sharpen: float = 0.0
    straighten: bool = False
    crop_ratio: float | None = None
    crop_target_class: str | None = None
    crop_pick: str | None = None
    scale: float | None = None
    mono: bool = False
    rotate_deg: float | None = None
    steps: list[str] = field(default_factory=list)


_OBJECT_ALIASES: list[tuple[tuple[str, ...], str]] = [
    (("小猫", "猫咪", "猫"), "cat"),
    (("小狗", "狗狗", "狗"), "dog"),
    (("人物", "人像", "人脸", "人"), "person"),
    (("鸟", "小鸟"), "bird"),
]


def _wants_crop(text: str) -> bool:
    t = text.strip()
    if any(k in t for k in ("裁切", "裁剪", "特写", "放大主体", "聚焦主体", "截出", "框出", "抠出", "切出")):
        return True
    return "裁" in t and any(k in t for k in ("出来", "出", "掉", "切", "成"))


import re


def _parse_percent_modifiers(t: str, plan: EditPlan) -> None:
    """解析「再暖 5%」「对比度 +10%」类微调。"""
    for m in re.finditer(r"(暖|冷|亮|暗|饱和|对比)[^\d]*([+-]?\d+)\s*%", t):
        kind, val = m.group(1), int(m.group(2)) / 100.0
        if kind == "暖":
            plan.warmth += val * 0.7
        elif kind == "冷":
            plan.warmth -= val * 0.7
        elif kind == "亮":
            plan.brightness += val * 0.8
        elif kind == "暗":
            plan.brightness -= val * 0.8
        elif kind == "饱和":
            plan.saturation *= 1.0 + val
        elif kind == "对比":
            plan.contrast = max(plan.contrast, 1.0 + val)


def parse_instruction(text: str) -> EditPlan:
    t = text.strip().lower()
    plan = EditPlan()
    if not t:
        return plan

    _parse_percent_modifiers(text.strip(), plan)

    # 整句模板 → 预设风格
    _templates = {
        "调暖一点，增加阳光感": ("preset", None, {"warmth": 0.04, "saturation": 1.08, "brightness": 0.03}),
        "更电影感，提高对比度": ("preset", "电影感", {"contrast": 1.12}),
        "清新日系，略微过曝": ("preset", "日系", {"brightness": 0.05}),
        "黑白高对比艺术风": ("preset", "黑白", {"contrast": 1.15}),
        "增强天空蓝色和云朵细节": (None, None, {"warmth": -0.02, "saturation": 1.12, "clarity": True}),
        "让画面更通透一点": (None, None, {"clarity": True, "contrast": 1.06, "saturation": 0.98}),
        "画面更通透": (None, None, {"clarity": True, "contrast": 1.06}),
    }
    raw = text.strip()
    if raw in _templates:
        kind, preset, kw = _templates[raw]
        if preset:
            plan.preset = preset
        for k, v in kw.items():
            setattr(plan, k, v)
        return plan

    if any(k in t for k in ("通透", "空气感", "清澈", "透亮", "雾感", "去雾")):
        plan.clarity = True
        plan.contrast = max(plan.contrast, 1.05)
    if any(k in t for k in ("锐", "清晰", "细节", "sharp")):
        plan.sharpen = max(plan.sharpen, 0.35)
        plan.clarity = True
    if any(k in t for k in ("暖", "阳光", "黄金", "warm")):
        plan.warmth += 0.035
    if any(k in t for k in ("冷", "cool", "蓝调")) and "冷暖" not in t:
        plan.warmth -= 0.025
    if any(k in t for k in ("饱和", "鲜艳", "vivid", "色彩")) and "降" not in t and "低" not in t:
        plan.saturation *= 1.12
    if any(k in t for k in ("降饱和", "低饱和", "muted", "灰调")):
        plan.saturation *= 0.82
    if any(k in t for k in ("对比", "contrast", "层次", "电影")):
        plan.contrast = max(plan.contrast, 1.1)
    if any(k in t for k in ("亮", "bright", "曝光", "过曝")) and "降" not in t:
        plan.brightness += 0.04
    if any(k in t for k in ("暗", "dark", "压暗", " moody")):
        plan.brightness -= 0.05
        plan.contrast = max(plan.contrast, 1.05)
    if any(k in t for k in ("柔", "soft", "朦胧")):
        plan.sharpen = -0.2
    if any(k in t for k in ("黑白", "mono", "单色")):
        plan.mono = True
    if any(k in t for k in ("日系", "japanese")):
        plan.preset = "日系"
    elif any(k in t for k in ("胶片", "film")):
        plan.preset = "胶片"
    elif "电影" in t:
        plan.preset = "电影感"
    elif any(k in t for k in ("清新", "fresh")):
        plan.preset = "清新"
    m_rot = re.search(r"(顺时针|逆时针)?\s*旋转\s*([+-]?\d+(?:\.\d+)?)\s*度?", text)
    if m_rot:
        from dip.transform import parse_rotate_deg
        deg = parse_rotate_deg(m_rot.group(2))
        if m_rot.group(1) == "逆时针" or ("逆时针" in text and "顺时针" not in text):
            deg = -abs(deg)
        plan.rotate_deg = deg
    elif "旋转" in text:
        if "顺时针" in text and "90" in text:
            plan.rotate_deg = 90.0
        elif "逆时针" in text and "90" in text:
            plan.rotate_deg = -90.0
        elif "180" in text:
            plan.rotate_deg = 180.0
    if any(k in t for k in ("拉直", "矫正", "水平", "歪", "倾斜")):
        plan.straighten = True
    if _wants_crop(text):
        frac = _parse_crop_fraction(text)
        plan.crop_ratio = frac if frac is not None else (0.88 if "特写" in t else 0.92)
        for keywords, cls in _OBJECT_ALIASES:
            if any(k in text for k in keywords):
                plan.crop_target_class = cls
                break
        if any(k in text for k in ("最后面", "后面", "远处", "背景", "最小", "后排")):
            plan.crop_pick = "smallest"
        elif any(k in text for k in ("最前面", "前面", "最近", "最大", "前排")):
            plan.crop_pick = "largest"
    if any(k in t for k in ("裁切", "裁剪", "特写", "放大主体", "构图 tighter", "聚焦主体")):
        plan.crop_ratio = plan.crop_ratio or (0.88 if "特写" in t else 0.92)
    if any(k in t for k in ("大师调色", "专业调色", "调色大师", "电影感调色", "色调大师")):
        plan.preset = plan.preset or "电影感"
        plan.clarity = True
        plan.contrast = max(plan.contrast, 1.12)
        plan.saturation = max(plan.saturation, 1.06)
    if any(k in t for k in ("微调暖调", "暖调")):
        plan.warmth += 0.03
    if "饱和提升" in t or "饱和微调" in t:
        plan.saturation = max(plan.saturation, 1.08)
    if "对比强化" in t or "强化层次" in t:
        plan.contrast = max(plan.contrast, 1.1)
    m = re.search(r"(左|右|上|下)侧?\s*(\d+)\s*%", text)
    if m and any(k in t for k in ("裁", "去", "掉", "去掉")):
        plan.crop_ratio = 0.90
        # 方向性裁切在 apply 阶段按中心近似；完整版可扩展
    if "尺寸减半" in t or "一半大小" in t or "缩小一半" in t or re.search(r"1/2|1／2|二分之一|原图大小的一半", text):
        plan.scale = 0.5
        plan.crop_ratio = plan.crop_ratio or 0.5
    elif any(k in t for k in ("缩小", "缩小到", "scale down")):
        plan.scale = 0.5 if "一半" in t or "50%" in t or "0.5" in t else 0.75
    elif any(k in t for k in ("放大", "放大到", "scale up", "两倍", "2倍")):
        plan.scale = 2.0 if "两倍" in t or "2倍" in t or "200%" in t else 1.5

    return plan


def _apply_warmth(img: np.ndarray, amount: float) -> np.ndarray:
    out = img.astype(np.float32) / 255.0
    out[:, :, 2] = np.clip(out[:, :, 2] + amount, 0, 1)
    out[:, :, 0] = np.clip(out[:, :, 0] - amount * 0.45, 0, 1)
    return (out * 255).astype(np.uint8)


def _apply_saturation(bgr: np.ndarray, factor: float) -> np.ndarray:
    if abs(factor - 1.0) < 0.01:
        return bgr
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * factor, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def _apply_brightness(bgr: np.ndarray, delta: float) -> np.ndarray:
    if abs(delta) < 0.005:
        return bgr
    img = bgr.astype(np.float32) / 255.0
    return (np.clip(img + delta, 0, 1) * 255).astype(np.uint8)


def _apply_contrast(bgr: np.ndarray, factor: float) -> np.ndarray:
    if abs(factor - 1.0) < 0.01:
        return bgr
    img = bgr.astype(np.float32)
    mean = img.mean()
    return np.clip(mean + factor * (img - mean), 0, 255).astype(np.uint8)


def _apply_clarity(bgr: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=1.6, tileGridSize=(8, 8))
    l = clahe.apply(l)
    out = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)
    blur = cv2.GaussianBlur(out, (0, 0), 1.0)
    return cv2.addWeighted(out, 1.2, blur, -0.2, 0)


def _apply_sharpen(bgr: np.ndarray, amount: float) -> np.ndarray:
    if abs(amount) < 0.05:
        return bgr
    blur = cv2.GaussianBlur(bgr, (0, 0), 1.2)
    if amount > 0:
        return cv2.addWeighted(bgr, 1.0 + amount, blur, -amount, 0)
    return cv2.addWeighted(bgr, 1.0 + amount, blur, -amount, 0)


def _apply_crop(bgr: np.ndarray, ratio: float) -> np.ndarray:
    ratio = float(np.clip(ratio, 0.5, 0.98))
    h, w = bgr.shape[:2]
    nh, nw = int(h * ratio), int(w * ratio)
    y0, x0 = (h - nh) // 2, (w - nw) // 2
    return bgr[y0 : y0 + nh, x0 : x0 + nw].copy()


def _bbox_area(det: dict) -> float:
    x1, y1, x2, y2 = det["bbox"]
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def _pick_detection(detections: list[dict], cls: str, pick: str | None) -> dict | None:
    matching = [d for d in detections if d.get("class") == cls]
    if not matching:
        return None
    if pick == "smallest":
        return min(matching, key=_bbox_area)
    if pick == "largest":
        return max(matching, key=_bbox_area)
    return matching[0]


def _apply_bbox_crop(bgr: np.ndarray, bbox: list[float], pad: float = 0.12) -> np.ndarray:
    h, w = bgr.shape[:2]
    x1, y1, x2, y2 = bbox
    bw, bh = x2 - x1, y2 - y1
    x1 = max(0, int(x1 - bw * pad))
    y1 = max(0, int(y1 - bh * pad))
    x2 = min(w, int(x2 + bw * pad))
    y2 = min(h, int(y2 + bh * pad))
    if x2 <= x1 + 8 or y2 <= y1 + 8:
        return bgr
    return bgr[y1:y2, x1:x2].copy()


def _apply_scale(bgr: np.ndarray, factor: float) -> np.ndarray:
    factor = float(np.clip(factor, 0.1, 4.0))
    h, w = bgr.shape[:2]
    nh, nw = max(1, int(h * factor)), max(1, int(w * factor))
    return cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA if factor < 1 else cv2.INTER_LANCZOS4)


def apply_instruction(
    bgr: np.ndarray,
    instruction: str,
    detections: list[dict] | None = None,
    *,
    skip_crop: bool = False,
    skip_preset: bool = False,
) -> tuple[np.ndarray, list[str]]:
    plan = parse_instruction(instruction)
    if skip_crop:
        plan.crop_ratio = None
        plan.crop_target_class = None
        plan.crop_pick = None
    if skip_preset:
        plan.preset = None
    steps: list[str] = []
    out = bgr.copy()
    cropped = False

    crop_first = True
    m_crop = re.search(r"裁[切裁剪]?|裁剪", instruction)
    m_str = re.search(r"拉直|摆正", instruction)
    if m_crop and m_str and m_str.start() < m_crop.start():
        crop_first = False

    def _do_straighten() -> None:
        nonlocal out
        if plan.straighten:
            out, msg = try_straighten(out, force=False)
            steps.append(msg)

    def _do_crop() -> None:
        nonlocal out, cropped
        if plan.crop_target_class and detections:
            det = _pick_detection(detections, plan.crop_target_class, plan.crop_pick)
            if det is not None:
                out = _apply_bbox_crop(out, det["bbox"])
                label = det.get("label_zh") or plan.crop_target_class
                hint = {"smallest": "（选最远/最小）", "largest": "（选最近/最大）"}.get(plan.crop_pick or "", "")
                steps.append(f"按检测框裁切：{label}{hint}")
                cropped = True
            else:
                steps.append(
                    f"未检测到「{plan.crop_target_class}」，无法按主体裁切"
                    "（请确认分析时已开启 RT-DETR 且图中有该物体）"
                )
        if plan.crop_ratio is not None and not cropped:
            out = _apply_crop(out, plan.crop_ratio)
            steps.append(f"中心裁切 ({int(plan.crop_ratio * 100)}%)")

    if plan.rotate_deg is not None:
        from dip.transform import rotate_image
        out, msg = rotate_image(out, plan.rotate_deg)
        steps.append(msg)
    elif crop_first:
        _do_crop()
        _do_straighten()
    else:
        _do_straighten()
        _do_crop()

    if plan.scale is not None:
        out = _apply_scale(out, plan.scale)
        steps.append(f"缩放至 {int(plan.scale * 100)}%")

    if plan.preset and plan.preset in PRESETS:
        out = apply_preset(out, plan.preset)
        steps.append(f"风格预设：{plan.preset}")

    if plan.mono and not plan.preset:
        out = apply_preset(out, "黑白")
        steps.append("转为黑白")

    if abs(plan.warmth) > 0.005:
        out = _apply_warmth(out, plan.warmth)
        steps.append("色温微调")

    if abs(plan.saturation - 1.0) > 0.01:
        out = _apply_saturation(out, plan.saturation)
        steps.append("饱和度调整")

    if abs(plan.brightness) > 0.005:
        out = _apply_brightness(out, plan.brightness)
        steps.append("亮度调整")

    if abs(plan.contrast - 1.0) > 0.01:
        out = _apply_contrast(out, plan.contrast)
        steps.append("对比度调整")

    if plan.clarity:
        out = _apply_clarity(out)
        steps.append("通透感（局部对比 + 轻锐化）")

    if abs(plan.sharpen) > 0.05:
        out = _apply_sharpen(out, plan.sharpen)
        steps.append("锐度调整")

    if not steps:
        steps.append("未识别到具体指令，已保持原图（可试：更通透 / 调暖一点 / 电影感）")

    return out, steps
