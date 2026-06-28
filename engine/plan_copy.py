"""Coach 计划文案：优先展示 VLM 的自然语言解释。"""
from __future__ import annotations

from engine.edit_pipeline import EditOptions

_OBJECT_ZH = {"cat": "猫", "dog": "狗", "person": "人"}


def _describe_tool_steps(steps: list) -> str:
    parts: list[str] = []
    for s in steps or []:
        if not isinstance(s, dict):
            continue
        t = str(s.get("tool") or "")
        a = s.get("args") or {}
        if t == "crop":
            frac = a.get("fraction") or a.get("scale")
            if frac is not None:
                f = float(frac)
                parts.append(f"中心裁切至边长 {int(round(f * 100))}%")
            else:
                parts.append(f"裁切 {a.get('aspect', 'original')}")
        elif t == "straighten":
            parts.append("拉直地平线")
        elif t == "rotate":
            from dip.transform import format_rotate_deg, parse_rotate_deg
            deg = parse_rotate_deg(a.get("deg") or a.get("angle"))
            sign = "顺时针" if deg >= 0 else "逆时针"
            parts.append(f"{sign}旋转 {format_rotate_deg(abs(deg))}°")
        elif t == "smart_crop":
            cls = a.get("crop_target")
            parts.append(f"智能裁切·{_OBJECT_ZH.get(cls, cls or '构图')}")
        elif t == "smart_grade":
            parts.append("智能调色")
        elif t == "develop":
            parts.append("Develop 调色")
        elif t in ("prompt_edit", "generative"):
            instr = str(a.get("instruction") or "").strip()
            if instr:
                parts.append(f"按描述：{instr[:48]}")
    if not parts:
        return ""
    if len(parts) == 1:
        return parts[0] + "。"
    return "先" + "，再".join(parts) + "。"


def format_plan_copy(
    opts: EditOptions,
    *,
    planner_source: str = "vlm",
    smart_hints: dict | None = None,
    vlm_explanation: str | None = None,
    reference_path: str = "",
    fallback_bullets: list[str] | None = None,
    validation_notes: list[str] | None = None,
) -> list[str]:
    hints = smart_hints or {}
    expl = (vlm_explanation or "").strip()

    if planner_source == "vlm" and expl:
        lines = [expl]
    elif fallback_bullets:
        cleaned = [b for b in fallback_bullets if not b.startswith("模型未返回")]
        lines = cleaned[:2] if cleaned else [_compose_from_opts(opts, hints, reference_path)]
    else:
        lines = [_compose_from_opts(opts, hints, reference_path)]

    steps = getattr(opts, "tool_steps", None) or hints.get("tool_steps") or []
    step_desc = _describe_tool_steps(steps)
    if step_desc and (not lines or lines[0] == "按诊断结果生成保守改图方案。"):
        lines = [step_desc]

    tail = _preview_hint(opts, reference_path)
    if tail and not any(tail in ln for ln in lines):
        lines.append(tail)

    for note in validation_notes or []:
        if note not in lines:
            lines.append(note)
    return lines


def _compose_from_opts(opts: EditOptions, hints: dict, reference_path: str) -> str:
    parts: list[str] = []
    if getattr(opts, "rotate_deg", 0):
        from dip.transform import format_rotate_deg
        d = float(opts.rotate_deg)
        sign = "顺时针 " if d > 0 else "逆时针 "
        parts.append(f"整幅旋转{sign}{format_rotate_deg(abs(d))}°")
    elif opts.straighten:
        parts.append("先把画面摆正")
    if opts.smart_crop:
        cls = hints.get("crop_target_class")
        if cls in _OBJECT_ZH:
            parts.append(f"裁出{_OBJECT_ZH[cls]}特写")
        else:
            parts.append("优化构图裁切")
    if opts.smart_grade:
        if reference_path:
            parts.append("参考相似照片的色调做几种方案")
        else:
            parts.append("试几种色调")
    if opts.greedy_optimize:
        parts.append("逐步微调，涨分才保留")
    if opts.clarity and not opts.smart_grade:
        parts.append("让画面更通透")
    if opts.exposure:
        parts.append("调整曝光")
    if not parts:
        return "按诊断结果生成保守改图方案。"
    if len(parts) == 1:
        return parts[0] + "。"
    return "，".join(parts[:-1]) + "，" + parts[-1] + "。"


def _preview_hint(opts: EditOptions, reference_path: str) -> str:
    steps = getattr(opts, "tool_steps", None) or []
    if steps:
        tools = [str(s.get("tool") or "") for s in steps]
        if "rotate" in tools:
            return "下面是旋转预览，确认后点应用。"
        if "straighten" in tools and "crop" in tools:
            return "下面是裁切+拉直预览，确认后点应用。"
        if "straighten" in tools:
            return "下面是拉直预览，确认后点应用。"
        if "crop" in tools:
            return "下面是裁切预览，确认后点应用。"
        if "smart_crop" in tools and "smart_grade" in tools:
            return "下面会给你几张不同方案，点一张应用。"
        if "smart_crop" in tools:
            return "下面有几张裁切预览，点一张应用。"
        if "smart_grade" in tools:
            ref = "（含参考图色调）" if reference_path else ""
            return f"下面有几张调色预览{ref}，点一张应用。"
    from engine.plan_execute import resolve_primary
    mode = resolve_primary(opts)
    if mode == "rotate":
        return "下面是旋转预览，确认后点应用。"
    if mode == "straighten":
        return "下面是拉直预览，确认后点应用。"
    if mode == "composite":
        return "下面会给你几张不同方案，点一张应用。"
    if mode == "smart_crop":
        return "下面有几张裁切预览，点一张应用。"
    if mode == "smart_grade":
        ref = "（含参考图色调）" if reference_path else ""
        return f"下面有几张调色预览{ref}，点一张应用。"
    return ""


def format_vlm_plan_detail(vlm: dict | None) -> str:
    if not vlm:
        return ""
    steps = vlm.get("steps") or []
    if steps:
        parts: list[str] = []
        for s in steps:
            if not isinstance(s, dict):
                continue
            t = str(s.get("tool") or "")
            a = s.get("args") or {}
            if t == "rotate":
                deg = float((a.get("deg") if isinstance(a, dict) else 0) or 0)
                from dip.transform import format_rotate_deg
                sign = "顺" if deg >= 0 else "逆"
                parts.append(f"旋转{sign}{format_rotate_deg(abs(deg))}°")
            elif t == "develop" or t in ("lightroom", "lr"):
                keys = [k for k in (a or {}) if k in ("exposure", "contrast", "highlights", "shadows", "temperature")]
                parts.append("Develop·" + "+".join(keys[:4]) if keys else "Develop")
            elif t == "crop":
                parts.append(f"裁切·{a.get('aspect', 'original')}")
            elif t == "adjust" and a.get("preset"):
                parts.append(f"风格·{a['preset']}")
            elif t == "smart_crop":
                tgt = a.get("crop_target")
                parts.append(f"裁切·{tgt}" if tgt else "智能裁切")
            elif t == "generative" or t == "prompt_edit":
                parts.append("AI改图")
            else:
                parts.append(t or "?")
        if parts:
            return " → ".join(parts)
    labels = {
        "smart_crop": "智能裁切", "smart_grade": "智能调色", "straighten": "拉直",
        "clarity": "通透", "exposure": "曝光",
    }
    parts = [labels[k] for k in labels if vlm.get(k) is True]
    lines: list[str] = []
    if vlm.get("rotate_deg"):
        from dip.transform import format_rotate_deg, parse_rotate_deg
        rd = parse_rotate_deg(vlm["rotate_deg"])
        sign = "顺时针" if rd >= 0 else "逆时针"
        lines.append(f"旋转：{sign}{format_rotate_deg(abs(rd))}°")
    if parts:
        lines.append("开启：" + "、".join(parts))
    expl = str(vlm.get("explanation") or "").strip()
    if expl and not lines:
        return expl[:80]
    return "\n".join(lines)
