"""可组合编辑工具：VLM 输出 steps[]，执行器按序调用，无需 primary_action 枚举。"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

import cv2
import numpy as np

from dip.horizon import try_straighten
from dip.preset_lut import apply_preset
from dip.transform import crop_from_frame, format_rotate_deg, parse_rotate_deg, rotate_image
from engine.lr_catalog import DEVELOP_PARAMS, tools_prompt_block
from engine.edit_pipeline import EditOptions, SmartEditContext
from engine.instruction_edit import (
    _apply_brightness,
    _apply_clarity,
    _apply_contrast,
    _apply_saturation,
    _apply_sharpen,
    _apply_warmth,
    apply_instruction,
)


@dataclass
class ToolSpec:
    name: str
    description: str
    preview_variants: bool = False  # True → Top-K 预览（裁切/调色）


TOOL_REGISTRY: dict[str, ToolSpec] = {
    "develop": ToolSpec("develop", "Lightroom Develop 全套滑块"),
    "rotate": ToolSpec("rotate", "旋转+按原比例裁切"),
    "straighten": ToolSpec("straighten", "自动拉直地平线"),
    "crop": ToolSpec("crop", "按比例几何裁切"),
    "adjust": ToolSpec("adjust", "旧版简化调色（建议 develop）"),
    "exposure": ToolSpec("exposure", "曝光补偿 CLAHE"),
    "white_balance": ToolSpec("white_balance", "白平衡校正"),
    "clarity": ToolSpec("clarity", "通透感增强"),
    "preset": ToolSpec("preset", "风格预设。args: name"),
    "smart_crop": ToolSpec("smart_crop", "美学智能裁切 Top-K"),
    "smart_grade": ToolSpec("smart_grade", "美学智能调色 Top-K"),
    "lut3d": ToolSpec("lut3d", "3D-LUT"),
    "generative": ToolSpec("generative", "生成式改图"),
    "greedy": ToolSpec("greedy", "贪心涨分"),
    "prompt_edit": ToolSpec("prompt_edit", "自然语言兜底"),
}


TOOL_ALIASES: dict[str, str] = {
    "lightroom": "develop",
    "lr": "develop",
    "basic": "develop",
    "tone": "develop",
    "rotation": "rotate",
    "rotate_image": "rotate",
    "turn": "rotate",
    "straighten_horizon": "straighten",
    "level": "straighten",
    "horizon": "straighten",
    "geometry_crop": "crop",
    "aspect_crop": "crop",
    "grade": "smart_grade",
    "color_grade": "smart_grade",
    "generative_edit": "generative",
    "pix2pix": "generative",
    "ai_edit": "generative",
}


def _resolve_tool_name(raw: str) -> str:
    name = str(raw or "").strip().lower()
    return TOOL_ALIASES.get(name, name)


def _rotate_deg_from_args(args: dict) -> float:
    for key in ("deg", "degree", "degrees", "angle"):
        if key in args:
            return parse_rotate_deg(args.get(key))
    return parse_rotate_deg(None)


def _bool_arg(raw, default: bool = True) -> bool:
    if raw is None:
        return default
    if isinstance(raw, bool):
        return raw
    return str(raw).strip().lower() not in ("0", "false", "no", "off")


def _filter_develop_args(args: dict) -> dict:
    return {k: v for k, v in (args or {}).items() if k in DEVELOP_PARAMS}


def _normalize_develop_step(item: dict) -> dict | None:
    args = item.get("args")
    if isinstance(args, dict) and args:
        filtered = _filter_develop_args(args)
    else:
        filtered = _filter_develop_args({k: v for k, v in item.items() if k in DEVELOP_PARAMS})
    if not filtered:
        return None
    return {"tool": "develop", "args": filtered}


def _apply_adjust(bgr: np.ndarray, args: dict) -> tuple[np.ndarray, list[str]]:
    steps: list[str] = []
    out = bgr.copy()
    preset = str(args.get("preset") or "").strip()
    if preset and preset != "原图":
        out = apply_preset(out, preset)
        steps.append(f"风格：{preset}")
    if args.get("mono"):
        out = apply_preset(out, "黑白")
        steps.append("黑白")
    w = float(args.get("warmth") or 0)
    if abs(w) > 0.005:
        out = _apply_warmth(out, w)
        steps.append("色温微调")
    sat = float(args.get("saturation") or 1.0)
    if abs(sat - 1.0) > 0.01:
        out = _apply_saturation(out, sat)
        steps.append("饱和度")
    br = float(args.get("brightness") or 0)
    if abs(br) > 0.005:
        out = _apply_brightness(out, br)
        steps.append("亮度")
    ct = float(args.get("contrast") or 1.0)
    if abs(ct - 1.0) > 0.01:
        out = _apply_contrast(out, ct)
        steps.append("对比度")
    if args.get("clarity"):
        out = _apply_clarity(out)
        steps.append("通透")
    sh = float(args.get("sharpen") or 0)
    if abs(sh) > 0.05:
        out = _apply_sharpen(out, sh)
        steps.append("锐化")
    if not steps:
        steps.append("adjust 无有效参数")
    return out, steps


def execute_step(
    bgr: np.ndarray,
    tool: str,
    args: dict,
    ctx: SmartEditContext | None,
    opts: EditOptions,
) -> tuple[np.ndarray, list[str]]:
    name = _resolve_tool_name(str(tool or ""))
    args = dict(args or {})
    if name == "develop":
        from dip.lr_develop import apply_develop
        filtered = _filter_develop_args(args)
        if not filtered:
            return bgr, ["develop 无有效滑块"]
        return apply_develop(bgr, filtered)
    if name == "rotate":
        deg = _rotate_deg_from_args(args)
        if abs(deg) < 1e-6:
            return bgr, ["rotate 缺少有效 deg/angle"]
        out, msg = rotate_image(bgr, deg, crop_aspect=_bool_arg(args.get("crop_aspect"), True))
        return out, [msg]
    if name == "crop":
        frac = args.get("fraction") or args.get("scale")
        if frac is not None:
            from engine.instruction_edit import _apply_crop
            ratio = float(np.clip(float(frac), 0.25, 0.98))
            out = _apply_crop(bgr, ratio)
            return out, [f"中心裁切至边长 {int(round(ratio * 100))}%"]
        aspect = args.get("aspect") or args.get("ratio") or "original"
        if isinstance(aspect, (int, float)) and aspect <= 1.0:
            from engine.instruction_edit import _apply_crop
            ratio = float(np.clip(float(aspect), 0.25, 0.98))
            out = _apply_crop(bgr, ratio)
            return out, [f"中心裁切至边长 {int(round(ratio * 100))}%"]
        out, msg = crop_from_frame(bgr, aspect, anchor=str(args.get("anchor") or "center"))
        return out, [msg]
    if name == "straighten":
        return try_straighten(bgr, force=bool(args.get("force")))
    if name == "adjust":
        return _apply_adjust(bgr, args)
    if name == "exposure":
        from engine.edit_pipeline import _clahe_exposure
        return _clahe_exposure(bgr), ["曝光补偿 (CLAHE)"]
    if name == "white_balance":
        from dip.white_balance import analyze_white_balance, simple_white_balance
        wb = analyze_white_balance(bgr)
        corrected = simple_white_balance(bgr)
        if np.array_equal(corrected, bgr):
            return bgr, ["白平衡无需调整"]
        blend = 0.5 if wb.get("score", 10) >= 5.5 else 0.75
        out = cv2.addWeighted(corrected, blend, bgr, 1.0 - blend, 0)
        return out, ["白平衡校正"]
    if name == "clarity":
        from engine.edit_pipeline import _apply_clarity as pipe_clarity
        return pipe_clarity(bgr), ["通透感增强"]
    if name == "preset":
        p = str(args.get("name") or "原图")
        if p == "原图":
            return bgr, ["预设跳过"]
        return apply_preset(bgr, p), [f"风格：{p}"]
    if name == "smart_crop":
        from engine.edit_pipeline import _run_smart_crop
        local_ctx = ctx
        if args.get("crop_target") or args.get("pick_smallest"):
            if ctx:
                local_ctx = replace(
                    ctx,
                    crop_target_class=args.get("crop_target") or ctx.crop_target_class,
                    pick_smallest_detection=bool(args.get("pick_smallest")) or ctx.pick_smallest_detection,
                )
            else:
                local_ctx = SmartEditContext(
                    crop_target_class=args.get("crop_target"),
                    pick_smallest_detection=bool(args.get("pick_smallest")),
                )
        o = EditOptions(
            smart_crop=True,
            composition=opts.composition,
            detections=opts.detections,
        )
        steps: list[str] = []
        out = _run_smart_crop(bgr, o, local_ctx, steps)
        return out, steps or ["智能裁切"]
    if name == "smart_grade":
        from engine.edit_pipeline import _run_smart_grade
        o = EditOptions(smart_grade=True, preset=args.get("preset_hint") or opts.preset)
        steps = []
        out = _run_smart_grade(bgr, o, ctx, steps)
        return out, steps or ["智能调色"]
    if name == "lut3d":
        from engine.edit_pipeline import _run_lut3d
        out, st, _rep = _run_lut3d(bgr)
        return out, st
    if name == "generative":
        from engine.edit_pipeline import _run_generative
        instr = str(args.get("instruction") or opts.instruction or "").strip()
        o = EditOptions(use_generative=True, instruction=instr)
        out, msgs = _run_generative(bgr, o, allow=None)
        if isinstance(msgs, str):
            msgs = [msgs]
        joined = "".join(msgs)
        if instr and ("关闭" in joined or "未启用" in joined):
            return apply_instruction(bgr, instr, detections=opts.detections or None)
        return out, msgs
    if name == "greedy":
        from engine.greedy_enhance import format_greedy_step, greedy_enhance_from_diagnosis
        from engine.aesthetic_scorer import scorer_from_config
        scorer, owned = None, False
        if ctx and ctx.scorer:
            scorer = ctx.scorer
        else:
            scorer = scorer_from_config()
            owned = scorer is not None
        if scorer is None:
            return bgr, ["贪心优化：无美学模型"]
        try:
            diag = ctx.diagnosis if ctx else None
            if diag is None and (opts.composition or opts.detections):
                from engine.diagnosis import DiagnosisResult
                diag = DiagnosisResult(composition=opts.composition, detections=opts.detections)
            result = greedy_enhance_from_diagnosis(bgr, scorer, diag)
            steps = list(result.steps) + [format_greedy_step(result)]
            return result.bgr, steps
        finally:
            if owned and scorer:
                scorer.close()
    if name == "prompt_edit":
        instr = str(args.get("instruction") or "").strip()
        if not instr:
            return bgr, ["prompt_edit 缺少 instruction"]
        return apply_instruction(bgr, instr, detections=opts.detections or None)
    return bgr, [f"未知工具：{name}"]


def execute_steps(
    bgr: np.ndarray,
    steps: list[dict],
    ctx: SmartEditContext | None,
    opts: EditOptions,
) -> tuple[np.ndarray, list[str]]:
    from dip.image_io import ensure_uint8_bgr, is_blank_bgr

    out = ensure_uint8_bgr(bgr)
    all_steps: list[str] = []
    for i, step in enumerate(steps):
        tool = step.get("tool") if isinstance(step, dict) else None
        args = step.get("args") if isinstance(step, dict) else {}
        if not tool:
            continue
        prev = out
        out, msgs = execute_step(out, tool, args, ctx, opts)
        out = ensure_uint8_bgr(out)
        if is_blank_bgr(out):
            out = prev
            msgs = (msgs if isinstance(msgs, list) else [msgs]) + ["输出为空白，已回退"]
        if isinstance(msgs, str):
            msgs = [msgs]
        for m in msgs:
            all_steps.append(f"[{i + 1}:{tool}] {m}")
    if not all_steps:
        all_steps.append("无有效编辑步骤")
    return np.ascontiguousarray(out), all_steps


def steps_need_preview_variants(steps: list[dict]) -> bool:
    for s in steps:
        t = str((s or {}).get("tool") or "").lower()
        if t in ("smart_crop", "smart_grade"):
            return True
    return False


def normalize_steps(raw: list | None) -> list[dict]:
    out: list[dict] = []
    if not raw:
        return out
    for item in raw:
        if not isinstance(item, dict):
            continue
        tool = _resolve_tool_name(str(item.get("tool") or ""))
        if tool in ("develop", "lightroom", "lr"):
            step = _normalize_develop_step(item)
            if step:
                out.append(step)
            continue
        if tool not in TOOL_REGISTRY:
            continue
        args = item.get("args")
        out.append({"tool": tool, "args": dict(args) if isinstance(args, dict) else {}})
    return out


def legacy_vlm_to_steps(vlm: dict) -> list[dict]:
    """旧版 bool/primary_action 计划 → steps（兼容）。"""
    if vlm.get("steps"):
        return normalize_steps(vlm["steps"])
    steps: list[dict] = []
    if vlm.get("rotate_deg"):
        steps.append({"tool": "rotate", "args": {"deg": parse_rotate_deg(vlm["rotate_deg"])}})
        return steps
    pa = str(vlm.get("primary_action") or "").lower()
    if pa == "rotate" and vlm.get("rotate_deg"):
        steps.append({"tool": "rotate", "args": {"deg": parse_rotate_deg(vlm["rotate_deg"])}})
        return steps
    if pa == "generative" or vlm.get("use_generative"):
        steps.append({"tool": "generative", "args": {"instruction": vlm.get("explanation") or ""}})
        return steps
    if pa == "lut3d" or vlm.get("use_lut3d"):
        steps.append({"tool": "lut3d", "args": {}})
        return steps
    if pa == "greedy" or vlm.get("greedy_optimize"):
        steps.append({"tool": "greedy", "args": {}})
        return steps
    if vlm.get("straighten") or pa == "straighten":
        steps.append({"tool": "straighten", "args": {"force": bool(vlm.get("straighten_force"))}})
        return steps
    if vlm.get("smart_crop"):
        args: dict = {}
        if vlm.get("crop_target"):
            args["crop_target"] = vlm["crop_target"]
        if vlm.get("pick_smallest"):
            args["pick_smallest"] = True
        steps.append({"tool": "smart_crop", "args": args})
    if vlm.get("smart_grade"):
        steps.append({"tool": "smart_grade", "args": {"preset_hint": vlm.get("preset_hint")}})
    if not steps:
        adj: dict = {}
        if vlm.get("exposure"):
            steps.append({"tool": "exposure", "args": {}})
        if vlm.get("white_balance"):
            steps.append({"tool": "white_balance", "args": {}})
        if vlm.get("clarity"):
            steps.append({"tool": "clarity", "args": {}})
        preset = vlm.get("preset_hint")
        if preset and preset != "原图":
            adj["preset"] = preset
        if adj:
            steps.append({"tool": "adjust", "args": adj})
    return steps


def steps_to_edit_options(steps: list[dict], goal: str = "") -> EditOptions:
    """steps → EditOptions（供预览/序列化）。"""
    opts = EditOptions()
    opts.tool_steps = list(steps)
    for s in steps:
        t = s.get("tool")
        a = s.get("args") or {}
        if t == "rotate":
            opts.rotate_deg = _rotate_deg_from_args(a)
        elif t == "straighten":
            opts.straighten = True
            opts.straighten_force = bool(a.get("force"))
        elif t == "smart_crop":
            opts.smart_crop = True
            cls = a.get("crop_target")
            if cls in ("cat", "dog", "person"):
                opts.composition = opts.composition or {}
            if a.get("pick_smallest"):
                pass  # ctx via smart_hints
        elif t == "smart_grade":
            opts.smart_grade = True
        elif t == "lut3d":
            opts.use_lut3d = True
        elif t == "generative":
            opts.use_generative = True
            opts.instruction = str(a.get("instruction") or goal)
        elif t == "greedy":
            opts.greedy_optimize = True
    if steps:
        opts.primary_action = str(steps[0].get("tool") or "")
    return opts
