"""可组合的保守编辑流水线（用户勾选后才执行）。"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from pathlib import Path

import cv2
import numpy as np

from dip.horizon import try_straighten
from dip.preset_lut import apply_preset
from dip.white_balance import analyze_white_balance, simple_white_balance
from engine.instruction_edit import apply_instruction

if TYPE_CHECKING:
    from engine.aesthetic_scorer import AestheticScorer


@dataclass
class SmartEditContext:
    """智能裁切/调色所需的 Swin 打分器与参考图。"""
    scorer: AestheticScorer | None = None
    reference_path: str = ""
    pick_smallest_detection: bool = False
    crop_target_class: str | None = None
    diagnosis: object | None = None


@dataclass
class EditOptions:
    straighten: bool = False
    straighten_force: bool = False
    exposure: bool = False
    white_balance: bool = False
    clarity: bool = False
    preset: str = "原图"
    instruction: str = ""
    detections: list = field(default_factory=list)
    composition: dict = field(default_factory=dict)
    smart_crop: bool = False
    smart_grade: bool = False
    greedy_optimize: bool = False
    use_lut3d: bool = False
    use_generative: bool = False
    reference_path: str = ""
    primary_action: str = ""  # 兼容旧 UI；新计划以 tool_steps 为准
    rotate_deg: float = 0.0
    tool_steps: list = field(default_factory=list)  # [{"tool": "...", "args": {...}}]


def suggest_from_diagnosis(diag) -> EditOptions:
    """根据诊断结果预选编辑项（不自动勾选拉直，竖构图/人像易误检）。"""
    opts = EditOptions()
    has_person = any(it.get("category") == "主体" for it in diag.items)
    for it in diag.items:
        cat, score = it.get("category", ""), float(it.get("score", 10))
        if cat == "水平" and score < 6.5 and not has_person:
            opts.straighten = True
        elif cat == "曝光" and score < 6.0:
            opts.exposure = True
        elif cat == "色彩" and score < 6.0:
            opts.white_balance = True
        elif cat == "清晰度" and score < 6.0:
            opts.clarity = True
    return opts


def _clahe_exposure(bgr: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=1.2, tileGridSize=(8, 8))
    l = clahe.apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)


def _apply_clarity(bgr: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=1.2, tileGridSize=(8, 8))
    l = clahe.apply(l)
    out = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)
    blur = cv2.GaussianBlur(out, (0, 0), 1.0)
    return cv2.addWeighted(out, 1.12, blur, -0.12, 0)


def _load_reference_bgr(path: str) -> np.ndarray | None:
    if not path:
        return None
    from dip.image_io import read_bgr
    return read_bgr(path, max_side=1600)


def _resolve_scorer(ctx: SmartEditContext | None):
    if ctx and ctx.scorer:
        return ctx.scorer, False
    from engine.aesthetic_scorer import scorer_from_config
    scorer = scorer_from_config()
    if scorer is None:
        return None, False
    return scorer, True


def _run_smart_crop(
    out: np.ndarray,
    opts: EditOptions,
    ctx: SmartEditContext | None,
    steps: list[str],
) -> np.ndarray:
    scorer, owned = _resolve_scorer(ctx)
    if scorer is None:
        steps.append("智能裁切：未找到美学模型权重，已跳过")
        return out
    try:
        from engine.smart_crop import format_crop_step, smart_crop_search
        pick_small = ctx.pick_smallest_detection if ctx else False
        target_cls = ctx.crop_target_class if ctx else None
        result = smart_crop_search(
            out,
            scorer,
            composition=opts.composition,
            detections=opts.detections,
            pick_smallest_detection=pick_small,
            target_class=target_cls,
        )
        if result is None:
            steps.append("智能裁切：未生成有效候选")
            return out
        steps.append(format_crop_step(result))
        return result.bgr
    except Exception as exc:
        steps.append(f"智能裁切失败：{exc}")
        return out
    finally:
        if owned:
            scorer.close()


def _run_smart_grade(
    out: np.ndarray,
    opts: EditOptions,
    ctx: SmartEditContext | None,
    steps: list[str],
) -> np.ndarray:
    scorer, owned = _resolve_scorer(ctx)
    if scorer is None:
        steps.append("智能调色：未找到美学模型权重，已跳过")
        return out
    ref_path = (ctx.reference_path if ctx and ctx.reference_path else "") or opts.reference_path
    ref_bgr = _load_reference_bgr(ref_path)
    include_mono = "黑白" in (opts.instruction or "") or opts.preset == "黑白"
    try:
        from engine.smart_grade import format_grade_step, smart_grade_search
        result = smart_grade_search(
            out, scorer, reference_bgr=ref_bgr, include_mono=include_mono,
        )
        if result is None:
            steps.append("智能调色：未生成有效候选")
            return out
        steps.append(format_grade_step(result))
        return result.bgr
    except Exception as exc:
        steps.append(f"智能调色失败：{exc}")
        return out
    finally:
        if owned:
            scorer.close()


def _run_lut3d(bgr: np.ndarray) -> tuple[np.ndarray, list[str], dict]:
    from configs.loader import load_config
    from dip.image_io import ensure_uint8_bgr, is_blank_bgr
    from engine.develop_report import build_develop_report
    from models.loader import ModelManager
    bgr = ensure_uint8_bgr(bgr)
    cfg = load_config("default.yaml")
    ckpt = Path(cfg["project_root"]) / cfg["paths"].get("lut3d_checkpoint", "")
    if not ckpt.is_file():
        rep = build_develop_report(bgr, bgr, method="3D-LUT（未找到权重）")
        return bgr, ["3D-LUT：未找到权重，已跳过"], rep
    mgr = ModelManager()
    try:
        out = ensure_uint8_bgr(mgr.run_lut3d(bgr, str(ckpt)))
        if is_blank_bgr(out):
            rep = build_develop_report(bgr, bgr, method="3D-LUT（输出异常）")
            return bgr, ["3D-LUT 输出异常，已保留原图"], rep
        rep = build_develop_report(
            bgr, out,
            method="3D-LUT 神经网络全图调色（FiveK 专家 LUT）",
            recipe="自适应 3 基 LUT 加权混合",
        )
        steps = ["3D-LUT 全图调色完成"]
        return out, steps, rep
    except Exception as exc:
        rep = build_develop_report(bgr, bgr, method=f"3D-LUT 失败：{exc}")
        return bgr, [f"3D-LUT 失败：{exc}"], rep
    finally:
        mgr.unload_lut3d()


def _run_generative(
    bgr: np.ndarray,
    opts: EditOptions,
    *,
    allow: bool | None = None,
) -> tuple[np.ndarray, list[str]]:
    import tempfile
    from configs.loader import load_config
    from dip.image_io import ensure_uint8_bgr, is_blank_bgr
    from engine.pix2pix_prompt import translate_pix2pix_prompt
    from models.instruct_pix2pix import InstructPix2PixEditor

    bgr = ensure_uint8_bgr(bgr)
    cfg = load_config("default.yaml")
    inf = cfg.get("inference", {})
    if allow is None:
        allow = bool(inf.get("use_pix2pix_generative", False))
    if not allow:
        return bgr, ["生成式改图已在配置中关闭（configs/default.yaml → use_pix2pix_generative）"]
    if not inf.get("use_pix2pix", True):
        return bgr, ["生成式改图：Pix2Pix 未启用"]
    model_dir = Path(cfg["paths"]["instruct_pix2pix"])
    if not model_dir.is_dir():
        return bgr, ["生成式改图：未找到 Pix2Pix 权重"]
    instr = opts.instruction.strip() or "enhance photo quality, cinematic color"
    en = translate_pix2pix_prompt(instr)
    fd, tmp = tempfile.mkstemp(suffix=".jpg", prefix="coach_gen_")
    import os
    os.close(fd)
    try:
        cv2.imwrite(tmp, bgr)
        editor = InstructPix2PixEditor(model_dir)
        try:
            out = editor.edit(
                tmp, en,
                steps=int(inf.get("pix2pix_steps", 20)),
                max_side=int(inf.get("pix2pix_max_side", 512)),
                guidance_scale=float(inf.get("pix2pix_guidance", 8.0)),
                image_guidance_scale=float(inf.get("pix2pix_image_guidance", 1.0)),
            )
            out = ensure_uint8_bgr(out)
            if is_blank_bgr(out):
                return bgr, ["生成式改图输出为空白，已保留原图"]
            return out, [f"生成式改图（Pix2Pix）：{en[:48]}…"]
        finally:
            editor.close()
    finally:
        Path(tmp).unlink(missing_ok=True)


def apply_edits(
    bgr: np.ndarray,
    opts: EditOptions,
    ctx: SmartEditContext | None = None,
) -> tuple[np.ndarray, list[str]]:
    tool_steps = getattr(opts, "tool_steps", None) or []
    if tool_steps:
        from engine.edit_tools import execute_steps
        return execute_steps(bgr, tool_steps, ctx, opts)

    from engine.plan_execute import execution_opts
    opts = execution_opts(opts)
    steps: list[str] = []
    out = bgr.copy()
    crop_done = False

    if opts.greedy_optimize:
        scorer, owned = _resolve_scorer(ctx)
        if scorer is None:
            steps.append("贪心优化：未找到美学模型，已跳过")
        else:
            try:
                from engine.greedy_enhance import format_greedy_step, greedy_enhance_from_diagnosis
                diag = ctx.diagnosis if ctx and ctx.diagnosis else None
                if diag is None and (opts.composition or opts.detections):
                    from engine.diagnosis import DiagnosisResult
                    diag = DiagnosisResult(composition=opts.composition, detections=opts.detections)
                result = greedy_enhance_from_diagnosis(out, scorer, diag)
                out = result.bgr
                steps.extend(result.steps)
                steps.append(format_greedy_step(result))
            except Exception as exc:
                steps.append(f"贪心优化失败：{exc}")
            finally:
                if owned:
                    scorer.close()
        return np.ascontiguousarray(out), steps

    if opts.use_generative:
        out, gen_steps = _run_generative(out, opts, allow=True)
        steps.extend(gen_steps)
        return np.ascontiguousarray(out), steps

    if opts.use_lut3d:
        out, lut_steps, _lut_rep = _run_lut3d(out)
        steps.extend(lut_steps)

    rotate_deg = float(getattr(opts, "rotate_deg", 0) or 0)
    if abs(rotate_deg) > 1e-6:
        from dip.transform import rotate_image
        out, msg = rotate_image(out, rotate_deg)
        steps.append(msg)
    elif opts.straighten:
        out, msg = try_straighten(out, force=opts.straighten_force)
        steps.append(msg)

    if opts.smart_crop:
        out = _run_smart_crop(out, opts, ctx, steps)
        crop_done = True

    if opts.exposure:
        out = _clahe_exposure(out)
        steps.append("曝光补偿 (CLAHE)")

    if opts.white_balance:
        wb = analyze_white_balance(out)
        corrected = simple_white_balance(out)
        if not np.array_equal(corrected, out):
            blend = 0.5 if wb.get("score", 10) >= 5.5 else 0.75
            out = cv2.addWeighted(corrected, blend, out, 1.0 - blend, 0)
            steps.append("白平衡校正")
        else:
            steps.append("白平衡无需调整")

    if opts.clarity:
        out = _apply_clarity(out)
        steps.append("通透感增强")

    if opts.smart_grade:
        out = _run_smart_grade(out, opts, ctx, steps)
    elif opts.preset and opts.preset != "原图":
        out = apply_preset(out, opts.preset)
        steps.append(f"风格：{opts.preset}")

    instr = opts.instruction.strip()
    if instr:
        out, inst_steps = apply_instruction(
            out,
            instr,
            detections=opts.detections or None,
            skip_crop=crop_done,
            skip_preset=opts.smart_grade,
        )
        steps.extend(inst_steps)

    if not steps:
        steps.append("未选择任何编辑项")
    return np.ascontiguousarray(out), steps
