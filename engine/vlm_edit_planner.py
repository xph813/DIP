"""Qwen-VL 看图画改图计划 → 工具步骤链 JSON（唯一主规划器）。"""
from __future__ import annotations

import json
import re
from pathlib import Path

from configs.loader import load_config
from engine.diagnosis import DiagnosisResult
from engine.edit_pipeline import EditOptions
from engine.edit_tools import legacy_vlm_to_steps, normalize_steps, steps_to_edit_options
from engine.lr_catalog import tools_prompt_block


def _format_detections(diag: DiagnosisResult | None) -> str:
    if not diag or not diag.detections:
        return "无猫/狗/人"
    counts: dict[str, int] = {}
    for d in diag.detections:
        cls = str(d.get("class") or "")
        if cls:
            counts[cls] = counts.get(cls, 0) + 1
    if not counts:
        return "无猫/狗/人"
    zh = {"cat": "猫", "dog": "狗", "person": "人"}
    return "、".join(f"{zh.get(k, k)}×{v}" for k, v in counts.items())


def _build_edit_plan_prompt(goal: str, diag: DiagnosisResult | None) -> str:
    lines = [
        "你是摄影后期 Coach。先看用户上传的照片，理解用户要什么，再输出**仅一个 JSON 对象**（不要 markdown）：",
        "{",
        '  "explanation": "中文 1-2 句，朋友口吻，说明你看到什么、打算怎么做",',
        '  "steps": [',
        '    {"tool": "工具名", "args": { ... }},',
        "    ...",
        "  ]",
        "}",
        "",
        tools_prompt_block(),
        "",
        f"用户目标：{goal}",
        "",
        "【结构化诊断（辅助，以你亲眼看到的画面为准）】",
    ]
    if diag:
        if diag.scene_zh or diag.scene_label:
            lines.append(f"场景：{diag.scene_zh or diag.scene_label}")
        if diag.summary:
            lines.append(f"摘要：{diag.summary}")
        h = diag.horizon or {}
        lines.append(
            f"地平线：倾斜 {float(h.get('angle_deg', 0)):.1f}°，"
            f"得分 {float(h.get('score', 5)):.1f}"
        )
        lines.append(f"目标检测：{_format_detections(diag)}")
    else:
        lines.append("（无诊断数据，请完全依据画面判断）")

    lines.extend([
        "",
        "【原则】",
        "1. 用户怎么说你就怎么 plan——用 Lightroom 工具组合 steps，不要擅自改意图。",
        "2. 调色优先用 develop 一次填多个滑块（等同 Lightroom Basic/Detail/Effects）。",
        "3. 旋转/拉直/裁切都是从原图**画面内**取像素：rotate、crop、straighten；禁止扩边、镜像、生成式填充。",
        "4. 指定比例裁切 → crop（fraction=0.5 表示边长减半；或 aspect=16:9|4:3|1:1|original）；智能构图才用 smart_crop。",
        "5. 用户说「裁切…一半/1/2…然后拉直」→ 先 crop fraction=0.5，再 straighten。",
        "6. straighten 仅用于未指定角度的「拉直地平线」。",
        "7. 禁止用 generative/lut3d 做旋转/裁切/常规调色。",
        "8. 可多个 step 按顺序组合（如先 crop 再 straighten）。",
        "9. 用户说「大师构图/优化构图/三分法/突出主体」→ smart_crop（系统生成多种裁切候选，Swin 美学模型选 Top-K 预览，不是 prompt_edit）。",
        "10. 「大师构图与调色/构图+调色」→ 先 smart_crop 再 smart_grade。",
    ])
    return "\n".join(lines)


def _parse_json_blob(text: str) -> dict | None:
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    m = re.search(r"\{[\s\S]*\}", text)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def _normalize_vlm_plan(data: dict) -> dict:
    explanation = str(data.get("explanation") or "").strip()
    steps = normalize_steps(data.get("steps"))
    if not steps:
        legacy = {
            "smart_crop": bool(data.get("smart_crop")),
            "smart_grade": bool(data.get("smart_grade")),
            "greedy_optimize": bool(data.get("greedy_optimize")),
            "use_lut3d": bool(data.get("use_lut3d")),
            "use_generative": bool(data.get("use_generative")),
            "straighten": bool(data.get("straighten")),
            "straighten_force": bool(data.get("straighten_force")),
            "exposure": bool(data.get("exposure")),
            "white_balance": bool(data.get("white_balance")),
            "clarity": bool(data.get("clarity")),
            "preset_hint": data.get("preset_hint"),
            "crop_target": data.get("crop_target"),
            "pick_smallest": bool(data.get("pick_smallest")),
            "primary_action": data.get("primary_action"),
            "rotate_deg": data.get("rotate_deg"),
            "explanation": explanation,
        }
        steps = legacy_vlm_to_steps(legacy)
    return {"explanation": explanation, "steps": steps}


def vlm_plan_has_action(vlm: dict) -> bool:
    return bool(normalize_steps(vlm.get("steps")) or legacy_vlm_to_steps(vlm))


def apply_vlm_plan(opts: EditOptions, vlm: dict) -> None:
    steps = normalize_steps(vlm.get("steps"))
    if not steps:
        steps = legacy_vlm_to_steps(vlm)
    opts.tool_steps = steps
    merged = steps_to_edit_options(steps)
    for key, val in merged.__dict__.items():
        if key == "tool_steps":
            continue
        if val or key in ("straighten", "smart_crop", "smart_grade", "use_lut3d", "use_generative", "greedy_optimize"):
            setattr(opts, key, val)
    if steps and steps[0].get("tool") == "generative":
        args = steps[0].get("args") or {}
        if args.get("instruction"):
            opts.instruction = str(args["instruction"])


def build_plan_bullets(
    opts: EditOptions,
    *,
    vlm_explanation: str | None = None,
    reference_path: str = "",
    planner_source: str = "fallback",
    validation_notes: list[str] | None = None,
    fallback_bullets: list[str] | None = None,
    smart_hints: dict | None = None,
) -> list[str]:
    from engine.plan_copy import format_plan_copy
    return format_plan_copy(
        opts,
        planner_source=planner_source,
        smart_hints=smart_hints,
        vlm_explanation=vlm_explanation,
        reference_path=reference_path,
        fallback_bullets=fallback_bullets,
        validation_notes=validation_notes,
    )


def build_bullets_from_vlm(vlm: dict, *, reference_path: str = "") -> list[str]:
    tmp = EditOptions()
    apply_vlm_plan(tmp, vlm)
    return build_plan_bullets(
        tmp,
        vlm_explanation=str(vlm.get("explanation") or ""),
        reference_path=reference_path,
        planner_source="vlm",
        smart_hints={"tool_steps": vlm.get("steps")},
    )


def plan_edit_with_vlm(
    image_path: str,
    goal: str,
    diag: DiagnosisResult | None = None,
    *,
    reference_path: str = "",
) -> dict | None:
    cfg = load_config("default.yaml")
    inf = cfg.get("inference", {})
    if not inf.get("use_vlm", True) or not inf.get("use_vlm_edit_planner", True):
        return None
    vlm_dir = Path(cfg["paths"]["qwen_vl"])
    if not vlm_dir.is_dir() or not Path(image_path).is_file():
        return None

    from models.vlm import QwenVLCoach

    coach = QwenVLCoach(vlm_dir, load_4bit=inf.get("vlm_4bit", True))
    try:
        prompt = _build_edit_plan_prompt(goal, diag)
        raw = coach.generate(image_path, prompt, ref_path=reference_path or None, max_new_tokens=512)
        parsed = _parse_json_blob(raw)
        if not parsed:
            return None
        return _normalize_vlm_plan(parsed)
    finally:
        coach.close()


def merge_vlm_into_options(opts, bullets: list[str], vlm: dict) -> None:
    apply_vlm_plan(opts, vlm)
    bullets.extend(build_bullets_from_vlm(vlm))
