"""AI Coach 改图：VLM 看图画工具链，代码只做检测校验与执行调度。"""
from __future__ import annotations

from configs.loader import load_config
from engine.diagnosis import DiagnosisResult
from engine.edit_pipeline import EditOptions
from engine.edit_tools import steps_to_edit_options
from engine.plan_execute import execution_opts, resolve_primary
from engine.plan_validator import apply_crop_hints
from engine.goal_parser import parse_composition_goal, parse_goal_to_steps
from engine.vlm_edit_planner import (
    apply_vlm_plan,
    build_plan_bullets,
    plan_edit_with_vlm,
    vlm_plan_has_action,
)


def _attach_diagnosis(
    opts: EditOptions,
    diag: DiagnosisResult | None,
    reference_path: str,
) -> None:
    if diag is None:
        return
    opts.composition = dict(diag.composition or {})
    opts.detections = list(diag.detections or [])
    if reference_path:
        opts.reference_path = reference_path


def _apply_rule_plan(
    goal: str,
    diag: DiagnosisResult | None,
    reference_path: str,
) -> tuple[EditOptions, list[str]] | None:
    parsed = parse_goal_to_steps(goal)
    if parsed is None:
        parsed = parse_composition_goal(goal)
    if not parsed:
        return None
    steps, expl = parsed
    opts = EditOptions()
    opts.tool_steps = steps
    merged = steps_to_edit_options(steps, goal)
    for key, val in merged.__dict__.items():
        if key != "tool_steps":
            setattr(opts, key, val)
    opts.tool_steps = steps
    _attach_diagnosis(opts, diag, reference_path)
    return opts, [expl]


def _fallback_plan(
    goal: str,
    diag: DiagnosisResult | None,
    reference_path: str,
    *,
    vlm_error: str = "",
) -> tuple[EditOptions, list[str]]:
    """VLM 不可用：把用户原话交给生成式/指令编辑，不再猜 primary_action。"""
    opts = EditOptions()
    _attach_diagnosis(opts, diag, reference_path)

    bullets = ["模型未返回有效计划，将按你的描述直接改图"]
    if vlm_error and vlm_error not in ("empty", "no_action"):
        bullets.append(f"（VLM 异常：{vlm_error}）")

    cfg = load_config("default.yaml")
    inf = cfg.get("inference", {})
    if inf.get("use_pix2pix_generative", False):
        steps = [{"tool": "generative", "args": {"instruction": goal}}]
    else:
        steps = [{"tool": "prompt_edit", "args": {"instruction": goal}}]

    opts.tool_steps = steps
    merged = steps_to_edit_options(steps, goal)
    for key, val in merged.__dict__.items():
        if key != "tool_steps":
            setattr(opts, key, val)
    opts.tool_steps = steps
    return opts, bullets


def plan_from_goal(
    goal: str,
    diag: DiagnosisResult | None = None,
    *,
    reference_path: str = "",
    image_path: str = "",
    use_vlm: bool = True,
) -> tuple[EditOptions, str, list[str], dict]:
    g = goal.strip()
    if not g:
        raise ValueError("请先描述你想要的效果")

    smart_hints: dict = {
        "pick_smallest_detection": False,
        "crop_target_class": None,
        "planner_source": "fallback",
        "tool_steps": [],
    }
    planner_source = "fallback"
    vlm_error = ""
    vlm_raw: dict | None = None
    fallback_bullets: list[str] = []

    opts = EditOptions()

    if use_vlm and image_path:
        try:
            vlm_raw = plan_edit_with_vlm(image_path, g, diag, reference_path=reference_path)
            if vlm_raw and vlm_plan_has_action(vlm_raw):
                apply_vlm_plan(opts, vlm_raw)
                _attach_diagnosis(opts, diag, reference_path)
                planner_source = "vlm"
                if not opts.instruction:
                    for s in opts.tool_steps or []:
                        if s.get("tool") in ("generative", "prompt_edit"):
                            instr = (s.get("args") or {}).get("instruction")
                            if instr:
                                opts.instruction = str(instr)
                                break
            elif vlm_raw is None:
                vlm_error = "empty"
            else:
                vlm_error = "no_action"
        except Exception as exc:
            vlm_error = str(exc)[:120]

    if planner_source != "vlm":
        ruled = _apply_rule_plan(g, diag, reference_path)
        if ruled is not None:
            opts, fallback_bullets = ruled
            planner_source = "rules"
        else:
            opts, fallback_bullets = _fallback_plan(g, diag, reference_path, vlm_error=vlm_error)
        if vlm_error == "no_action" and vlm_raw and vlm_raw.get("explanation"):
            fallback_bullets.append(
                f"（VLM 仅描述未给步骤：{vlm_raw['explanation'][:60]}）",
            )

    fact_notes = apply_crop_hints(smart_hints, vlm_raw, diag)

    smart_hints["planner_source"] = planner_source
    smart_hints["tool_steps"] = list(getattr(opts, "tool_steps", None) or [])
    smart_hints["primary_action"] = resolve_primary(opts)
    smart_hints["execution_mode"] = resolve_primary(execution_opts(opts))
    if vlm_raw:
        from engine.plan_copy import format_vlm_plan_detail
        smart_hints["vlm_plan"] = {
            "explanation": vlm_raw.get("explanation"),
            "steps": vlm_raw.get("steps"),
        }
        smart_hints["vlm_plan_detail"] = format_vlm_plan_detail(vlm_raw)
    if fact_notes:
        smart_hints["reconciled"] = True

    bullets = build_plan_bullets(
        opts,
        vlm_explanation=str(vlm_raw.get("explanation") or "") if vlm_raw else None,
        reference_path=reference_path,
        planner_source=planner_source,
        validation_notes=fact_notes,
        fallback_bullets=fallback_bullets if planner_source != "vlm" else None,
        smart_hints=smart_hints,
    )

    title = g if len(g) <= 32 else g[:32] + "…"
    tag = {"vlm": "VLM 理解", "rules": "规则理解"}.get(planner_source, "描述直改")
    if planner_source == "vlm" and bullets:
        summary = f"Coach 计划（{tag}）：「{title}」\n{bullets[0]}"
        if len(bullets) > 1:
            summary += "\n" + "\n".join(f"• {b}" for b in bullets[1:])
        detail = smart_hints.get("vlm_plan_detail")
        if detail:
            summary += f"\n\n（工具链：{detail.replace(chr(10), ' → ')}）"
    else:
        summary = f"Coach 计划（{tag}）：「{title}」\n" + "\n".join(f"• {b}" for b in bullets)

    return opts, summary, bullets, smart_hints
