"""Top-K 编辑预览：裁切 / 调色 / 组合方案供用户挑选。"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from engine.aesthetic_scorer import AestheticScorer
from engine.edit_pipeline import EditOptions, SmartEditContext, apply_edits
from engine.plan_execute import execution_opts, resolve_primary
from engine.greedy_enhance import format_greedy_step, greedy_enhance_from_diagnosis
from engine.smart_crop import SmartCropResult, format_crop_step, smart_crop_search_topk
from engine.smart_grade import SmartGradeResult, format_grade_step, smart_grade_search_topk
from dip.horizon import try_straighten
from dip.transform import rotate_image, parse_rotate_deg


def _straighten_if_needed(bgr: np.ndarray, opts: EditOptions) -> tuple[np.ndarray, list[str]]:
    from dip.image_io import is_valid_bgr
    if not opts.straighten or not is_valid_bgr(bgr):
        return bgr, []
    out, msg = try_straighten(bgr, force=opts.straighten_force)
    if not is_valid_bgr(out):
        return bgr, ["拉直失败：结果无效，已保留原图"]
    return out, ([msg] if msg else [])


@dataclass
class EditPreviewItem:
    label: str
    preview_bgr: np.ndarray
    score: float
    score_before: float
    score_delta: float
    steps: list[str] = field(default_factory=list)
    edit_options: dict = field(default_factory=dict)
    rank: int = 0


def _opts_dict(opts: EditOptions) -> dict:
    return {k: v for k, v in opts.__dict__.items()}


_PREVIEW_TOOLS = frozenset({"smart_crop", "smart_grade"})


def _build_tool_steps_previews(
    bgr: np.ndarray,
    opts: EditOptions,
    ctx: SmartEditContext | None,
    scorer: AestheticScorer,
    tool_steps: list[dict],
    *,
    top_k: int = 3,
) -> list[EditPreviewItem]:
    from engine.edit_tools import execute_steps, steps_need_preview_variants

    if not steps_need_preview_variants(tool_steps):
        out, steps = execute_steps(bgr, tool_steps, ctx, opts)
        before = scorer.score_bgr(bgr)
        after = scorer.score_bgr(out)
        label = " · ".join(str(s.get("tool") or "") for s in tool_steps[:3]) or "改图预览"
        return [EditPreviewItem(
            label=label,
            preview_bgr=out,
            score=after,
            score_before=before,
            score_delta=after - before,
            steps=steps,
            edit_options=_opts_dict(opts),
            rank=0,
        )]

    pre = [s for s in tool_steps if str(s.get("tool") or "") not in _PREVIEW_TOOLS]
    preview_steps = [s for s in tool_steps if str(s.get("tool") or "") in _PREVIEW_TOOLS]
    work_bgr = bgr
    pre_msgs: list[str] = []
    if pre:
        work_bgr, pre_msgs = execute_steps(bgr, pre, ctx, opts)

    ref_bgr = None
    if ctx and ctx.reference_path:
        from engine.edit_pipeline import _load_reference_bgr
        ref_bgr = _load_reference_bgr(ctx.reference_path)

    pick_small = ctx.pick_smallest_detection if ctx else False
    target_cls = ctx.crop_target_class if ctx else None
    for s in preview_steps:
        if s.get("tool") == "smart_crop":
            args = s.get("args") or {}
            if args.get("crop_target"):
                target_cls = args["crop_target"]
            if args.get("pick_smallest"):
                pick_small = True

    has_crop = any(s.get("tool") == "smart_crop" for s in preview_steps)
    has_grade = any(s.get("tool") == "smart_grade" for s in preview_steps)
    score_before = scorer.score_bgr(bgr)
    previews: list[EditPreviewItem] = []

    if has_crop and has_grade:
        crops = smart_crop_search_topk(
            work_bgr, scorer, top_k=top_k,
            composition=opts.composition,
            detections=opts.detections,
            pick_smallest_detection=pick_small,
            target_class=target_cls,
        )
        seen: set[str] = set()
        for cr in crops:
            grs = smart_grade_search_topk(
                cr.bgr, scorer, top_k=1,
                reference_bgr=ref_bgr,
                include_mono=opts.preset == "黑白",
            )
            if not grs:
                continue
            gr = grs[0]
            label = f"{cr.label} + {gr.label}"
            if label in seen:
                continue
            seen.add(label)
            steps = list(pre_msgs) + [format_crop_step(cr), format_grade_step(gr)]
            previews.append(EditPreviewItem(
                label=label,
                preview_bgr=gr.bgr,
                score=gr.score_after,
                score_before=score_before,
                score_delta=gr.score_after - score_before,
                steps=steps,
                edit_options=_opts_dict(opts),
                rank=len(previews),
            ))
        return previews[:top_k]

    if has_crop:
        crops = smart_crop_search_topk(
            work_bgr, scorer, top_k=top_k,
            composition=opts.composition,
            detections=opts.detections,
            pick_smallest_detection=pick_small,
            target_class=target_cls,
        )
        for i, cr in enumerate(crops):
            previews.append(_item_from_crop(i, cr, opts, extra_steps=pre_msgs, score_before=score_before))
        return previews[:top_k]

    if has_grade:
        grades = smart_grade_search_topk(
            work_bgr, scorer, top_k=top_k,
            reference_bgr=ref_bgr,
            include_mono=opts.preset == "黑白",
        )
        for i, gr in enumerate(grades):
            previews.append(_item_from_grade(i, gr, opts, score_before, extra_steps=pre_msgs))
        return previews[:top_k]

    out, steps = execute_steps(bgr, tool_steps, ctx, opts)
    after = scorer.score_bgr(out)
    return [EditPreviewItem(
        label="改图预览",
        preview_bgr=out,
        score=after,
        score_before=score_before,
        score_delta=after - score_before,
        steps=steps,
        edit_options=_opts_dict(opts),
        rank=0,
    )]


def _item_from_crop(
    rank: int,
    result: SmartCropResult,
    base_opts: EditOptions,
    extra_steps: list[str] | None = None,
    score_before: float | None = None,
) -> EditPreviewItem:
    steps: list[str] = []
    if extra_steps:
        steps.extend(extra_steps)
    steps.append(format_crop_step(result))
    sb = score_before if score_before is not None else result.score_before
    opts = EditOptions(**{**base_opts.__dict__, "smart_crop": False, "smart_grade": False})
    return EditPreviewItem(
        label=result.label,
        preview_bgr=result.bgr,
        score=result.score_after,
        score_before=sb,
        score_delta=result.score_after - sb,
        steps=steps,
        edit_options=_opts_dict(opts),
        rank=rank,
    )


def _item_from_grade(
    rank: int,
    result: SmartGradeResult,
    base_opts: EditOptions,
    score_before: float,
    extra_steps: list[str] | None = None,
) -> EditPreviewItem:
    steps: list[str] = []
    if extra_steps:
        steps.extend(extra_steps)
    steps.append(format_grade_step(result))
    opts = EditOptions(**{**base_opts.__dict__, "smart_crop": False, "smart_grade": False, "preset": result.label.split("·")[0]})
    return EditPreviewItem(
        label=result.label,
        preview_bgr=result.bgr,
        score=result.score_after,
        score_before=score_before,
        score_delta=result.score_after - score_before,
        steps=steps,
        edit_options=_opts_dict(opts),
        rank=rank,
    )


def build_edit_previews(
    bgr: np.ndarray,
    opts: EditOptions,
    ctx: SmartEditContext | None,
    scorer: AestheticScorer,
    diag,
    *,
    top_k: int = 3,
) -> list[EditPreviewItem]:
    """生成 Top-K 预览；优先走 VLM tool_steps 工具链。"""
    tool_steps = getattr(opts, "tool_steps", None) or []
    if tool_steps:
        return _build_tool_steps_previews(bgr, opts, ctx, scorer, tool_steps, top_k=top_k)

    previews: list[EditPreviewItem] = []
    exec_opts = execution_opts(opts)
    mode = resolve_primary(exec_opts)

    if mode == "greedy":
        result = greedy_enhance_from_diagnosis(bgr, scorer, diag)
        previews.append(EditPreviewItem(
            label="贪心优化",
            preview_bgr=result.bgr,
            score=result.score_after,
            score_before=result.score_before,
            score_delta=result.score_after - result.score_before,
            steps=result.steps + [format_greedy_step(result)],
            edit_options=_opts_dict(EditOptions(greedy_optimize=True)),
            rank=0,
        ))
        return previews[:top_k]

    ref_bgr = None
    if ctx and ctx.reference_path:
        from engine.edit_pipeline import _load_reference_bgr
        ref_bgr = _load_reference_bgr(ctx.reference_path)

    pick_small = ctx.pick_smallest_detection if ctx else False
    target_cls = ctx.crop_target_class if ctx else None

    if mode == "composite":
        work_bgr, pre_steps = _straighten_if_needed(bgr, exec_opts)
        crops = smart_crop_search_topk(
            work_bgr, scorer, top_k=top_k,
            composition=exec_opts.composition,
            detections=exec_opts.detections,
            pick_smallest_detection=pick_small,
            target_class=target_cls,
        )
        seen_labels: set[str] = set()
        score_before = scorer.score_bgr(bgr)
        for cr in crops:
            gr = smart_grade_search_topk(
                cr.bgr, scorer, top_k=1,
                reference_bgr=ref_bgr,
                include_mono=exec_opts.preset == "黑白",
            )
            if gr:
                label = f"{cr.label} + {gr[0].label}"
                if label in seen_labels:
                    continue
                seen_labels.add(label)
                steps = list(pre_steps) + [format_crop_step(cr), format_grade_step(gr[0])]
                combined = EditPreviewItem(
                    label=label,
                    preview_bgr=gr[0].bgr,
                    score=gr[0].score_after,
                    score_before=score_before,
                    score_delta=gr[0].score_after - score_before,
                    steps=steps,
                    edit_options=_opts_dict(execution_opts(EditOptions(
                        primary_action="composite",
                        smart_crop=True, smart_grade=True,
                        straighten=exec_opts.straighten,
                        straighten_force=exec_opts.straighten_force,
                        composition=exec_opts.composition,
                        detections=exec_opts.detections,
                        reference_path=exec_opts.reference_path,
                    ))),
                    rank=len(previews),
                )
                previews.append(combined)
        if len(previews) < top_k:
            extra = smart_grade_search_topk(
                work_bgr, scorer, top_k=top_k - len(previews),
                reference_bgr=ref_bgr,
                include_mono=exec_opts.preset == "黑白",
            )
            for gr in extra:
                if gr.label in seen_labels:
                    continue
                seen_labels.add(gr.label)
                steps = list(pre_steps) + [format_grade_step(gr)]
                previews.append(EditPreviewItem(
                    label=f"仅调色·{gr.label}",
                    preview_bgr=gr.bgr,
                    score=gr.score_after,
                    score_before=score_before,
                    score_delta=gr.score_after - score_before,
                    steps=steps,
                    edit_options=_opts_dict(execution_opts(EditOptions(
                        primary_action="smart_grade",
                        smart_grade=True,
                        reference_path=exec_opts.reference_path,
                    ))),
                    rank=len(previews),
                ))
                if len(previews) >= top_k:
                    break
        return previews[:top_k]

    work_bgr, pre_steps = _straighten_if_needed(bgr, exec_opts)
    score_before = scorer.score_bgr(bgr)

    if mode == "smart_crop":
        crops = smart_crop_search_topk(
            work_bgr, scorer, top_k=top_k,
            composition=exec_opts.composition,
            detections=exec_opts.detections,
            pick_smallest_detection=pick_small,
            target_class=target_cls,
        )
        for i, cr in enumerate(crops):
            previews.append(_item_from_crop(i, cr, exec_opts, extra_steps=pre_steps, score_before=score_before))
        return previews

    if mode == "smart_grade":
        grades = smart_grade_search_topk(
            work_bgr, scorer, top_k=top_k,
            reference_bgr=ref_bgr,
            include_mono=exec_opts.preset == "黑白",
        )
        for i, gr in enumerate(grades):
            previews.append(_item_from_grade(i, gr, exec_opts, score_before, extra_steps=pre_steps))
        return previews

    if mode == "rotate":
        deg = parse_rotate_deg(getattr(exec_opts, "rotate_deg", 0) or 90)
        out, msg = rotate_image(bgr, deg)
        score_after = scorer.score_bgr(out)
        rotate_opts = execution_opts(EditOptions(primary_action="rotate", rotate_deg=deg))
        previews.append(EditPreviewItem(
            label="旋转画面",
            preview_bgr=out,
            score=score_after,
            score_before=score_before,
            score_delta=score_after - score_before,
            steps=[msg],
            edit_options=_opts_dict(rotate_opts),
            rank=0,
        ))
        return previews[:top_k]

    if mode == "straighten":
        score_after = scorer.score_bgr(work_bgr)
        straight_opts = execution_opts(EditOptions(
            primary_action="straighten",
            straighten=True,
            straighten_force=exec_opts.straighten_force,
        ))
        previews.append(EditPreviewItem(
            label="地平线校正",
            preview_bgr=work_bgr,
            score=score_after,
            score_before=score_before,
            score_delta=score_after - score_before,
            steps=pre_steps or ["地平线校正"],
            edit_options=_opts_dict(straight_opts),
            rank=0,
        ))
        return previews[:top_k]

    if mode in ("lut3d", "generative"):
        out, steps = apply_edits(bgr, opts, ctx)
        score = scorer.score_bgr(out)
        before = scorer.score_bgr(bgr)
        previews.append(EditPreviewItem(
            label="高阶改图",
            preview_bgr=out,
            score=score,
            score_before=before,
            score_delta=score - before,
            steps=steps,
            edit_options=_opts_dict(exec_opts),
            rank=0,
        ))
        return previews

    out, steps = apply_edits(bgr, opts, ctx)
    score = scorer.score_bgr(out)
    before = scorer.score_bgr(bgr)
    previews.append(EditPreviewItem(
        label="默认方案",
        preview_bgr=out,
        score=score,
        score_before=before,
        score_delta=score - before,
        steps=steps,
        edit_options=_opts_dict(exec_opts),
        rank=0,
    ))
    return previews[:top_k]
