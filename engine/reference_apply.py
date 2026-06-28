"""参考图：色调靠拢 + 可选构图优化。"""
from __future__ import annotations

from pathlib import Path

from engine.aesthetic_scorer import scorer_from_config
from engine.develop_report import build_develop_report
from engine.diagnosis import DiagnosisResult
from engine.edit_pipeline import EditOptions, _load_reference_bgr
from engine.smart_grade import format_grade_step, smart_grade_search, smart_grade_search_topk


def _preview_item(
    bgr_before,
    gr,
    *,
    ref_name: str,
    edit_options: EditOptions,
    extra_steps: list[str] | None = None,
) -> dict:
    rep = build_develop_report(
        bgr_before, gr.bgr,
        method="参考图风格迁移（LAB 色调靠拢 + 预设网格 + Swin 选优）",
        recipe=gr.label,
        reference=ref_name,
    )
    steps = list(extra_steps or [])
    steps.append(format_grade_step(gr))
    return {
        "bgr": gr.bgr,
        "label": gr.label,
        "steps": steps,
        "score": gr.score_after,
        "score_before": gr.score_before,
        "score_delta": gr.score_after - gr.score_before,
        "edit_options": edit_options,
        "develop_report": rep,
    }


def apply_reference_style(
    bgr: np.ndarray,
    reference_path: str,
    diag: DiagnosisResult | None = None,
    *,
    top_k: int = 3,
    try_crop: bool = True,
) -> tuple[list[dict], list[str], dict]:
    ref_path = Path(reference_path)
    if not ref_path.is_file():
        empty = build_develop_report(bgr, bgr, method="参考图风格迁移失败")
        return [], ["参考图路径无效"], empty

    ref_bgr = _load_reference_bgr(str(ref_path))
    if ref_bgr is None:
        empty = build_develop_report(bgr, bgr, method="参考图风格迁移失败")
        return [], ["无法读取参考图"], empty

    ref_name = ref_path.name
    scorer = scorer_from_config()
    if scorer is None:
        empty = build_develop_report(
            bgr, bgr, method="参考图风格迁移失败", reference=ref_name,
        )
        return [], ["未找到美学模型权重，无法进行 Swin 选优"], empty

    previews: list[dict] = []
    summary = [f"参考图风格迁移：{ref_name}"]

    try:
        grades = smart_grade_search_topk(bgr, scorer, top_k=top_k, reference_bgr=ref_bgr)
        for gr in grades:
            previews.append(_preview_item(
                bgr, gr,
                ref_name=ref_name,
                edit_options=EditOptions(smart_grade=True, reference_path=str(ref_path)),
            ))

        if try_crop and diag and float(diag.composition.get("score", 10)) < 6.5:
            from engine.smart_crop import smart_crop_search_topk
            crops = smart_crop_search_topk(
                bgr, scorer, top_k=2,
                composition=diag.composition,
                detections=list(diag.detections or []),
            )
            for cr in crops[:2]:
                gr = smart_grade_search(cr.bgr, scorer, reference_bgr=ref_bgr)
                if not gr:
                    continue
                label = f"{cr.label} + {gr.label}"
                previews.append(_preview_item(
                    bgr, gr,
                    ref_name=ref_name,
                    edit_options=EditOptions(
                        smart_crop=True,
                        smart_grade=True,
                        reference_path=str(ref_path),
                        composition=dict(diag.composition or {}),
                        detections=list(diag.detections or []),
                    ),
                    extra_steps=[f"构图：{cr.label}"],
                ))

        previews.sort(key=lambda p: p.get("score", 0), reverse=True)
        seen: set[str] = set()
        uniq: list[dict] = []
        for p in previews:
            if p["label"] in seen:
                continue
            seen.add(p["label"])
            uniq.append(p)
        uniq = uniq[:top_k]
        lead_rep = uniq[0]["develop_report"] if uniq else build_develop_report(
            bgr, bgr, method="参考图风格迁移", reference=ref_name,
        )
        return uniq, summary, lead_rep
    finally:
        scorer.close()
