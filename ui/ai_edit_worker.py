"""后台：VLM 规划 + Top-K 编辑预览（桌面端）。"""
from __future__ import annotations

from dataclasses import asdict

import numpy as np
from PySide6.QtCore import QThread, Signal

from engine.ai_edit_coach import plan_from_goal
from engine.aesthetic_scorer import scorer_from_config
from engine.diagnosis import DiagnosisResult
from engine.edit_pipeline import EditOptions, SmartEditContext, apply_edits
from engine.edit_preview import build_edit_previews
from dip.image_io import is_valid_bgr


def _serialize_preview_items(previews) -> list[dict]:
    out: list[dict] = []
    for p in previews:
        if not is_valid_bgr(p.preview_bgr):
            continue
        out.append({
            "label": p.label,
            "bgr": p.preview_bgr,
            "score": float(p.score),
            "score_before": float(p.score_before),
            "score_delta": float(p.score_delta),
            "steps": list(p.steps),
            "edit_options": dict(p.edit_options),
            "rank": int(p.rank),
        })
    return out


class CoachEditWorker(QThread):
    """自然语言 AI 改图 或 指定 EditOptions 智能预览。"""

    finished = Signal(dict)
    error = Signal(str)

    def __init__(
        self,
        bgr: np.ndarray,
        *,
        goal: str = "",
        edit_options: EditOptions | None = None,
        diagnosis: DiagnosisResult | None = None,
        reference_path: str = "",
        image_path: str = "",
        label: str = "",
        top_k: int = 3,
        use_vlm: bool = True,
    ):
        super().__init__()
        self.bgr = bgr
        self.goal = goal.strip()
        self.edit_options = edit_options
        self.diagnosis = diagnosis
        self.reference_path = reference_path or ""
        self.image_path = image_path or ""
        self.label = label
        self.top_k = top_k
        self.use_vlm = use_vlm

    def run(self) -> None:
        try:
            if not is_valid_bgr(self.bgr):
                raise ValueError("当前图片无效，请重新加载")

            if self.goal:
                opts, summary, bullets, hints = plan_from_goal(
                    self.goal,
                    self.diagnosis,
                    reference_path=self.reference_path,
                    image_path=self.image_path,
                    use_vlm=self.use_vlm,
                )
                label = self.goal[:24]
            elif self.edit_options is not None:
                opts = self.edit_options
                summary = self.label or "编辑预览"
                bullets: list[str] = []
                hints: dict = {"planner_source": "options"}
                label = self.label or "编辑"
            else:
                raise ValueError("缺少改图目标或编辑选项")

            ctx = SmartEditContext(
                reference_path=self.reference_path or opts.reference_path,
                diagnosis=self.diagnosis,
                pick_smallest_detection=bool(hints.get("pick_smallest_detection")),
                crop_target_class=hints.get("crop_target_class"),
            )
            if self.diagnosis:
                if not opts.composition:
                    opts.composition = dict(self.diagnosis.composition or {})
                if not opts.detections:
                    opts.detections = list(self.diagnosis.detections or [])

            from engine.plan_execute import resolve_primary
            use_previews = resolve_primary(opts) in (
                "straighten", "smart_crop", "smart_grade", "composite",
                "greedy", "lut3d", "generative",
            )
            scorer = scorer_from_config()
            if use_previews and scorer is not None:
                previews = build_edit_previews(
                    self.bgr, opts, ctx, scorer, self.diagnosis, top_k=self.top_k,
                )
                scorer.close()
                serialized = _serialize_preview_items(previews)
                if serialized:
                    self.finished.emit({
                        "preview_only": True,
                        "previews": serialized,
                        "summary": summary,
                        "bullets": bullets,
                        "label": label,
                        "planner_source": hints.get("planner_source", "fallback"),
                        "vlm_plan": hints.get("vlm_plan"),
                        "vlm_plan_detail": hints.get("vlm_plan_detail"),
                        "reconciled": hints.get("reconciled", False),
                        "edit_options": asdict(opts),
                    })
                    return
                if scorer is not None:
                    scorer.close()

            out, steps = apply_edits(self.bgr, opts, ctx)
            if not is_valid_bgr(out):
                raise ValueError("编辑结果无效")
            self.finished.emit({
                "preview_only": False,
                "previews": [],
                "preview_bgr": out,
                "steps": steps,
                "summary": summary,
                "bullets": bullets,
                "label": label,
                "planner_source": hints.get("planner_source", "fallback"),
                "edit_options": asdict(opts),
            })
        except Exception as exc:
            self.error.emit(str(exc))
