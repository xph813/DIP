"""调色：预设网格 + 参考图色调靠拢 + Swin 美学选优。"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from dip.preset_lut import PRESETS, apply_preset
from engine.aesthetic_scorer import AestheticScorer
from engine.instruction_edit import (
    _apply_brightness,
    _apply_contrast,
    _apply_saturation,
    _apply_warmth,
)


@dataclass
class GradeCandidate:
    name: str
    bgr: np.ndarray


@dataclass
class SmartGradeResult:
    bgr: np.ndarray
    label: str
    score_before: float
    score_after: float
    n_candidates: int


def _shift_toward_reference(bgr: np.ndarray, ref: np.ndarray, strength: float) -> np.ndarray:
    """LAB 均值靠拢参考图（保守，不重绘）。"""
    strength = float(np.clip(strength, 0.05, 0.85))
    src = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    ref_lab = cv2.cvtColor(ref, cv2.COLOR_BGR2LAB).astype(np.float32)
    src_mean = src.reshape(-1, 3).mean(axis=0)
    ref_mean = ref_lab.reshape(-1, 3).mean(axis=0)
    delta = (ref_mean - src_mean) * strength
    out = src + delta.reshape(1, 1, 3)
    out[:, :, 0] = np.clip(out[:, :, 0], 0, 255)
    out[:, :, 1:] = np.clip(out[:, :, 1:], -128, 127)
    return cv2.cvtColor(out.astype(np.uint8), cv2.COLOR_LAB2BGR)


def _apply_grade_params(
    bgr: np.ndarray,
    *,
    preset: str | None = None,
    warmth: float = 0.0,
    saturation: float = 1.0,
    brightness: float = 0.0,
    contrast: float = 1.0,
) -> np.ndarray:
    out = bgr.copy()
    if preset and preset in PRESETS and preset != "原图":
        out = apply_preset(out, preset)
    if abs(warmth) > 0.003:
        out = _apply_warmth(out, warmth)
    if abs(saturation - 1.0) > 0.01:
        out = _apply_saturation(out, saturation)
    if abs(brightness) > 0.003:
        out = _apply_brightness(out, brightness)
    if abs(contrast - 1.0) > 0.01:
        out = _apply_contrast(out, contrast)
    return out


def generate_grade_candidates(
    bgr: np.ndarray,
    *,
    reference_bgr: np.ndarray | None = None,
    include_mono: bool = False,
) -> list[GradeCandidate]:
    from dip.image_io import is_valid_bgr
    if not is_valid_bgr(bgr):
        return []
    out: list[GradeCandidate] = []
    presets = ["原图", "清新", "日系", "胶片", "电影感"]
    if include_mono:
        presets.append("黑白")

    tweaks = [
        (0.0, 1.0, 0.0, 1.0),
        (0.02, 1.05, 0.02, 1.06),
        (-0.02, 0.96, -0.02, 1.08),
        (0.035, 1.08, 0.03, 1.12),
    ]

    for preset in presets:
        if preset == "原图":
            base = _apply_grade_params(bgr, preset=None)
            out.append(GradeCandidate("原图基准", base))
            continue
        for i, (warmth, sat, bright, contrast) in enumerate(tweaks[:3] if preset != "电影感" else tweaks):
            img = _apply_grade_params(
                bgr, preset=preset,
                warmth=warmth, saturation=sat, brightness=bright, contrast=contrast,
            )
            suffix = "" if i == 0 else f"·微调{i + 1}"
            out.append(GradeCandidate(f"{preset}{suffix}", img))

    if reference_bgr is not None and is_valid_bgr(reference_bgr):
        rh, rw = reference_bgr.shape[:2]
        h, w = bgr.shape[:2]
        ref = reference_bgr
        if (rh, rw) != (h, w):
            ref = cv2.resize(reference_bgr, (w, h), interpolation=cv2.INTER_AREA)
        for strength, label in ((0.35, "轻"), (0.55, "中"), (0.72, "强")):
            img = _shift_toward_reference(bgr, ref, strength)
            out.append(GradeCandidate(f"参考图色调·{label}", img))
            for preset in ("电影感", "日系"):
                blended = _apply_grade_params(img, preset=preset, warmth=0.01, saturation=1.03)
                out.append(GradeCandidate(f"参考图+{preset}", blended))

    return out[:36]


def smart_grade_search(
    bgr: np.ndarray,
    scorer: AestheticScorer,
    *,
    reference_bgr: np.ndarray | None = None,
    include_mono: bool = False,
) -> SmartGradeResult | None:
    candidates = generate_grade_candidates(
        bgr, reference_bgr=reference_bgr, include_mono=include_mono,
    )
    if not candidates:
        return None

    score_before = scorer.score_bgr(bgr)
    imgs = [c.bgr for c in candidates]
    scores = scorer.score_many(imgs)
    if not scores:
        return None

    best_i = int(np.argmax(scores))
    best = candidates[best_i]
    return SmartGradeResult(
        bgr=best.bgr,
        label=best.name,
        score_before=score_before,
        score_after=float(scores[best_i]),
        n_candidates=len(candidates),
    )


def smart_grade_search_topk(
    bgr: np.ndarray,
    scorer: AestheticScorer,
    *,
    top_k: int = 3,
    reference_bgr: np.ndarray | None = None,
    include_mono: bool = False,
) -> list[SmartGradeResult]:
    candidates = generate_grade_candidates(
        bgr, reference_bgr=reference_bgr, include_mono=include_mono,
    )
    if not candidates:
        return []

    score_before = scorer.score_bgr(bgr)
    imgs = [c.bgr for c in candidates]
    scores = scorer.score_many(imgs)
    if not scores:
        return []

    ranked = sorted(
        zip(scores, candidates),
        key=lambda x: x[0],
        reverse=True,
    )
    out: list[SmartGradeResult] = []
    seen: set[str] = set()
    for sc, cand in ranked:
        if cand.name in seen:
            continue
        seen.add(cand.name)
        out.append(SmartGradeResult(
            bgr=cand.bgr,
            label=cand.name,
            score_before=score_before,
            score_after=float(sc),
            n_candidates=len(candidates),
        ))
        if len(out) >= top_k:
            break
    return out


def format_grade_step(result: SmartGradeResult) -> str:
    delta = result.score_after - result.score_before
    sign = "+" if delta >= 0 else ""
    return (
        f"智能调色（{result.label}，试 {result.n_candidates} 种）"
        f" · 美学 {result.score_before:.2f}→{result.score_after:.2f}（{sign}{delta:.2f}）"
    )
