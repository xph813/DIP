"""P3：按诊断逐步尝试后期，Swin 涨分才保留。"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from dip.horizon import try_straighten
from dip.white_balance import analyze_white_balance, simple_white_balance
from engine.aesthetic_scorer import AestheticScorer
from engine.diagnosis import DiagnosisResult


@dataclass
class GreedyEnhanceResult:
    bgr: np.ndarray
    steps: list[str]
    score_before: float
    score_after: float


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
    return cv2.addWeighted(out, 1.1, blur, -0.1, 0)


def _score_delta_keep(
    scorer: AestheticScorer,
    current: np.ndarray,
    trial: np.ndarray,
    best_score: float,
    *,
    min_gain: float = 0.02,
) -> tuple[bool, float]:
    trial_score = scorer.score_bgr(trial)
    return trial_score >= best_score + min_gain, trial_score


def greedy_enhance_from_diagnosis(
    bgr: np.ndarray,
    scorer: AestheticScorer,
    diag: DiagnosisResult | None = None,
    *,
    min_gain: float = 0.02,
) -> GreedyEnhanceResult:
    """根据诊断弱项逐步优化；任一步未涨分则回退该步。"""
    steps: list[str] = []
    out = bgr.copy()
    score_before = scorer.score_bgr(out)
    best_score = score_before

    weak: dict[str, float] = {}
    if diag and diag.items:
        for it in diag.items:
            cat = it.get("category", "")
            if cat in ("美学", "场景"):
                continue
            weak[cat] = float(it.get("score", 10))
    elif diag and diag.radar:
        weak = {k: float(v) for k, v in diag.radar.items()}

    order: list[tuple[str, str, float]] = [
        ("曝光", "exposure", 6.0),
        ("色彩", "white_balance", 6.0),
        ("清晰度", "clarity", 6.0),
        ("水平", "straighten", 6.5),
    ]

    def _needs(name: str, threshold: float) -> bool:
        if not weak:
            return True
        return weak.get(name, 10.0) < threshold

    for name, kind, threshold in order:
        if not _needs(name, threshold):
            continue
        trial = out.copy()
        label = ""
        if kind == "exposure":
            trial = _clahe_exposure(trial)
            label = "曝光补偿 (CLAHE)"
        elif kind == "white_balance":
            corrected = simple_white_balance(trial)
            if np.array_equal(corrected, trial):
                continue
            wb = analyze_white_balance(trial)
            blend = 0.5 if wb.get("score", 10) >= 5.5 else 0.75
            trial = cv2.addWeighted(corrected, blend, trial, 1.0 - blend, 0)
            label = "白平衡校正"
        elif kind == "clarity":
            trial = _apply_clarity(trial)
            label = "通透感增强"
        elif kind == "straighten":
            trial, msg = try_straighten(trial, force=False, min_angle=1.0)
            if "拉直" not in msg:
                continue
            label = msg

        keep, new_score = _score_delta_keep(scorer, out, trial, best_score, min_gain=min_gain)
        if keep:
            out = trial
            best_score = new_score
            steps.append(f"{label} ✓（美学 {new_score:.2f}）")
        else:
            steps.append(f"跳过 {label}（未涨分）")

    if not steps:
        steps.append("诊断项均已达标，无需贪心优化")

    return GreedyEnhanceResult(
        bgr=out,
        steps=steps,
        score_before=score_before,
        score_after=best_score,
    )


def format_greedy_step(result: GreedyEnhanceResult) -> str:
    delta = result.score_after - result.score_before
    sign = "+" if delta >= 0 else ""
    return (
        f"贪心优化（逐步试、涨分才保留）"
        f" · 美学 {result.score_before:.2f}→{result.score_after:.2f}（{sign}{delta:.2f}）"
    )
