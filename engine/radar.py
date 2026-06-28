"""雷达图六维评分聚合。"""
from __future__ import annotations

from typing import Optional

RADAR_AXES = ("美学", "曝光", "色彩", "构图", "清晰度", "水平")


def build_radar_scores(
    aesthetic: Optional[float],
    exposure: dict,
    color: dict,
    composition: dict,
    clarity: dict,
    horizon: dict,
) -> dict[str, float]:
    scores: dict[str, float] = {
        "曝光": float(exposure.get("score", 5)),
        "色彩": float(color.get("score", 5)),
        "构图": float(composition.get("score", 5)),
        "清晰度": float(clarity.get("score", 5)),
        "水平": float(horizon.get("score", 5)),
    }
    if aesthetic is not None:
        scores["美学"] = float(aesthetic)
    else:
        scores["美学"] = float(
            np_mean([scores["曝光"], scores["色彩"], scores["构图"], scores["清晰度"], scores["水平"]])
        )
    return {k: round(float(np_clip(scores[k], 1, 10)), 2) for k in RADAR_AXES}


def np_mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 5.0


def np_clip(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))
