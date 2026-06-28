"""摄影教程 RAG：按雷达弱项检索 tutorial_cards。"""
from __future__ import annotations

from pathlib import Path

import yaml

from engine.radar import RADAR_AXES

_AXIS_TO_CARD = {
    "曝光": "exposure",
    "色彩": "color",
    "构图": "composition",
    "清晰度": "clarity",
    "水平": "horizon",
    "美学": "composition",
}

_ROOT = Path(__file__).resolve().parent
_CARDS_PATH = _ROOT / "tutorial_cards.yaml"


def _load_cards() -> dict:
    if not _CARDS_PATH.is_file():
        return {}
    data = yaml.safe_load(_CARDS_PATH.read_text(encoding="utf-8")) or {}
    return data.get("cards", {})


def weakest_axis(radar: dict[str, float]) -> tuple[str, float]:
    if not radar:
        return "构图", 5.0
    items = [(name, float(score)) for name, score in radar.items() if name in RADAR_AXES]
    if not items:
        return "构图", 5.0
    axis, score = min(items, key=lambda x: x[1])
    return axis, score


def retrieve_tutorial_tips(radar: dict[str, float], *, top_k: int = 3) -> list[str]:
    """按雷达最低维返回教程 tips。"""
    axis, score = weakest_axis(radar)
    key = _AXIS_TO_CARD.get(axis, "composition")
    cards = _load_cards()
    block = cards.get(key, {})
    tips = list(block.get("tips", []))[:top_k]
    title = block.get("title", axis)
    if tips:
        return [f"【{title}·弱项 {score:.1f}】{t}" for t in tips]
    return [f"【{title}】多拍多练，关注 {axis} 维度。"]


def retrieve_for_problems(problems: list[str], *, top_k: int = 2) -> list[str]:
    """根据问题清单补充教程。"""
    cards = _load_cards()
    out: list[str] = []
    keywords = {
        "曝光": "exposure", "过曝": "exposure", "欠曝": "exposure",
        "白平衡": "white_balance", "偏色": "color", "色彩": "color",
        "构图": "composition", "三分": "composition",
        "清晰": "clarity", "糊": "clarity",
        "水平": "horizon", "倾斜": "horizon",
    }
    for prob in problems:
        for kw, card_key in keywords.items():
            if kw in prob and card_key in cards:
                tip = cards[card_key]["tips"][0]
                out.append(f"• {tip}")
                break
        if len(out) >= top_k:
            break
    return out
