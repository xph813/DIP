"""中文建议生成（模板版）。"""
from __future__ import annotations

from pathlib import Path

import yaml

from engine.detection_hints import detection_tips
from engine.diagnosis import DiagnosisResult

_CARDS: dict | None = None


def _load_cards() -> dict:
    global _CARDS
    if _CARDS is None:
        path = Path(__file__).parent / "tutorial_cards.yaml"
        with open(path, encoding="utf-8") as f:
            _CARDS = yaml.safe_load(f).get("cards", {})
    return _CARDS


def generate_suggestions(diag: DiagnosisResult) -> list[dict]:
    cards = _load_cards()
    suggestions: list[dict] = []

    for item in diag.items:
        if item.get("score", 10) >= 6.5 and item["category"] not in ("美学", "主体"):
            continue
        key = item.get("card_key", "")
        card = cards.get(key, {})
        tips = list(card.get("tips", []))
        if key == "detection" and diag.detections:
            tips = detection_tips(diag.detections, 1, 1) + tips
        if not tips:
            continue
        suggestions.append({
            "title": f"【{item['category']}】{card.get('title', item['category'])}",
            "reason": item["text"],
            "actions": tips[:2],
        })

    if not suggestions:
        suggestions.append({
            "title": "保持当前设置",
            "reason": diag.summary,
            "actions": ["可尝试裁剪突出主体", "导出前检查锐度与噪点"],
        })
    return suggestions
