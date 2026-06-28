"""模板诊断：融合 Swin + DIP + 检测。"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from engine.radar import RADAR_AXES, build_radar_scores

COMPOSITION_ZH = {
    "RoT": "三分法",
    "vertical": "垂直线",
    "horizontal": "水平线",
    "diagonal": "对角线",
    "curved": "曲线",
    "triangle": "三角",
    "center": "居中",
    "symmetric": "对称",
    "pattern": "图案重复",
}


@dataclass
class DiagnosisResult:
    aesthetic_score: Optional[float] = None
    exposure: dict = field(default_factory=dict)
    white_balance: dict = field(default_factory=dict)
    horizon: dict = field(default_factory=dict)
    color: dict = field(default_factory=dict)
    composition: dict = field(default_factory=dict)
    clarity: dict = field(default_factory=dict)
    composition_rules: list[str] = field(default_factory=list)
    detections: list[dict[str, Any]] = field(default_factory=list)
    scene_label: Optional[str] = None
    scene_zh: Optional[str] = None
    scene_confidence: Optional[float] = None
    radar: dict[str, float] = field(default_factory=dict)
    items: list[dict] = field(default_factory=list)
    summary: str = ""


def build_diagnosis(
    aesthetic_score: Optional[float],
    exposure: dict,
    white_balance: dict,
    horizon: dict,
    color: dict,
    composition: dict,
    clarity: dict,
    composition_rules: Optional[list[str]] = None,
    detections: Optional[list[dict]] = None,
    scene: Optional[tuple[str, str, float]] = None,
) -> DiagnosisResult:
    items = []
    composition_rules = composition_rules or []
    detections = detections or []
    scene_label, scene_zh, scene_conf = scene if scene else (None, None, None)

    if aesthetic_score is not None:
        level = "较好" if aesthetic_score >= 6 else ("一般" if aesthetic_score >= 4 else "待提升")
        items.append({
            "category": "美学",
            "score": aesthetic_score,
            "text": f"综合美学评分 {aesthetic_score:.2f}/10（{level}）",
            "card_key": "aesthetic",
        })

    if scene_zh and scene_conf is not None:
        items.append({
            "category": "场景",
            "score": round(scene_conf * 10, 1),
            "text": f"拍摄场景：{scene_zh}（置信度 {scene_conf:.0%}）",
            "card_key": "scene",
        })

    items.append({
        "category": "曝光",
        "score": exposure.get("score", 5),
        "text": f"曝光：{exposure.get('level', '未知')}" + (
            f"（{', '.join(exposure.get('issues', []))}）" if exposure.get("issues") else ""
        ),
        "card_key": "exposure",
    })

    items.append({
        "category": "色彩",
        "score": color.get("score", 5),
        "text": f"色彩：{color.get('level', '未知')}" + (
            f"（{', '.join(color.get('issues', []))}）" if color.get("issues") else ""
        ),
        "card_key": "color",
    })

    comp_text = f"构图：{composition.get('level', '未知')}"
    if composition_rules:
        zh_rules = [COMPOSITION_ZH.get(r, r) for r in composition_rules[:3]]
        comp_text += f"（{', '.join(zh_rules)}）"
    elif composition.get("issues"):
        comp_text += f"（{composition['issues'][0]}）"
    items.append({
        "category": "构图",
        "score": composition.get("score", 5),
        "text": comp_text,
        "card_key": "composition",
    })

    items.append({
        "category": "清晰度",
        "score": clarity.get("score", 5),
        "text": f"清晰度：{clarity.get('level', '未知')}" + (
            f"（{', '.join(clarity.get('issues', []))}）" if clarity.get("issues") else ""
        ),
        "card_key": "clarity",
    })

    items.append({
        "category": "水平",
        "score": horizon.get("score", 5),
        "text": f"地平线倾斜 {horizon.get('angle_deg', 0):.1f}°" + (
            f"（{', '.join(horizon.get('issues', []))}）" if horizon.get("issues") else "（基本水平）"
        ),
        "card_key": "horizon",
    })

    if detections:
        names = [d.get("label_zh") or d.get("class", "?") for d in detections[:3]]
        items.append({
            "category": "主体",
            "score": 7.0,
            "text": f"检测到：{', '.join(names)}" + (f" 等共{len(detections)}个" if len(detections) > 3 else ""),
            "card_key": "detection",
        })

    radar = build_radar_scores(
        aesthetic_score, exposure, color, composition, clarity, horizon,
    )

    problems = []
    for it in items:
        if it["category"] in RADAR_AXES and it["score"] < 6:
            problems.append(it["category"])
    if aesthetic_score is not None and aesthetic_score < 5 and "美学" not in problems:
        problems.insert(0, "美学")

    if not problems:
        summary = "各维度表现均衡，可微调后分享。"
    else:
        summary = f"建议优先改进：{'、'.join(problems[:4])}。"

    return DiagnosisResult(
        aesthetic_score=aesthetic_score,
        exposure=exposure,
        white_balance=white_balance,
        horizon=horizon,
        color=color,
        composition=composition,
        clarity=clarity,
        composition_rules=composition_rules,
        detections=detections,
        scene_label=scene_label,
        scene_zh=scene_zh,
        scene_confidence=scene_conf,
        radar=radar,
        items=items,
        summary=summary,
    )
