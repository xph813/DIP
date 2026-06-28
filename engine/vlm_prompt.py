"""VLM 提示词：结构化 JSON 教练点评。"""
from __future__ import annotations

import json

from engine.coach_report import CoachReport, format_coach_report_text
from engine.diagnosis import COMPOSITION_ZH, DiagnosisResult


def build_vlm_prompt(
    diag: DiagnosisResult,
    coach_report: CoachReport | None = None,
    references: list[dict] | None = None,
) -> str:
    report = coach_report or None
    template_text = format_coach_report_text(report) if report else diag.summary

    ref_note = ""
    if references:
        best = references[0]
        ref_note = (
            f"\n参考图（高分范例）: 美学 {best.get('score', 0):.1f}/10，"
            f"场景 {best.get('scene_zh', '未知')}，路径 {best.get('path', '')}"
        )

    lines = [
        "你是一位专业摄影教练。请根据用户照片（及可选参考图）和以下客观数据，输出**仅 JSON**（不要 markdown 代码块），格式如下：",
        json.dumps({
            "overall": "整体评价 2-3 句",
            "highlights": ["亮点1", "亮点2"],
            "problems": ["问题1", "问题2"],
            "composition_analysis": "构图分析：是否三分/居中，主体位置，三个兴趣点建议",
            "shooting_advice": {
                "机位": "具体机位建议",
                "光线": "顺光/逆光/黄金时段等",
                "时段": "何时拍",
                "镜头": "焦段/光圈建议",
            },
            "post_edit_steps": ["后期步骤1", "后期步骤2"],
            "reference_what_to_learn": "参考图值得学习什么（若有参考图）",
            "next_time_same_scene": "同场景下次怎么拍出更好",
        }, ensure_ascii=False, indent=2),
        "",
        "要求：",
        "- 必须具体可执行，禁止空泛套话（如只说「注意构图」）",
        "- shooting_advice 每项必须填写",
        "- post_edit_steps 仅限裁切/调色/拉直/曝光，禁止 AI 重绘",
        "",
        "—— 客观指标 ——",
    ]
    if diag.aesthetic_score is not None:
        lines.append(f"美学评分: {diag.aesthetic_score:.2f}/10")
    if diag.scene_zh:
        lines.append(f"拍摄场景: {diag.scene_zh}")
    for k, v in (diag.radar or {}).items():
        lines.append(f"{k}: {v:.1f}/10")
    for it in diag.items:
        if it["category"] in ("曝光", "色彩", "构图", "清晰度", "水平", "主体", "场景"):
            lines.append(it["text"])
    if diag.composition_rules:
        zh = [COMPOSITION_ZH.get(r, r) for r in diag.composition_rules]
        lines.append(f"构图规则: {', '.join(zh)}")
    lines.append("")
    lines.append("—— 模板教练报告（可补充，勿重复数字）——")
    lines.append(template_text)
    if ref_note:
        lines.append(ref_note)
    lines.append("")
    lines.append("请输出 JSON。")
    return "\n".join(lines)


def parse_vlm_json(text: str) -> dict | None:
    text = text.strip()
    if text.startswith("```"):
        lines = text.split("\n")
        text = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start >= 0 and end > start:
            try:
                return json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                pass
    return None


def format_vlm_json_for_ui(data: dict) -> str:
    if not data:
        return ""
    parts = []
    if data.get("overall"):
        parts.append(f"【整体评价】\n{data['overall']}\n")
    if data.get("highlights"):
        parts.append("【好在哪】")
        for h in data["highlights"]:
            parts.append(f"• {h}")
        parts.append("")
    if data.get("problems"):
        parts.append("【可改进】")
        for p in data["problems"]:
            parts.append(f"• {p}")
        parts.append("")
    if data.get("composition_analysis"):
        parts.append(f"【构图分析】\n{data['composition_analysis']}\n")
    sa = data.get("shooting_advice")
    if isinstance(sa, dict) and sa:
        parts.append("【拍摄建议】")
        for k, v in sa.items():
            if v:
                parts.append(f"• {k}：{v}")
        parts.append("")
    elif isinstance(sa, str) and sa:
        parts.append(f"【拍摄建议】\n{sa}\n")
    if data.get("post_edit_steps"):
        parts.append("【后期步骤】")
        for s in data["post_edit_steps"]:
            parts.append(f"• {s}")
        parts.append("")
    if data.get("reference_what_to_learn"):
        parts.append(f"【参考图学什么】\n{data['reference_what_to_learn']}\n")
    if data.get("next_time_same_scene"):
        parts.append(f"【同场景下次怎么拍】\n{data['next_time_same_scene']}")
    return "\n".join(parts)
