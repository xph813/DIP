"""导出教练报告为 Markdown。"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

from engine.coach_report import CoachReport, format_coach_report_text
from engine.diagnosis import DiagnosisResult


def export_markdown(
    image_path: str,
    diag: DiagnosisResult,
    coach_report: CoachReport | None,
    references: list[dict] | None = None,
    vlm_text: str = "",
    *,
    weak_drills: list[str] | None = None,
    rag_tips: list[str] | None = None,
    ref_learn: list[str] | None = None,
) -> str:
    lines = [
        "# AI 摄影 Coach 报告",
        "",
        f"- 图片：`{image_path}`",
        f"- 时间：{datetime.now().strftime('%Y-%m-%d %H:%M')}",
        "",
    ]
    if diag.aesthetic_score is not None:
        lines.append(f"**美学评分**：{diag.aesthetic_score:.2f} / 10")
    if diag.scene_zh:
        lines.append(f"**场景**：{diag.scene_zh}")
    lines.append("")

    if diag.radar:
        lines.append("## 六维雷达")
        for k, v in diag.radar.items():
            lines.append(f"- {k}：{v:.1f}/10")
        lines.append("")

    if coach_report:
        lines.append("## 教练报告")
        lines.append("")
        lines.append(format_coach_report_text(coach_report))
        lines.append("")

    if weak_drills:
        lines.append("## 今日练习（弱项专项）")
        for d in weak_drills:
            lines.append(f"- {d}")
        lines.append("")

    if rag_tips:
        lines.append("## 教程参考")
        for t in rag_tips:
            lines.append(f"- {t}")
        lines.append("")

    if references:
        lines.append("## 参考图")
        for i, r in enumerate(references, 1):
            typ = "同场景" if r.get("ref_type") == "same_scene" else (
                "跨场景灵感" if r.get("ref_type") == "inspire" else r.get("ref_type", "")
            )
            lines.append(
                f"{i}. 美学 {r.get('score', 0):.1f} | {r.get('scene_zh', '')} | {typ} | `{r.get('path', '')}`"
            )
        lines.append("")

    if ref_learn:
        lines.append("## 参考图学什么")
        for b in ref_learn:
            lines.append(f"- {b}")
        lines.append("")

    if vlm_text.strip():
        lines.append("## AI 深度点评")
        lines.append("")
        lines.append(vlm_text.strip())
        lines.append("")

    lines.append("---")
    lines.append("*由 AI 摄影 Coach 生成 · 分析只读，后期需用户确认*")
    return "\n".join(lines)


def save_report(path: str | Path, content: str) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")
    return p
