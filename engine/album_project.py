"""相册 Coach 项目：聚合批量分析。"""
from __future__ import annotations

from collections import Counter
from pathlib import Path

from engine.tutorial_rag import weakest_axis


def build_album_summary(results: list[dict]) -> dict:
    """results: path, aesthetic, scene_zh, summary, radar (optional)"""
    if not results:
        return {}
    ranked = sorted(results, key=lambda r: (r.get("aesthetic") or 0), reverse=True)
    best3 = ranked[:3]
    radars = [r["radar"] for r in results if r.get("radar")]
    weak_axes: Counter[str] = Counter()
    for radar in radars:
        axis, _ = weakest_axis(radar)
        weak_axes[axis] += 1
    common_weak = [a for a, _ in weak_axes.most_common(3)]
    scenes = Counter(r.get("scene_zh", "—") for r in results)
    return {
        "count": len(results),
        "best3": best3,
        "avg_aesthetic": sum(r.get("aesthetic") or 0 for r in results) / len(results),
        "common_weaknesses": common_weak,
        "scene_distribution": dict(scenes),
        "folder_hint": str(Path(results[0]["path"]).parent) if results else "",
    }


def format_album_report(summary: dict) -> str:
    if not summary:
        return ""
    lines = [
        f"# 相册 Coach 项目",
        "",
        f"共 {summary['count']} 张 · 平均美学 {summary.get('avg_aesthetic', 0):.2f}",
        "",
        "## 最佳 3 张",
    ]
    for i, r in enumerate(summary.get("best3", []), 1):
        aes = r.get("aesthetic")
        lines.append(f"{i}. {Path(r['path']).name} — 美学 {aes:.2f}" if aes else f"{i}. {Path(r['path']).name}")
    if summary.get("common_weaknesses"):
        lines.extend(["", "## 全相册共性弱项", ""])
        for w in summary["common_weaknesses"]:
            lines.append(f"- {w}")
    if summary.get("scene_distribution"):
        lines.extend(["", "## 场景分布", ""])
        for s, n in summary["scene_distribution"].items():
            lines.append(f"- {s}: {n} 张")
    return "\n".join(lines)
