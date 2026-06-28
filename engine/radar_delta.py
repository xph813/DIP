"""雷达前后对比。"""
from __future__ import annotations

from engine.radar import RADAR_AXES


def format_radar_delta(before: dict[str, float], after: dict[str, float]) -> str:
    if not before or not after:
        return ""
    parts: list[str] = []
    for axis in RADAR_AXES:
        b = float(before.get(axis, 0))
        a = float(after.get(axis, 0))
        d = a - b
        if abs(d) < 0.05:
            continue
        sign = "+" if d >= 0 else ""
        parts.append(f"{axis}{sign}{d:.1f}")
    return " · ".join(parts) if parts else "各维度变化很小"


def radar_improved(before: dict[str, float], after: dict[str, float]) -> bool:
    if not before or not after:
        return False
    avg_b = sum(float(before.get(k, 5)) for k in RADAR_AXES) / len(RADAR_AXES)
    avg_a = sum(float(after.get(k, 5)) for k in RADAR_AXES) / len(RADAR_AXES)
    return avg_a > avg_b + 0.1
