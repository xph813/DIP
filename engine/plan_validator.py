"""硬事实校验：仅核对 RT-DETR 检测结果，不修改 VLM 对意图的理解。"""
from __future__ import annotations

from engine.diagnosis import DiagnosisResult

_OBJECT_ZH = {"cat": "猫", "dog": "狗", "person": "人"}


def detection_classes(diag: DiagnosisResult | None) -> set[str]:
    if not diag:
        return set()
    return {str(d.get("class")) for d in (diag.detections or []) if d.get("class")}


def _crop_from_vlm(vlm_raw: dict) -> tuple[str, bool]:
    target = ""
    pick_smallest = False
    for step in vlm_raw.get("steps") or []:
        if not isinstance(step, dict) or step.get("tool") != "smart_crop":
            continue
        args = step.get("args") or {}
        t = str(args.get("crop_target") or "").strip()
        if t:
            target = t
        pick_smallest = pick_smallest or bool(args.get("pick_smallest"))
    if not target:
        target = str(vlm_raw.get("crop_target") or "").strip()
        pick_smallest = pick_smallest or bool(vlm_raw.get("pick_smallest"))
    return target, pick_smallest


def apply_crop_hints(
    smart_hints: dict,
    vlm_raw: dict | None,
    diag: DiagnosisResult | None,
) -> list[str]:
    """VLM 的 crop_target 与检测列表不符则丢弃（画面里确实没有该物体）。"""
    notes: list[str] = []
    smart_hints["crop_target_class"] = None
    smart_hints["pick_smallest_detection"] = False

    if not vlm_raw:
        return notes

    target, pick_smallest = _crop_from_vlm(vlm_raw)
    if target not in ("cat", "dog", "person"):
        return notes

    detected = detection_classes(diag)
    if diag is not None and (not detected or target not in detected):
        zh = _OBJECT_ZH.get(target, target)
        notes.append(f"画面里没检测到{zh}，改为整体构图优化")
        return notes

    smart_hints["crop_target_class"] = target
    smart_hints["pick_smallest_detection"] = pick_smallest
    return notes
