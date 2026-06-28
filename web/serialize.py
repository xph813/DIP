"""分析结果 → JSON（网页 API 用）。"""
from __future__ import annotations

import base64
from dataclasses import asdict
from pathlib import Path

import cv2

from engine.coach_report import CoachReport, format_coach_report_text
from engine.diagnosis import DiagnosisResult


def _thumb_b64(path: str, size: int = 320) -> str:
    p = Path(path)
    if not p.is_file():
        return ""
    try:
        from dip.image_io import read_bgr
        bgr = read_bgr(p, max_side=size)
        if bgr is None:
            return ""
        _, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return base64.b64encode(buf.tobytes()).decode("ascii")
    except Exception:
        return ""


def bgr_to_b64(bgr, max_side: int = 1280) -> str:
    from dip.image_io import ensure_uint8_bgr, is_blank_bgr, require_valid_bgr

    bgr = ensure_uint8_bgr(require_valid_bgr(bgr, label="预览图"))
    if is_blank_bgr(bgr):
        raise ValueError("预览图为空白，请重试或换用其他改图方式")
    h, w = bgr.shape[:2]
    if max(h, w) > max_side:
        s = max_side / max(h, w)
        bgr = cv2.resize(bgr, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok or buf is None or len(buf) < 64:
        raise ValueError("预览图编码失败")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def b64_to_bgr(data: str):
    import numpy as np
    if not data or not str(data).strip():
        return None
    raw = data.split(",", 1)[-1] if "," in data else data
    try:
        buf = base64.b64decode(raw)
    except Exception:
        return None
    if not buf:
        return None
    arr = np.frombuffer(buf, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None or bgr.size == 0:
        return None
    return bgr


def require_b64_bgr(data: str, *, label: str = "图片") -> np.ndarray:
    from dip.image_io import require_valid_bgr
    bgr = b64_to_bgr(data)
    if bgr is None:
        raise ValueError(f"无法解码{label}，请重新上传并分析")
    return require_valid_bgr(bgr, label=label)


def serialize_refs(refs: list[dict]) -> list[dict]:
    out = []
    for r in refs:
        out.append({
            "path": r.get("path", ""),
            "score": r.get("score"),
            "scene_zh": r.get("scene_zh", ""),
            "same_scene": bool(r.get("same_scene")),
            "ref_type": r.get("ref_type", ""),
            "thumb_b64": _thumb_b64(r.get("path", "")),
        })
    return out


def serialize_analyze_result(result: dict, *, image_path: str = "", filename: str = "") -> dict:
    diag: DiagnosisResult = result["diagnosis"]
    report: CoachReport | None = result.get("coach_report")
    actions = []
    if report:
        for a in report.post_actions[:8]:
            actions.append({
                "title": a.title,
                "reason": a.reason,
                "category": a.category,
                "edit_options": asdict(a.edit_options),
            })
    exif = result.get("exif")
    exif_dict = None
    if exif is not None:
        exif_dict = {
            "summary": exif.summary() if hasattr(exif, "summary") else "",
            "tips": list(getattr(exif, "tips", []) or []),
            "camera": getattr(exif, "camera", None),
        }
    feat = result.get("retrieval_feat")
    feat_list = None
    if feat is not None:
        import numpy as np
        feat_list = np.asarray(feat, dtype=np.float32).tolist()

    return {
        "image_path": image_path,
        "filename": filename or Path(image_path).name,
        "has_model": bool(result.get("has_model")),
        "diagnosis": asdict(diag),
        "radar": dict(diag.radar or {}),
        "aesthetic_score": diag.aesthetic_score,
        "scene_zh": diag.scene_zh or "",
        "scene_label": diag.scene_label,
        "summary": diag.summary,
        "coach_text": format_coach_report_text(report) if report else diag.summary,
        "highlights": list(report.highlights) if report else [],
        "problems": list(report.problems) if report else [],
        "shooting_tips": list(report.shooting_tips) if report else [],
        "weak_drills": list(report.weak_drills) if report else [],
        "rag_tips": list(report.rag_tips) if report else [],
        "reference_learn": list(report.reference_learn) if report else [],
        "exif": exif_dict,
        "references": serialize_refs(result.get("references") or []),
        "actions": actions,
        "composition_rules": result.get("composition_rules") or [],
        "retrieval_feat": feat_list,
        "has_retrieval": feat_list is not None,
    }
