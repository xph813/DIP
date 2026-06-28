"""Coach 会话保存/恢复。"""
from __future__ import annotations

import json
from dataclasses import asdict, is_dataclass
from datetime import datetime
from pathlib import Path

from engine.coach_report import CoachReport
from engine.diagnosis import DiagnosisResult


def _report_to_dict(report: CoachReport | None) -> dict | None:
    if not report:
        return None
    d = asdict(report)
    d["post_actions"] = [
        {
            "action_id": a.action_id,
            "title": a.title,
            "reason": a.reason,
            "category": a.category,
        }
        for a in report.post_actions
    ]
    return d


def _diag_to_dict(diag: DiagnosisResult | None) -> dict | None:
    if not diag:
        return None
    return {
        "aesthetic_score": diag.aesthetic_score,
        "scene_label": diag.scene_label,
        "scene_zh": diag.scene_zh,
        "radar": diag.radar,
        "summary": diag.summary,
        "composition_rules": diag.composition_rules,
    }


def build_session_payload(
    image_path: str,
    result: dict,
    *,
    vlm_text: str = "",
    preview_path: str = "",
    preview_radar: dict | None = None,
    edit_labels: list[str] | None = None,
) -> dict:
    diag = result.get("diagnosis")
    report = result.get("coach_report")
    return {
        "version": 1,
        "saved_at": datetime.now().isoformat(timespec="seconds"),
        "image_path": image_path,
        "preview_path": preview_path,
        "diagnosis": _diag_to_dict(diag),
        "coach_report": _report_to_dict(report),
        "references": [
            {k: r.get(k) for k in ("path", "score", "scene_zh", "ref_type", "same_scene")}
            for r in (result.get("references") or [])
        ],
        "vlm_text": vlm_text,
        "preview_radar": preview_radar or {},
        "edit_history": edit_labels or [],
    }


def save_session(path: str | Path, payload: dict) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return p


def load_session(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))
