"""构图裁切：多候选生成 + Swin 美学选优。"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from engine.aesthetic_scorer import AestheticScorer


@dataclass
class CropCandidate:
    x1: int
    y1: int
    x2: int
    y2: int
    label: str
    source: str


@dataclass
class SmartCropResult:
    bgr: np.ndarray
    label: str
    score_before: float
    score_after: float
    n_candidates: int
    picked: CropCandidate


def _clamp_rect(x1: int, y1: int, x2: int, y2: int, w: int, h: int) -> tuple[int, int, int, int]:
    x1, x2 = max(0, min(x1, x2)), min(w, max(x1, x2))
    y1, y2 = max(0, min(y1, y2)), min(h, max(y1, y2))
    if x2 - x1 < 32:
        cx = (x1 + x2) // 2
        x1, x2 = max(0, cx - 16), min(w, cx + 16)
    if y2 - y1 < 32:
        cy = (y1 + y2) // 2
        y1, y2 = max(0, cy - 16), min(h, cy + 16)
    return x1, y1, x2, y2


def _rect_from_center(cx: float, cy: float, rw: int, rh: int, w: int, h: int) -> tuple[int, int, int, int]:
    x1 = int(round(cx - rw / 2))
    y1 = int(round(cy - rh / 2))
    return _clamp_rect(x1, y1, x1 + rw, y1 + rh, w, h)


def _bbox_with_pad(bbox: list[float], w: int, h: int, pad: float) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = bbox
    bw, bh = x2 - x1, y2 - y1
    return _clamp_rect(
        int(x1 - bw * pad), int(y1 - bh * pad),
        int(x2 + bw * pad), int(y2 + bh * pad), w, h,
    )


def _iou(a: CropCandidate, b: CropCandidate) -> float:
    ix1, iy1 = max(a.x1, b.x1), max(a.y1, b.y1)
    ix2, iy2 = min(a.x2, b.x2), min(a.y2, b.y2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    area_a = (a.x2 - a.x1) * (a.y2 - a.y1)
    area_b = (b.x2 - b.x1) * (b.y2 - b.y1)
    return inter / max(1.0, area_a + area_b - inter)


def _dedupe(candidates: list[CropCandidate], iou_thresh: float = 0.88) -> list[CropCandidate]:
    kept: list[CropCandidate] = []
    for c in candidates:
        if any(_iou(c, k) > iou_thresh for k in kept):
            continue
        kept.append(c)
    return kept


def generate_crop_candidates(
    bgr: np.ndarray,
    *,
    composition: dict | None = None,
    detections: list[dict] | None = None,
    max_candidates: int = 28,
) -> list[CropCandidate]:
    h, w = bgr.shape[:2]
    comp = composition or {}
    cx = float(comp.get("centroid_x", 0.5)) * w
    cy = float(comp.get("centroid_y", 0.5)) * h
    out: list[CropCandidate] = []

    for det in detections or []:
        bbox = det.get("bbox")
        if not bbox:
            continue
        label = det.get("label_zh") or det.get("class") or "主体"
        for pad in (0.12, 0.22, 0.35):
            x1, y1, x2, y2 = _bbox_with_pad(bbox, w, h, pad)
            out.append(CropCandidate(x1, y1, x2, y2, f"检测框·{label}", "detection"))

    aspects = [(1.0, "1:1"), (4 / 3, "4:3"), (3 / 4, "3:4"), (16 / 9, "16:9")]
    for scale in (0.55, 0.68, 0.82, 0.92):
        for asp, asp_label in aspects:
            rw = int(w * scale)
            rh = int(rw / asp)
            if rh > h * 0.98:
                rh = int(h * scale)
                rw = int(rh * asp)
            x1, y1, x2, y2 = _rect_from_center(cx, cy, rw, rh, w, h)
            out.append(CropCandidate(
                x1, y1, x2, y2,
                f"主体居中 {asp_label} ({int(scale * 100)}%)",
                "saliency",
            ))

    tx_pts = [w / 3, 2 * w / 3]
    ty_pts = [h / 3, 2 * h / 3]
    for tx in tx_pts:
        for ty in ty_pts:
            for scale in (0.72, 0.86):
                rw, rh = int(w * scale), int(h * scale)
                shift_x, shift_y = tx - cx, ty - cy
                ncx, ncy = cx + shift_x * 0.55, cy + shift_y * 0.55
                x1, y1, x2, y2 = _rect_from_center(ncx, ncy, rw, rh, w, h)
                out.append(CropCandidate(x1, y1, x2, y2, "三分法对齐", "thirds"))

    for ratio in (0.75, 0.88, 0.95):
        nh, nw = int(h * ratio), int(w * ratio)
        y0, x0 = (h - nh) // 2, (w - nw) // 2
        out.append(CropCandidate(
            x0, y0, x0 + nw, y0 + nh,
            f"中心保留 {int(ratio * 100)}%", "center",
        ))

    out = _dedupe(out)
    return out[:max_candidates]


def _apply_candidate(bgr: np.ndarray, c: CropCandidate) -> np.ndarray | None:
    from dip.image_io import is_valid_bgr
    crop = bgr[c.y1:c.y2, c.x1:c.x2].copy()
    if not is_valid_bgr(crop):
        return None
    return crop


def smart_crop_search(
    bgr: np.ndarray,
    scorer: AestheticScorer,
    *,
    composition: dict | None = None,
    detections: list[dict] | None = None,
    pick_smallest_detection: bool = False,
    target_class: str | None = None,
) -> SmartCropResult | None:
    """在候选裁切中按 Swin 美学分选最优。"""
    dets = list(detections or [])
    if pick_smallest_detection and target_class and dets:
        matching = [d for d in dets if d.get("class") == target_class]
        if matching:
            def _area(d: dict) -> float:
                x1, y1, x2, y2 = d["bbox"]
                return max(0.0, x2 - x1) * max(0.0, y2 - y1)
            dets = [min(matching, key=_area)]

    candidates = generate_crop_candidates(bgr, composition=composition, detections=dets)
    if not candidates:
        return None

    score_before = scorer.score_bgr(bgr)
    pairs: list[tuple[float, CropCandidate, np.ndarray]] = []
    for c in candidates:
        img = _apply_candidate(bgr, c)
        if img is None:
            continue
        sc = scorer.score_bgr(img)
        pairs.append((sc, c, img))
    if not pairs:
        return None

    best_i = int(np.argmax([p[0] for p in pairs]))
    sc, best, img = pairs[best_i]
    return SmartCropResult(
        bgr=img,
        label=best.label,
        score_before=score_before,
        score_after=float(sc),
        n_candidates=len(candidates),
        picked=best,
    )


def smart_crop_search_topk(
    bgr: np.ndarray,
    scorer: AestheticScorer,
    *,
    top_k: int = 3,
    composition: dict | None = None,
    detections: list[dict] | None = None,
    pick_smallest_detection: bool = False,
    target_class: str | None = None,
) -> list[SmartCropResult]:
    dets = list(detections or [])
    if pick_smallest_detection and target_class and dets:
        matching = [d for d in dets if d.get("class") == target_class]
        if matching:
            def _area(d: dict) -> float:
                x1, y1, x2, y2 = d["bbox"]
                return max(0.0, x2 - x1) * max(0.0, y2 - y1)
            dets = [min(matching, key=_area)]

    candidates = generate_crop_candidates(bgr, composition=composition, detections=dets)
    if target_class:
        det_only = [c for c in candidates if c.source == "detection"]
        if det_only:
            candidates = det_only + [c for c in candidates if c.source != "detection"][:6]
    if not candidates:
        return []

    score_before = scorer.score_bgr(bgr)
    pairs: list[tuple[float, CropCandidate, np.ndarray]] = []
    for c in candidates:
        img = _apply_candidate(bgr, c)
        if img is None:
            continue
        sc = scorer.score_bgr(img)
        pairs.append((sc, c, img))
    if not pairs:
        return []

    ranked = sorted(pairs, key=lambda x: x[0], reverse=True)
    out: list[SmartCropResult] = []
    seen_rects: set[tuple[int, int, int, int]] = set()
    for sc, cand, img in ranked:
        key = (cand.x1, cand.y1, cand.x2, cand.y2)
        if key in seen_rects:
            continue
        seen_rects.add(key)
        out.append(SmartCropResult(
            bgr=img,
            label=cand.label,
            score_before=score_before,
            score_after=float(sc),
            n_candidates=len(candidates),
            picked=cand,
        ))
        if len(out) >= top_k:
            break
    return out


def format_crop_step(result: SmartCropResult) -> str:
    delta = result.score_after - result.score_before
    sign = "+" if delta >= 0 else ""
    return (
        f"智能裁切（{result.label}，试 {result.n_candidates} 种）"
        f" · 美学 {result.score_before:.2f}→{result.score_after:.2f}（{sign}{delta:.2f}）"
    )
