"""只读分析核心（AnalyzeWorker / 预览分析共用）。"""
from __future__ import annotations

from pathlib import Path

import cv2
from PIL import Image
from PySide6.QtGui import QImage

from configs.loader import load_config
from dip.image_io import open_pil, read_bgr
from dip.exif_reader import read_exif
from dip.clarity import analyze_clarity
from dip.color_harmony import analyze_color_harmony
from dip.composition import analyze_composition, composition_overlay_info
from dip.exposure import analyze_exposure
from dip.horizon import analyze_horizon
from dip.white_balance import analyze_white_balance
from engine.coach_report import build_coach_report
from engine.diagnosis import build_diagnosis
from engine.suggestion import generate_suggestions
from models.loader import ModelManager


def bgr_to_qimage(bgr) -> QImage:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    return QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()


def analyze_image(
    image_path: str,
    checkpoint: str,
    mgr: ModelManager,
    *,
    skip_retrieval: bool = False,
) -> dict:
    cfg = load_config("default.yaml")
    inf = cfg.get("inference", {})
    paths = cfg["paths"]
    bgr = read_bgr(image_path)
    if bgr is None:
        raise RuntimeError("无法读取图片")
    pil = open_pil(image_path)

    exif_info = read_exif(image_path)

    aesthetic_score = None
    ckpt = Path(checkpoint)
    if ckpt.is_file():
        model = mgr.load_aesthetic(str(ckpt))
        aesthetic_score, _ = model.predict_image(
            pil, mgr.device,
            cfg["model"]["resize_short"], cfg["model"]["input_size"],
        )
        mgr.unload_aesthetic()

    exposure = analyze_exposure(bgr)
    wb = analyze_white_balance(bgr)
    horizon = analyze_horizon(bgr)
    color = analyze_color_harmony(bgr, wb)
    clarity = analyze_clarity(bgr)

    sal_map = None
    if inf.get("use_saliency", True):
        sal_map = mgr.run_saliency(bgr, paths.get("u2net_onnx", ""))
    composition = analyze_composition(bgr, sal_map)
    mgr.unload_saliency()

    composition_rules: list[str] = []
    comp_ckpt = paths.get("composition_checkpoint", "")
    if inf.get("use_composition_head", False) and comp_ckpt and Path(comp_ckpt).is_file():
        rules, _ = mgr.run_composition(
            pil, comp_ckpt, cfg["model"]["resize_short"], cfg["model"]["input_size"],
        )
        composition_rules = rules
        mgr.unload_composition()

    scene: tuple[str, str, float] | None = None
    scene_ckpt = paths.get("scene_checkpoint", "")
    if inf.get("use_scene_head", False) and scene_ckpt and Path(scene_ckpt).is_file():
        scene = mgr.run_scene(
            pil, scene_ckpt, cfg["model"]["resize_short"], cfg["model"]["input_size"],
        )
        mgr.unload_scene()

    detections: list = []
    if inf.get("use_rtdetr", True):
        rtdetr = paths.get("rtdetr_weights", "")
        if rtdetr and Path(rtdetr).is_file():
            raw_dets = mgr.run_detection(bgr, rtdetr)
            from engine.detection_filter import filter_detections
            h, w = bgr.shape[:2]
            detections = filter_detections(
                raw_dets,
                scene_label=scene[0] if scene else None,
                image_wh=(w, h),
            )
        mgr.unload_detection()

    diag = build_diagnosis(
        aesthetic_score, exposure, wb, horizon, color, composition, clarity,
        composition_rules=composition_rules,
        detections=detections,
        scene=scene,
    )
    suggestions = generate_suggestions(diag)
    composition_overlay = composition_overlay_info(
        bgr, sal_map, composition_rules=composition_rules,
    )

    references: list[dict] = []
    retrieval_feat = None
    if not skip_retrieval and inf.get("use_retrieval", True):
        idx = paths.get("faiss_index", "")
        meta = paths.get("faiss_meta", "")
        if meta and Path(meta).is_file() and idx and Path(idx).is_file():
            feat = mgr.extract_retrieval_features(
                pil, bgr, str(ckpt),
                cfg["model"]["resize_short"], cfg["model"]["input_size"],
                paths.get("composition_checkpoint", "") if inf.get("use_composition_head") else "",
            )
            if feat is not None and ckpt.is_file():
                retrieval_feat = feat
                ret_cfg = cfg.get("retrieval", {})
                same_k = int(ret_cfg.get("same_scene_k", 3))
                inspire_k = int(ret_cfg.get("inspire_k", 2))
                primary = (idx, meta)
                secondary = None
                from engine.reference_pick import should_use_user_index
                if should_use_user_index(cfg):
                    ui = paths.get("user_faiss_index", "")
                    um = paths.get("user_faiss_meta", "")
                    if ui and um and Path(ui).is_file() and Path(um).is_file():
                        secondary = (ui, um)
                from engine.retrieval import FaissRetriever
                references = FaissRetriever(*primary).search_from_paths(
                    primary, secondary, feat,
                    same_k=same_k, inspire_k=inspire_k,
                    exclude_path=image_path,
                    scene_label=diag.scene_label,
                    composition_rules=composition_rules,
                )

    coach_report = build_coach_report(
        diag, references,
        exif_tips=exif_info.tips,
        exif_summary=exif_info.summary(),
    )

    return {
        "diagnosis": diag,
        "suggestions": suggestions,
        "coach_report": coach_report,
        "composition_overlay": composition_overlay,
        "composition_rules": composition_rules,
        "references": references,
        "retrieval_feat": retrieval_feat,
        "original_qimage": bgr_to_qimage(bgr),
        "has_model": ckpt.is_file(),
        "exif": exif_info,
    }
