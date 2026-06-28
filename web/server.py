"""AI 摄影 Coach — FastAPI 网页服务（完整功能）。"""
from __future__ import annotations

import asyncio
import tempfile
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from configs.loader import load_config
from dip.image_io import is_image, read_bgr
from dip.preset_lut import load_preset_names
from engine.album_project import build_album_summary, format_album_report
from engine.analyze_core import analyze_image
from engine.coach_report import CoachReport
from engine.diagnosis import DiagnosisResult
from engine.edit_pipeline import EditOptions, SmartEditContext, apply_edits
from engine.edit_recipe import EditRecipe, apply_recipe
from engine.export_report import export_markdown
from engine.radar_delta import format_radar_delta, radar_improved
from engine.xmp_export import write_xmp_sidecar
from models.loader import ModelManager
from web.serialize import b64_to_bgr, bgr_to_b64, require_b64_bgr, serialize_analyze_result, serialize_refs

STATIC = Path(__file__).resolve().parent / "static"
_executor = ThreadPoolExecutor(max_workers=1)
_mgr = ModelManager()
_upload_dir = Path(tempfile.gettempdir()) / "coach_web_uploads"
_upload_dir.mkdir(exist_ok=True)
_paths: dict[str, str] = {}

app = FastAPI(title="AI 摄影 Coach Web", version="2.0")
app.mount("/static", StaticFiles(directory=str(STATIC)), name="static")


def _checkpoint() -> str:
    cfg = load_config("default.yaml")
    return str(Path(cfg["project_root"]) / cfg["inference"]["checkpoint"])


async def _run(fn, *args):
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(_executor, fn, *args)


def _save_upload(data: bytes, filename: str) -> tuple[str, Path]:
    suffix = Path(filename).suffix.lower() or ".jpg"
    uid = uuid.uuid4().hex[:12]
    dest = _upload_dir / f"{uid}{suffix}"
    dest.write_bytes(data)
    _paths[uid] = str(dest)
    return uid, dest


def _run_analyze(image_path: str, filename: str = "") -> dict:
    result = analyze_image(image_path, _checkpoint(), _mgr)
    bgr = read_bgr(image_path, max_side=1600)
    payload = serialize_analyze_result(result, image_path=image_path, filename=filename)
    if bgr is not None:
        payload["preview_b64"] = bgr_to_b64(bgr)
        payload["original_b64"] = payload["preview_b64"]
    return payload


def _run_refresh_refs(body: dict) -> dict:
    feat = np.array(body["retrieval_feat"], dtype=np.float32)
    cfg = load_config("default.yaml")
    paths = cfg["paths"]
    ret_cfg = cfg.get("retrieval", {})
    from engine.retrieval import FaissRetriever
    primary = (paths["faiss_index"], paths["faiss_meta"])
    secondary = None
    from engine.reference_pick import should_use_user_index
    if should_use_user_index(cfg):
        ui, um = paths.get("user_faiss_index", ""), paths.get("user_faiss_meta", "")
        if ui and um and Path(ui).is_file() and Path(um).is_file():
            secondary = (ui, um)
    refs = FaissRetriever(*primary).search_from_paths(
        primary, secondary, feat,
        same_k=int(ret_cfg.get("same_scene_k", 3)),
        inspire_k=int(ret_cfg.get("inspire_k", 2)),
        exclude_path=body.get("image_path", ""),
        exclude_paths=set(body.get("exclude_paths") or []),
        scene_label=body.get("scene_label"),
        composition_rules=body.get("composition_rules") or [],
        pool=160,
    )
    return {"references": serialize_refs(refs)}


def _diag_from_dict(d: dict | None) -> DiagnosisResult | None:
    if not d:
        return None
    return DiagnosisResult(**{
        k: v for k, v in d.items()
        if k in DiagnosisResult.__dataclass_fields__
    })


def _smart_ctx(
    opts: EditOptions,
    smart_hints: dict | None = None,
    reference_path: str = "",
    diag: DiagnosisResult | None = None,
) -> SmartEditContext:
    hints = smart_hints or {}
    ctx = SmartEditContext(
        reference_path=reference_path or opts.reference_path,
        pick_smallest_detection=bool(hints.get("pick_smallest_detection")),
        crop_target_class=hints.get("crop_target_class"),
        diagnosis=diag,
    )
    return ctx


def _needs_ctx(opts: EditOptions) -> bool:
    return bool(
        opts.smart_crop or opts.smart_grade or opts.greedy_optimize
        or opts.use_lut3d or opts.use_generative
    )


def _run_edit(image_b64: str, opts: dict, diagnosis: dict | None = None) -> dict:
    bgr = require_b64_bgr(image_b64)
    options = EditOptions(**{k: v for k, v in opts.items() if k in EditOptions.__dataclass_fields__})
    diag = _diag_from_dict(diagnosis or {})
    if diag:
        if not options.composition:
            options.composition = dict(diag.composition or {})
        if not options.detections:
            options.detections = list(diag.detections or [])
    ctx = _smart_ctx(options, diagnosis=diag) if _needs_ctx(options) else None
    if ctx is None and diag:
        ctx = SmartEditContext(diagnosis=diag)
    out, steps = apply_edits(bgr, options, ctx)
    return {"preview_b64": bgr_to_b64(out), "steps": steps}


def _serialize_previews(previews) -> list[dict]:
    from dip.image_io import is_valid_bgr
    from engine.edit_preview import EditPreviewItem
    out = []
    for p in previews:
        if not is_valid_bgr(p.preview_bgr):
            continue
        try:
            preview_b64 = bgr_to_b64(p.preview_bgr, max_side=480)
        except ValueError:
            continue
        out.append({
            "label": p.label,
            "preview_b64": preview_b64,
            "score": round(float(p.score), 3),
            "score_before": round(float(p.score_before), 3),
            "score_delta": round(float(p.score_delta), 3),
            "steps": p.steps,
            "edit_options": p.edit_options,
            "rank": p.rank,
        })
    return out


def _run_ai_edit(
    image_b64: str,
    goal: str,
    diagnosis: dict,
    reference_path: str = "",
    upload_id: str = "",
    preview_only: bool = True,
    top_k: int = 3,
) -> dict:
    from engine.ai_edit_coach import plan_from_goal
    from engine.aesthetic_scorer import scorer_from_config
    from engine.edit_preview import build_edit_previews

    bgr = require_b64_bgr(image_b64)
    diag = _diag_from_dict(diagnosis)
    image_path = _paths.get(upload_id, "")
    tmp_path = ""
    if not image_path or not Path(image_path).is_file():
        fd, tmp_path = tempfile.mkstemp(suffix=".jpg", prefix="coach_ai_")
        import os
        os.close(fd)
        cv2.imwrite(tmp_path, bgr)
        image_path = tmp_path
    try:
        opts, summary, bullets, smart_hints = plan_from_goal(
            goal, diag, reference_path=reference_path,
            image_path=image_path, use_vlm=True,
        )
        ctx = _smart_ctx(opts, smart_hints, reference_path, diag)
        scorer = scorer_from_config()
        tool_steps = getattr(opts, "tool_steps", None) or smart_hints.get("tool_steps") or []
        from engine.edit_tools import steps_need_preview_variants
        from engine.plan_execute import resolve_primary
        use_previews = preview_only and (
            bool(tool_steps)
            or resolve_primary(opts) in (
                "straighten", "smart_crop", "smart_grade", "composite",
                "greedy", "lut3d", "generative", "rotate",
            )
        )
        if use_previews and scorer is not None:
            previews = build_edit_previews(bgr, opts, ctx, scorer, diag, top_k=top_k)
            scorer.close()
            if previews:
                return {
                    "preview_only": True,
                    "previews": _serialize_previews(previews),
                    "summary": summary,
                    "bullets": bullets,
                    "planner_source": smart_hints.get("planner_source", "fallback"),
                    "vlm_plan": smart_hints.get("vlm_plan"),
                    "vlm_plan_detail": smart_hints.get("vlm_plan_detail"),
                    "reconciled": smart_hints.get("reconciled", False),
                    "edit_options": {k: v for k, v in opts.__dict__.items()},
                    "label": goal[:24],
                }
        if scorer is not None:
            scorer.close()
        out, steps = apply_edits(bgr, opts, ctx)
        return {
            "preview_only": False,
            "preview_b64": bgr_to_b64(out),
            "previews": [],
            "steps": steps,
            "summary": summary,
            "bullets": bullets,
            "planner_source": smart_hints.get("planner_source", "rules"),
            "edit_options": {k: v for k, v in opts.__dict__.items()},
            "label": goal[:24],
        }
    finally:
        if tmp_path:
            Path(tmp_path).unlink(missing_ok=True)


def _run_edit_previews(
    image_b64: str,
    opts: dict,
    diagnosis: dict | None = None,
    top_k: int = 3,
) -> dict:
    from engine.aesthetic_scorer import scorer_from_config
    from engine.edit_preview import build_edit_previews

    bgr = require_b64_bgr(image_b64)
    options = EditOptions(**{k: v for k, v in opts.items() if k in EditOptions.__dataclass_fields__})
    diag = _diag_from_dict(diagnosis or {})
    if diag:
        if not options.composition:
            options.composition = dict(diag.composition or {})
        if not options.detections:
            options.detections = list(diag.detections or [])
    ctx = _smart_ctx(options, diagnosis=diag)
    scorer = scorer_from_config()
    if scorer is None:
        out, steps = apply_edits(bgr, options, ctx)
        return {
            "preview_only": False,
            "previews": [],
            "preview_b64": bgr_to_b64(out),
            "steps": steps,
        }
    previews = build_edit_previews(bgr, options, ctx, scorer, diag, top_k=top_k)
    scorer.close()
    return {"preview_only": True, "previews": _serialize_previews(previews)}


def _run_recipe(image_b64: str, recipe_dict: dict) -> dict:
    bgr = require_b64_bgr(image_b64)
    recipe = EditRecipe.from_dict(recipe_dict)
    out, steps = apply_recipe(bgr, recipe)
    return {"preview_b64": bgr_to_b64(out), "steps": steps, "name": recipe.name}


def _run_score(image_b64: str) -> dict:
    from PIL import Image
    bgr = require_b64_bgr(image_b64)
    ckpt = Path(_checkpoint())
    if not ckpt.is_file():
        return {"score": None}
    pil = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cfg = load_config("default.yaml")
    model = _mgr.load_aesthetic(str(ckpt))
    score, _ = model.predict_image(
        pil, _mgr.device, cfg["model"]["resize_short"], cfg["model"]["input_size"],
    )
    _mgr.unload_aesthetic()
    return {"score": float(score)}


def _run_preview_analyze(image_b64: str) -> dict:
    bgr = require_b64_bgr(image_b64)
    fd, tmp = tempfile.mkstemp(suffix=".jpg", prefix="coach_web_prev_")
    import os
    os.close(fd)
    try:
        cv2.imwrite(tmp, bgr)
        result = analyze_image(tmp, _checkpoint(), _mgr, skip_retrieval=True)
        diag = result["diagnosis"]
        return {
            "radar": dict(diag.radar or {}),
            "aesthetic_score": diag.aesthetic_score,
            "summary": diag.summary[:120],
        }
    finally:
        Path(tmp).unlink(missing_ok=True)


def _run_vlm(upload_id: str, payload: dict) -> dict:
    path = _paths.get(upload_id)
    if not path or not Path(path).is_file():
        raise ValueError("原图不存在，请重新上传")
    from engine.vlm_prompt import build_vlm_prompt, format_vlm_json_for_ui, parse_vlm_json
    from models.vlm import QwenVLCoach
    cfg = load_config("default.yaml")
    inf = cfg.get("inference", {})
    if not inf.get("use_vlm", True):
        raise RuntimeError("VLM 已在配置中关闭")
    vlm_dir = Path(cfg["paths"]["qwen_vl"])
    if not vlm_dir.is_dir():
        raise RuntimeError(f"未找到 Qwen 权重: {vlm_dir}")
    diag_d = payload.get("diagnosis") or {}
    diag = DiagnosisResult(**{k: v for k, v in diag_d.items() if k in DiagnosisResult.__dataclass_fields__})
    refs = payload.get("references") or []
    coach = QwenVLCoach(vlm_dir, load_4bit=inf.get("vlm_4bit", True))
    try:
        prompt = build_vlm_prompt(diag, None, refs)
        ref_path = refs[0]["path"] if refs and Path(refs[0].get("path", "")).is_file() else None
        raw = coach.generate(path, prompt, ref_path=ref_path)
        parsed = parse_vlm_json(raw)
        text = format_vlm_json_for_ui(parsed) if parsed else raw
        return {"text": text}
    finally:
        coach.close()


def _run_batch(paths: list[str]) -> list[dict]:
    results = []
    for p in paths:
        try:
            payload = _run_analyze(p, Path(p).name)
            results.append({
                "path": p,
                "filename": Path(p).name,
                "aesthetic": payload.get("aesthetic_score"),
                "scene_zh": payload.get("scene_zh", "—"),
                "summary": (payload.get("summary") or "")[:80],
                "radar": payload.get("radar") or {},
            })
        except Exception:
            continue
    results.sort(key=lambda x: (x.get("aesthetic") or 0), reverse=True)
    return results


class EditBody(BaseModel):
    image_b64: str
    edit_options: dict[str, Any] = Field(default_factory=dict)
    diagnosis: dict[str, Any] = Field(default_factory=dict)


class RecipeBody(BaseModel):
    image_b64: str
    recipe: dict[str, Any]


class RefreshRefsBody(BaseModel):
    retrieval_feat: list[float]
    scene_label: str | None = None
    composition_rules: list[str] = Field(default_factory=list)
    exclude_paths: list[str] = Field(default_factory=list)
    image_path: str = ""


class RadarCompareBody(BaseModel):
    radar_before: dict[str, float]
    radar_after: dict[str, float]
    aesthetic_before: float | None = None
    aesthetic_after: float | None = None


class ExportMdBody(BaseModel):
    filename: str = "photo.jpg"
    diagnosis: dict[str, Any]
    coach_text: str = ""
    references: list[dict] = Field(default_factory=list)
    vlm_text: str = ""
    weak_drills: list[str] = Field(default_factory=list)


class XmpBody(BaseModel):
    upload_id: str
    aesthetic: float | None = None
    scene_zh: str = ""
    coach_summary: str = ""
    recipe_name: str = ""
    radar: dict[str, float] = Field(default_factory=dict)


class AiEditBody(BaseModel):
    image_b64: str
    goal: str
    diagnosis: dict[str, Any] = Field(default_factory=dict)
    reference_path: str = ""
    upload_id: str = ""
    preview_only: bool = True
    top_k: int = 3


class GenerativeBody(BaseModel):
    image_b64: str
    instruction: str = "cinematic color grading"
    diagnosis: dict[str, Any] = Field(default_factory=dict)


class DevelopBody(BaseModel):
    image_b64: str
    params: dict[str, Any] = Field(default_factory=dict)


class ApplyReferenceBody(BaseModel):
    image_b64: str
    reference_path: str
    diagnosis: dict[str, Any] = Field(default_factory=dict)
    top_k: int = 3


class VlmBody(BaseModel):
    upload_id: str
    diagnosis: dict[str, Any]
    references: list[dict] = Field(default_factory=list)


@app.get("/")
async def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/health")
async def health():
    ckpt = Path(_checkpoint())
    return {"ok": True, "checkpoint": str(ckpt), "model_ready": ckpt.is_file()}


@app.get("/api/presets")
async def presets():
    return {"presets": load_preset_names()}


@app.post("/api/analyze")
async def analyze(file: UploadFile = File(...)):
    if not file.filename or not is_image(file.filename):
        raise HTTPException(400, "无效文件")
    data = await file.read()
    if len(data) > 120 * 1024 * 1024:
        raise HTTPException(400, "文件过大")
    uid, dest = _save_upload(data, file.filename)
    try:
        payload = await _run(_run_analyze, str(dest), file.filename)
        payload["upload_id"] = uid
        return payload
    except Exception as e:
        raise HTTPException(500, str(e)) from e


@app.post("/api/batch")
async def batch_analyze(files: list[UploadFile] = File(...)):
    paths = []
    for f in files[:50]:
        if f.filename and is_image(f.filename):
            data = await f.read()
            _, dest = _save_upload(data, f.filename)
            paths.append(str(dest))
    if not paths:
        raise HTTPException(400, "没有有效图片")
    results = await _run(_run_batch, paths)
    summary = build_album_summary(results)
    return {"results": results, "album_text": format_album_report(summary), "album": summary}


@app.post("/api/compare")
async def compare_shots(files: list[UploadFile] = File(...)):
    if len(files) < 2:
        raise HTTPException(400, "请至少 2 张")
    items = []
    for f in files[:3]:
        if not f.filename:
            continue
        data = await f.read()
        _, dest = _save_upload(data, f.filename)
        payload = await _run(_run_analyze, str(dest), f.filename)
        items.append({
            "filename": f.filename,
            "aesthetic_score": payload.get("aesthetic_score"),
            "radar": payload.get("radar") or {},
            "preview_b64": payload.get("preview_b64", ""),
            "summary": payload.get("summary", "")[:60],
        })
    items.sort(key=lambda x: (x.get("aesthetic_score") or 0), reverse=True)
    return {"items": items}


@app.post("/api/refresh-refs")
async def refresh_refs(body: RefreshRefsBody):
    if not body.retrieval_feat:
        raise HTTPException(400, "无检索特征")
    try:
        return await _run(_run_refresh_refs, body.model_dump())
    except Exception as e:
        raise HTTPException(500, str(e)) from e


@app.post("/api/edit")
async def edit_image(body: EditBody):
    try:
        return await _run(_run_edit, body.image_b64, body.edit_options, body.diagnosis)
    except Exception as e:
        raise HTTPException(500, str(e)) from e


def _run_develop_preview(image_b64: str, params: dict) -> dict:
    from dip.lr_curve import CURVE_CHANNEL_KEYS, compute_histogram
    from dip.lr_develop import apply_develop
    from engine.lr_catalog import DEVELOP_PARAMS

    bgr = require_b64_bgr(image_b64)
    clean = {k: params[k] for k in DEVELOP_PARAMS if k in params}
    for ck in CURVE_CHANNEL_KEYS:
        if params.get(ck):
            clean[ck] = params[ck]
    out, steps = apply_develop(bgr, clean)
    return {
        "preview_b64": bgr_to_b64(out),
        "steps": steps,
        "params": clean,
        "histogram": compute_histogram(out),
    }


def _develop_slider_schema() -> dict:
    from engine.lr_catalog import DEVELOP_PARAMS

    def _s(min_v=-100, max_v=100, step=1):
        return {"min": min_v, "max": max_v, "step": step}

    def _item(key, label, **kw):
        return {"key": key, "label": label, **(_s(**kw) if kw else _s())}

    hsl_hue = [
        _item(f"hsl_hue_{c}", f"{zh} · 色相")
        for c, zh in (
            ("red", "红"), ("orange", "橙"), ("yellow", "黄"), ("green", "绿"),
            ("aqua", "青"), ("blue", "蓝"), ("purple", "紫"), ("magenta", "洋红"),
        )
    ]
    hsl_sat = [
        _item(f"hsl_sat_{c}", f"{zh} · 饱和")
        for c, zh in (
            ("red", "红"), ("orange", "橙"), ("yellow", "黄"), ("green", "绿"),
            ("aqua", "青"), ("blue", "蓝"), ("purple", "紫"), ("magenta", "洋红"),
        )
    ]
    hsl_lum = [
        _item(f"hsl_lum_{c}", f"{zh} · 明度")
        for c, zh in (
            ("red", "红"), ("orange", "橙"), ("yellow", "黄"), ("green", "绿"),
            ("aqua", "青"), ("blue", "蓝"), ("purple", "紫"), ("magenta", "洋红"),
        )
    ]
    bw_mix = [
        _item(f"bw_{c}", zh)
        for c, zh in (
            ("red", "红"), ("orange", "橙"), ("yellow", "黄"), ("green", "绿"),
            ("aqua", "青"), ("blue", "蓝"), ("purple", "紫"), ("magenta", "洋红"),
        )
    ]

    sections = [
        {
            "title": "基本",
            "items": [
                _item("exposure", "曝光", min_v=-3, max_v=3, step=0.05),
                _item("contrast", "对比度"),
            ],
        },
        {
            "title": "参数曲线",
            "defaultOpen": True,
            "items": [
                _item("highlights", "高光"),
                _item("shadows", "阴影"),
                _item("whites", "白色"),
                _item("blacks", "黑色"),
                _item("lights", "亮调"),
                _item("darks", "暗调"),
            ],
        },
        {
            "title": "色调曲线 · 点曲线 / 直方图",
            "type": "curve_editor",
            "defaultOpen": True,
            "items": [],
        },
        {
            "title": "白平衡",
            "type": "wb_panel",
            "defaultOpen": True,
            "items": [
                _item("temperature", "色温"),
                _item("tint", "色调"),
            ],
        },
        {
            "title": "黑白",
            "type": "toggle",
            "key": "treatment_bw",
            "label": "启用黑白模式",
            "defaultOpen": False,
            "items": bw_mix,
        },
        {
            "title": "HSL · 色相",
            "defaultOpen": False,
            "items": hsl_hue,
        },
        {
            "title": "HSL · 饱和度",
            "defaultOpen": False,
            "items": hsl_sat,
        },
        {
            "title": "HSL · 明亮度",
            "defaultOpen": False,
            "items": hsl_lum,
        },
        {
            "title": "颜色分级 · 阴影",
            "items": [
                _item("cg_shadow_hue", "色相"),
                _item("cg_shadow_sat", "饱和"),
                _item("cg_shadow_lum", "明度"),
            ],
        },
        {
            "title": "颜色分级 · 中间调",
            "items": [
                _item("cg_mid_hue", "色相"),
                _item("cg_mid_sat", "饱和"),
                _item("cg_mid_lum", "明度"),
            ],
        },
        {
            "title": "颜色分级 · 高光",
            "items": [
                _item("cg_high_hue", "色相"),
                _item("cg_high_sat", "饱和"),
                _item("cg_high_lum", "明度"),
            ],
        },
        {
            "title": "颜色分级 · 全局",
            "items": [
                _item("cg_balance", "平衡"),
                _item("cg_blending", "混合", min_v=0, max_v=100),
            ],
        },
        {
            "title": "色彩",
            "items": [
                _item("vibrance", "自然饱和"),
                _item("saturation", "饱和度"),
            ],
        },
        {
            "title": "细节 · 局部",
            "items": [
                _item("clarity", "清晰度"),
                _item("dehaze", "去朦胧"),
                _item("texture", "纹理"),
            ],
        },
        {
            "title": "细节 · 锐化",
            "items": [
                _item("sharpen", "数量"),
                _item("sharpen_radius", "半径", min_v=0, max_v=100),
                _item("sharpen_detail", "细节", min_v=0, max_v=100),
                _item("sharpen_masking", "蒙版", min_v=0, max_v=100),
            ],
        },
        {
            "title": "细节 · 降噪",
            "items": [
                _item("noise_reduction", "亮度"),
                _item("nr_luminance_detail", "亮度细节", min_v=0, max_v=100),
                _item("nr_luminance_contrast", "亮度对比", min_v=0, max_v=100),
                _item("nr_color", "色彩", min_v=0, max_v=100),
                _item("nr_color_detail", "色彩细节", min_v=0, max_v=100),
                _item("nr_color_smoothness", "色彩平滑", min_v=0, max_v=100),
            ],
        },
        {
            "title": "效果",
            "items": [
                _item("vignette", "暗角"),
                _item("grain", "颗粒", min_v=0, max_v=100),
            ],
        },
        {"title": "镜头校正", "coming_soon": True, "note": "畸变 · 暗角校正 · 色差"},
        {"title": "变换", "coming_soon": True, "note": "垂直 · 水平 · 透视 · 旋转裁切"},
        {"title": "校准", "coming_soon": True, "note": "相机配置文件 · 三原色校准"},
        {"title": "局部调整", "coming_soon": True, "note": "径向 · 线性 · 画笔蒙版"},
    ]
    return {"sections": sections, "descriptions": DEVELOP_PARAMS}


def _run_lut3d_api(image_b64: str) -> dict:
    from engine.edit_pipeline import _run_lut3d
    bgr = require_b64_bgr(image_b64)
    out, steps, rep = _run_lut3d(bgr)
    return {
        "preview_b64": bgr_to_b64(out),
        "steps": steps,
        "develop_report": rep,
        "summary": rep.get("text", ""),
    }


def _run_apply_reference(image_b64: str, reference_path: str, diagnosis: dict, top_k: int = 3) -> dict:
    from dataclasses import asdict
    from engine.reference_apply import apply_reference_style

    bgr = require_b64_bgr(image_b64)
    diag = _diag_from_dict(diagnosis)
    items, summary, lead_rep = apply_reference_style(bgr, reference_path, diag, top_k=top_k)
    if not items:
        return {
            "preview_only": True,
            "previews": [],
            "summary": summary[0] if summary else "无可用方案",
            "develop_report": lead_rep,
        }
    previews = []
    for p in items:
        opts = p["edit_options"]
        previews.append({
            "label": p["label"],
            "preview_b64": bgr_to_b64(p["bgr"]),
            "score": p["score"],
            "score_before": p["score_before"],
            "score_delta": p["score_delta"],
            "steps": p["steps"],
            "edit_options": asdict(opts) if hasattr(opts, "__dataclass_fields__") else opts,
            "develop_report": p.get("develop_report"),
        })
    return {
        "preview_only": True,
        "previews": previews,
        "summary": "；".join(summary) + f" · 共 {len(previews)} 个方案，请点击参考图或预览选择",
        "develop_report": lead_rep,
    }


def _run_pix2pix_api(image_b64: str, instruction: str) -> dict:
    bgr = require_b64_bgr(image_b64)
    opts = EditOptions(use_generative=True, instruction=instruction)
    out, steps = apply_edits(bgr, opts)
    return {"preview_b64": bgr_to_b64(out), "steps": steps}


@app.post("/api/edit-preview")
async def edit_preview(body: EditBody):
    try:
        return await _run(_run_edit_previews, body.image_b64, body.edit_options, body.diagnosis)
    except Exception as e:
        raise HTTPException(500, str(e)) from e


@app.post("/api/apply-recipe")
async def apply_recipe_api(body: RecipeBody):
    try:
        return await _run(_run_recipe, body.image_b64, body.recipe)
    except Exception as e:
        raise HTTPException(500, str(e)) from e


@app.post("/api/score")
async def score_image(body: EditBody):
    try:
        return await _run(_run_score, body.image_b64)
    except Exception as e:
        raise HTTPException(500, str(e)) from e


@app.post("/api/analyze-preview")
async def analyze_preview(body: EditBody):
    try:
        return await _run(_run_preview_analyze, body.image_b64)
    except Exception as e:
        raise HTTPException(500, str(e)) from e


@app.post("/api/radar-delta")
async def radar_delta(body: RadarCompareBody):
    delta = format_radar_delta(body.radar_before, body.radar_after)
    improved = radar_improved(body.radar_before, body.radar_after)
    aes = ""
    if body.aesthetic_before is not None and body.aesthetic_after is not None:
        d = body.aesthetic_after - body.aesthetic_before
        sign = "+" if d >= 0 else ""
        aes = f"美学 {body.aesthetic_after:.2f}（{sign}{d:.2f}） · "
    tag = "整体提升 ✓" if improved else "部分维度变化"
    return {"text": f"{aes}{tag}：{delta}", "improved": improved}


@app.post("/api/ai-edit")
async def ai_edit(body: AiEditBody):
    try:
        return await _run(
            _run_ai_edit,
            body.image_b64,
            body.goal,
            body.diagnosis,
            body.reference_path,
            body.upload_id,
            body.preview_only,
            body.top_k,
        )
    except Exception as e:
        raise HTTPException(500, str(e)) from e


def _run_develop_histogram(image_b64: str) -> dict:
    from dip.lr_curve import compute_histogram

    bgr = require_b64_bgr(image_b64)
    return {"histogram": compute_histogram(bgr)}


@app.get("/api/develop-sliders")
async def develop_sliders():
    return _develop_slider_schema()


@app.post("/api/develop-histogram")
async def develop_histogram(body: DevelopBody):
    try:
        return await _run(_run_develop_histogram, body.image_b64)
    except Exception as e:
        raise HTTPException(500, str(e)) from e


@app.post("/api/develop-preview")
async def develop_preview(body: DevelopBody):
    try:
        return await _run(_run_develop_preview, body.image_b64, body.params)
    except Exception as e:
        raise HTTPException(500, str(e)) from e


@app.post("/api/lut3d")
async def lut3d_edit(body: EditBody):
    try:
        return await _run(_run_lut3d_api, body.image_b64)
    except Exception as e:
        raise HTTPException(500, str(e)) from e


@app.post("/api/apply-reference")
async def apply_reference(body: ApplyReferenceBody):
    if not body.reference_path:
        raise HTTPException(400, "缺少参考图路径")
    try:
        return await _run(
            _run_apply_reference,
            body.image_b64,
            body.reference_path,
            body.diagnosis,
            body.top_k,
        )
    except Exception as e:
        raise HTTPException(500, str(e)) from e


@app.post("/api/pix2pix")
async def pix2pix_edit(body: GenerativeBody):
    try:
        return await _run(_run_pix2pix_api, body.image_b64, body.instruction)
    except Exception as e:
        raise HTTPException(500, str(e)) from e


@app.post("/api/vlm")
async def vlm_commentary(body: VlmBody):
    return await _run(_run_vlm, body.upload_id, body.model_dump())


@app.post("/api/export-md")
async def export_md(body: ExportMdBody):
    diag = DiagnosisResult(**{
        k: v for k, v in body.diagnosis.items()
        if k in DiagnosisResult.__dataclass_fields__
    })
    report = CoachReport(overall=body.coach_text.split("\n")[0] if body.coach_text else diag.summary)
    md = export_markdown(
        body.filename, diag, report,
        references=body.references, vlm_text=body.vlm_text,
        weak_drills=body.weak_drills or None,
    )
    return Response(content=md, media_type="text/markdown; charset=utf-8")


@app.post("/api/export-xmp")
async def export_xmp(body: XmpBody):
    path = _paths.get(body.upload_id)
    if not path:
        raise HTTPException(400, "找不到原图")
    xmp = write_xmp_sidecar(
        path, aesthetic=body.aesthetic, scene_zh=body.scene_zh,
        coach_summary=body.coach_summary, recipe_name=body.recipe_name,
        radar=body.radar or None,
    )
    return {"path": str(xmp)}
