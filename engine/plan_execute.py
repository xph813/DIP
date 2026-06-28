"""执行调度：按 VLM 的 primary_action 走对应流水线（结构性分支，不解析用户原文）。"""
from __future__ import annotations

from engine.edit_pipeline import EditOptions

PRIMARY_MODES = frozenset({
    "straighten", "rotate", "smart_crop", "smart_grade", "composite",
    "greedy", "basic", "lut3d", "generative",
})


def normalize_primary(raw: str) -> str:
    p = str(raw or "").strip().lower()
    if p in PRIMARY_MODES:
        return p
    aliases = {
        "crop": "smart_crop", "grade": "smart_grade", "crop_grade": "composite",
        "crop+grade": "composite", "level": "straighten", "horizon": "straighten",
    }
    return aliases.get(p, "")


def infer_primary(opts: EditOptions) -> str:
    """VLM 未填 primary_action 时，按 bool 开关结构性推断（不看用户句子）。"""
    if abs(float(getattr(opts, "rotate_deg", 0) or 0)) > 1e-6:
        return "rotate"
    if opts.use_generative:
        return "generative"
    if opts.use_lut3d:
        return "lut3d"
    if opts.greedy_optimize:
        return "greedy"
    if opts.smart_crop and opts.smart_grade:
        return "composite"
    if opts.smart_crop:
        return "smart_crop"
    if opts.smart_grade:
        return "smart_grade"
    if opts.straighten:
        return "straighten"
    return "basic"


def resolve_primary(opts: EditOptions) -> str:
    p = normalize_primary(opts.primary_action)
    return p or infer_primary(opts)


def execution_opts(opts: EditOptions) -> EditOptions:
    """按 primary_action 生成执行用 EditOptions；规划层 opts 保持 VLM 原样。"""
    mode = resolve_primary(opts)
    d = {k: v for k, v in opts.__dict__.items()}
    d["primary_action"] = mode

    if mode == "straighten":
        d.update({
            "straighten": True,
            "straighten_force": opts.straighten_force or opts.straighten,
            "rotate_deg": 0,
            "smart_crop": False, "smart_grade": False, "greedy_optimize": False,
            "clarity": False, "exposure": False, "white_balance": False,
            "use_lut3d": False, "use_generative": False,
        })
    elif mode == "rotate":
        d.update({
            "rotate_deg": getattr(opts, "rotate_deg", 0) or 90,
            "straighten": False, "straighten_force": False,
            "smart_crop": False, "smart_grade": False, "greedy_optimize": False,
            "clarity": False, "exposure": False, "white_balance": False,
            "use_lut3d": False, "use_generative": False,
        })
    elif mode == "smart_crop":
        d.update({"greedy_optimize": False, "use_generative": False, "use_lut3d": False})
    elif mode == "smart_grade":
        d.update({"greedy_optimize": False, "use_generative": False, "use_lut3d": False})
    elif mode == "composite":
        d.update({"greedy_optimize": False, "use_generative": False, "use_lut3d": False})
    elif mode == "greedy":
        d.update({
            "greedy_optimize": True,
            "smart_crop": False, "smart_grade": False, "straighten": False,
            "use_generative": False, "use_lut3d": False,
        })
    elif mode == "generative":
        d.update({"use_generative": True, "greedy_optimize": False})
    elif mode == "lut3d":
        d.update({"use_lut3d": True, "greedy_optimize": False})

    return EditOptions(**{k: v for k, v in d.items() if k in EditOptions.__dataclass_fields__})
