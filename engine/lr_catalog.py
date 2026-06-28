"""Lightroom 风格工具目录：VLM 读此表选 tool + args，执行器按名调用。"""
from __future__ import annotations

_BASE_DEVELOP: dict[str, str] = {
    "exposure": "曝光 EV，约 -3..+3（0=不变）",
    "contrast": "对比度 -100..+100",
    "highlights": "高光 -100..+100（负=压高光）",
    "shadows": "阴影 -100..+100（正=提亮阴影）",
    "whites": "白色色阶 -100..+100",
    "blacks": "黑色色阶 -100..+100",
    "lights": "亮调 -100..+100（参数曲线中间偏亮区）",
    "darks": "暗调 -100..+100（参数曲线中间偏暗区）",
    "curve_black": "点曲线 · 黑场锚点 -100..+100",
    "curve_shadow": "点曲线 · 阴影锚点 -100..+100",
    "curve_midtone": "点曲线 · 中间调锚点 -100..+100",
    "curve_highlight": "点曲线 · 高光锚点 -100..+100",
    "curve_white": "点曲线 · 白场锚点 -100..+100",
    "temperature": "色温 -100..+100（正=暖/黄）",
    "tint": "色调 -100..+100（正=洋红，负=绿）",
    "vibrance": "自然饱和度 -100..+100",
    "saturation": "饱和度 -100..+100",
    "clarity": "清晰度 -100..+100",
    "dehaze": "去朦胧 -100..+100",
    "texture": "纹理 -100..+100",
    "sharpen": "锐化数量 -100..+100",
    "sharpen_radius": "锐化半径 0..100",
    "sharpen_detail": "锐化细节 0..100",
    "sharpen_masking": "锐化蒙版 0..100",
    "noise_reduction": "亮度降噪 -100..+100",
    "nr_luminance_detail": "亮度降噪 · 细节 0..100",
    "nr_luminance_contrast": "亮度降噪 · 对比度 0..100",
    "nr_color": "色彩降噪 0..100",
    "nr_color_detail": "色彩降噪 · 细节 0..100",
    "nr_color_smoothness": "色彩降噪 · 平滑度 0..100",
    "vignette": "暗角 -100..+100（负=亮角）",
    "grain": "颗粒 0..100",
    "treatment_bw": "黑白模式 0=彩色 1=黑白",
    "cg_shadow_hue": "颜色分级 · 阴影色相 -100..+100",
    "cg_shadow_sat": "颜色分级 · 阴影饱和 -100..+100",
    "cg_shadow_lum": "颜色分级 · 阴影明度 -100..+100",
    "cg_mid_hue": "颜色分级 · 中间调色相 -100..+100",
    "cg_mid_sat": "颜色分级 · 中间调饱和 -100..+100",
    "cg_mid_lum": "颜色分级 · 中间调明度 -100..+100",
    "cg_high_hue": "颜色分级 · 高光色相 -100..+100",
    "cg_high_sat": "颜色分级 · 高光饱和 -100..+100",
    "cg_high_lum": "颜色分级 · 高光明度 -100..+100",
    "cg_balance": "颜色分级 · 平衡 -100..+100",
    "cg_blending": "颜色分级 · 混合 0..100",
}

_HSL_COLORS = ("red", "orange", "yellow", "green", "aqua", "blue", "purple", "magenta")
_HSL_ZH = {
    "red": "红", "orange": "橙", "yellow": "黄", "green": "绿",
    "aqua": "青", "blue": "蓝", "purple": "紫", "magenta": "洋红",
}

DEVELOP_PARAMS: dict[str, str] = dict(_BASE_DEVELOP)
for _c in _HSL_COLORS:
    DEVELOP_PARAMS[f"hsl_hue_{_c}"] = f"HSL · {_HSL_ZH[_c]}色相 -100..+100"
    DEVELOP_PARAMS[f"hsl_sat_{_c}"] = f"HSL · {_HSL_ZH[_c]}饱和 -100..+100"
    DEVELOP_PARAMS[f"hsl_lum_{_c}"] = f"HSL · {_HSL_ZH[_c]}明度 -100..+100"
    DEVELOP_PARAMS[f"bw_{_c}"] = f"黑白混合 · {_HSL_ZH[_c]} -100..+100"

GEOMETRY_TOOLS: dict[str, str] = {
    "rotate": (
        "旋转画面。args: deg（正=顺时针）。默认从画面内裁切（保持原图比例），"
        "不扩边、不镜像、不填充"
    ),
    "straighten": "自动拉直地平线（未指定角度）。从画面内裁切。args: force?",
    "crop": (
        "从画面内裁切。args: fraction=0.5（边长比例，0.5=裁到原图一半边长）；"
        "或 aspect=original|16:9|4:3|3:2|1:1；anchor=center|top|bottom|left|right"
    ),
}

AI_TOOLS: dict[str, str] = {
    "smart_crop": "美学智能裁切 Top-K 预览。args: crop_target?(cat|dog|person), pick_smallest?",
    "smart_grade": "美学智能调色 Top-K 预览。args: preset_hint?",
    "lut3d": "3D-LUT 一键调色",
    "greedy": "逐步贪心涨分",
    "generative": "生成式改图（仅创意/无法参数化；配置关闭时不可用）",
    "prompt_edit": "自然语言保守兜底",
}

DEVELOP_ALIASES = frozenset({"develop", "lightroom", "lr", "basic", "tone"})


def develop_args_doc() -> str:
    lines = ["develop / lightroom — 一次填多个 Lightroom 滑块（只写有变化的）："]
    for k, desc in DEVELOP_PARAMS.items():
        lines.append(f"    {k}: {desc}")
    return "\n".join(lines)


def tools_prompt_block() -> str:
    lines = [
        "可用工具（steps 顺序=执行顺序；优先 develop/rotate/crop，勿滥用 generative）：",
        "",
        develop_args_doc(),
        "",
    ]
    for name, desc in GEOMETRY_TOOLS.items():
        lines.append(f"  - {name}: {desc}")
    lines.append("")
    for name, desc in AI_TOOLS.items():
        lines.append(f"  - {name}: {desc}")
    lines.append("")
    lines.append("示例：")
    lines.append('  裁一半再拉直 → [{"tool":"crop","args":{"fraction":0.5}},{"tool":"straighten","args":{}}]')
    lines.append('  旋转30°并压高光 → [{"tool":"rotate","args":{"deg":30}},{"tool":"develop","args":{"highlights":-40}}]')
    lines.append('  暖调+提阴影 → [{"tool":"develop","args":{"temperature":25,"shadows":30,"vibrance":10}}]')
    return "\n".join(lines)
