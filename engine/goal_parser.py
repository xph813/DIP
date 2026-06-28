"""用户目标 → 确定性工具链（几何裁切/拉直/旋转，VLM 失败时的可靠兜底）。"""
from __future__ import annotations

import re

_COMPOSITION_RE = re.compile(
    r"大师构图|构图优化|专业构图|构图大师|智能构图|优化构图|重新构图|更好构图|"
    r"三分法|突出主体|调整构图|改进构图|构图调整"
)

_GRADE_RE = re.compile(
    r"大师调色|专业调色|调色大师|电影感调色|智能调色|色调大师|与调色|\+调色|并调色|再调色"
)


_OBJECT_ALIASES: list[tuple[tuple[str, ...], str]] = [
    (("小猫", "猫咪", "猫"), "cat"),
    (("小狗", "狗狗", "狗"), "dog"),
    (("人物", "人像", "人脸", "人"), "person"),
    (("鸟", "小鸟"), "bird"),
]


def _wants_crop(text: str) -> bool:
    return bool(re.search(r"裁[切裁剪]?|裁剪|切出|截出|框出", text))


def _wants_straighten(text: str) -> bool:
    return bool(re.search(r"拉直|摆正|矫正|水平|歪了?|倾斜|不平", text))


def _wants_rotate(text: str) -> bool:
    return bool(re.search(r"旋转|转\s*\d", text))


def _parse_crop_fraction(text: str) -> float | None:
    t = text.replace("／", "/")
    if re.search(r"1/2|二分之一|一半大小|大小的一半|原图大小的一半|尺寸减半|缩小一半", t):
        return 0.5
    m = re.search(r"(\d+)\s*%\s*(?:大小|尺寸|面积)?", t)
    if m:
        return max(0.25, min(0.98, int(m.group(1)) / 100.0))
    m = re.search(r"(\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)", t)
    if m:
        den = float(m.group(2))
        if den > 0:
            return max(0.25, min(0.98, float(m.group(1)) / den))
    if re.search(r"0\.5|50%", t) and _wants_crop(t):
        return 0.5
    return None


def _parse_rotate_deg(text: str) -> float | None:
    from dip.transform import parse_rotate_deg
    m = re.search(r"(顺时针|逆时针)?\s*旋转\s*([+-]?\d+(?:\.\d+)?)\s*度?", text)
    if m:
        deg = parse_rotate_deg(m.group(2))
        if m.group(1) == "逆时针":
            deg = -abs(deg)
        return deg
    return None


def _op_order(text: str) -> list[str]:
    """按出现顺序排列 crop / straighten / rotate。"""
    ops: list[tuple[int, str]] = []
    for m in re.finditer(r"裁[切裁剪]?|裁剪", text):
        ops.append((m.start(), "crop"))
    for m in re.finditer(r"拉直|摆正", text):
        ops.append((m.start(), "straighten"))
    for m in re.finditer(r"旋转", text):
        ops.append((m.start(), "rotate"))
    ops.sort(key=lambda x: x[0])
    seen: set[str] = set()
    out: list[str] = []
    for _, name in ops:
        if name not in seen:
            seen.add(name)
            out.append(name)
    return out


def _step_crop(fraction: float | None) -> tuple[dict, str]:
    frac = fraction if fraction is not None else 0.85
    step = {"tool": "crop", "args": {"fraction": round(frac, 4)}}
    label = f"中心裁切至边长 {int(round(frac * 100))}%（面积约 {int(round(frac * frac * 100))}%）"
    return step, label


def _step_straighten(text: str) -> tuple[dict, str]:
    force = bool(re.search(r"必须|强制|一定", text))
    step = {"tool": "straighten", "args": {"force": force}}
    return step, "自动拉直地平线"


def _step_rotate(deg: float) -> tuple[dict, str]:
    from dip.transform import format_rotate_deg
    sign = "顺时针" if deg >= 0 else "逆时针"
    step = {"tool": "rotate", "args": {"deg": deg}}
    return step, f"{sign}旋转 {format_rotate_deg(abs(deg))}°"


def parse_goal_to_steps(goal: str) -> tuple[list[dict], str] | None:
    """
    解析常见几何改图意图 → tool steps。
    返回 (steps, 中文说明) 或 None（无法确定时交给 VLM / prompt_edit）。
    """
    g = goal.strip()
    if not g:
        return None

    has_crop = _wants_crop(g)
    has_straighten = _wants_straighten(g)
    has_rotate = _wants_rotate(g)
    if not (has_crop or has_straighten or has_rotate):
        return None

    crop_frac = _parse_crop_fraction(g) if has_crop else None
    rotate_deg = _parse_rotate_deg(g) if has_rotate else None

    order = _op_order(g)
    if not order:
        order = [x for x in ("crop", "straighten", "rotate") if (
            (x == "crop" and has_crop) or (x == "straighten" and has_straighten) or (x == "rotate" and has_rotate)
        )]

    steps: list[dict] = []
    labels: list[str] = []
    for op in order:
        if op == "crop" and has_crop:
            st, lb = _step_crop(crop_frac)
            steps.append(st)
            labels.append(lb)
        elif op == "straighten" and has_straighten:
            st, lb = _step_straighten(g)
            steps.append(st)
            labels.append(lb)
        elif op == "rotate" and has_rotate and rotate_deg is not None:
            st, lb = _step_rotate(rotate_deg)
            steps.append(st)
            labels.append(lb)

    if not steps:
        return None

    expl = "先" + "，再".join(labels) + "。"
    return steps, expl


def _parse_crop_target(text: str) -> tuple[dict, str | None]:
    args: dict = {}
    label = None
    for keywords, cls in _OBJECT_ALIASES:
        if any(k in text for k in keywords):
            args["crop_target"] = cls
            zh = {"cat": "猫", "dog": "狗", "person": "人", "bird": "鸟"}
            label = zh.get(cls, cls)
            break
    if any(k in text for k in ("最后面", "后面", "远处", "背景", "最小", "后排")):
        args["pick_smallest"] = True
    return args, label


def _wants_smart_grade(text: str) -> bool:
    if _GRADE_RE.search(text):
        return True
    return "调色" in text and not re.search(r"不.*调色|无需调色|不要调色", text)


def parse_composition_goal(goal: str) -> tuple[list[dict], str] | None:
    """
    「大师构图」等意图 → smart_crop（+ 可选 smart_grade）。
    候选由算法生成，Swin 美学模型选 Top-K 预览。
    """
    g = goal.strip()
    if not g or not _COMPOSITION_RE.search(g):
        return None

    crop_args, target_zh = _parse_crop_target(g)
    steps: list[dict] = [{"tool": "smart_crop", "args": crop_args}]
    labels = [
        f"智能构图裁切·{target_zh}" if target_zh else "智能构图裁切（多方案 + 美学评分选优）",
    ]

    if _wants_smart_grade(g):
        steps.append({"tool": "smart_grade", "args": {}})
        labels.append("智能调色")

    if len(labels) == 1:
        expl = labels[0] + "。"
    else:
        expl = "先" + "，再".join(labels) + "。"
    return steps, expl
