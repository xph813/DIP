"""结构化教练报告：场景化拍摄建议 + 可执行后期 action。"""
from __future__ import annotations

from dataclasses import dataclass, field

from data.places365_scene import SCENE_ZH
from engine.diagnosis import COMPOSITION_ZH, DiagnosisResult
from engine.edit_pipeline import EditOptions

# 场景 → 拍摄建议模板
_SHOOTING_BY_SCENE: dict[str, dict[str, list[str]]] = {
    "landscape": {
        "机位": ["低机位强调前景", "高机位展现层次", "平视保持自然透视"],
        "光线": ["日出日落黄金时段侧光", "阴天柔和光适合大场景", "避免正午顶光"],
        "时段": ["清晨/傍晚", "蓝调时刻拍天空"],
        "器材": ["三脚架 + 小光圈 (f/8–f/11)", "偏振镜压暗天空"],
    },
    "portrait": {
        "机位": ["眼平机位", "略高机位显瘦", "留出视线方向空间"],
        "光线": ["窗边侧光/顺光", "阴天漫射光", "避免硬顶光在眼窝留阴影"],
        "时段": ["黄金时段暖光", "阴天全天可拍"],
        "器材": ["大光圈虚化背景 (f/1.8–f/2.8)", "对焦在眼睛"],
    },
    "night": {
        "机位": ["稳定支撑", "寻找前景引导线"],
        "光线": ["利用现成点光源", "长曝光车轨/星轨"],
        "时段": ["日落后蓝调", "完全入夜"],
        "器材": ["三脚架必备", "ISO 适中防噪", "大光圈镜头"],
    },
    "street": {
        "机位": ["眼平或略低", "预判行人动线"],
        "光线": ["侧光勾勒轮廓", "霓虹/橱窗作点缀"],
        "时段": ["黄昏", "雨后反光地面"],
        "器材": ["35/50mm 定焦", "提高快门防糊"],
    },
    "food": {
        "机位": ["45° 俯拍", "正上方 flat lay", "接近平视展示高度"],
        "光线": ["窗边侧光", "反光板补阴影"],
        "时段": ["自然光充足时"],
        "器材": ["大光圈", "注意白平衡"],
    },
    "architecture": {
        "机位": ["正面对称", "低角仰拍", "保持垂直线不 converging"],
        "光线": ["侧光强调质感", "蓝调拍灯光"],
        "时段": ["清晨/傍晚", "夜景"],
        "器材": ["广角", "水平仪/后期拉直"],
    },
    "nature": {
        "机位": ["贴近主体", "简化背景"],
        "光线": ["侧逆光勾勒轮廓", "阴天拍细节"],
        "时段": ["清晨露珠", "雨后"],
        "器材": ["微距/长焦", "三脚架"],
    },
    "indoor": {
        "机位": ["眼平", "注意背景整洁"],
        "光线": ["窗光为主", "避免混合光源偏色"],
        "时段": ["白天窗光最佳"],
        "器材": ["提高 ISO 或补光", "注意白平衡"],
    },
}


@dataclass
class CoachAction:
    action_id: str
    title: str
    reason: str
    edit_options: EditOptions
    category: str = "后期"


@dataclass
class CoachReport:
    scene_zh: str = ""
    overall: str = ""
    highlights: list[str] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)
    shooting_tips: list[str] = field(default_factory=list)
    post_actions: list[CoachAction] = field(default_factory=list)
    composition_note: str = ""
    weak_drills: list[str] = field(default_factory=list)
    reference_learn: list[str] = field(default_factory=list)
    rag_tips: list[str] = field(default_factory=list)
    exif_tips: list[str] = field(default_factory=list)
    exif_summary: str = ""


_WEAK_DRILLS: dict[str, list[str]] = {
    "曝光": [
        "练习1：同一主体拍 3 张（-1EV / 0 / +1EV），选直方图最均衡的一张",
        "练习2：逆光场景开 HDR 或后期提亮阴影，避免高光死白",
        "练习3：观察直方图，两端不要大量堆积",
    ],
    "色彩": [
        "练习1：根据光源选 WB 预设，拍 RAW 便于后期微调色温",
        "练习2：主体与背景色相应拉开对比，避免整体发灰",
        "练习3：灰色区域取样做自定义白平衡",
    ],
    "构图": [
        "练习1：主体放在三分交点，拍 3 张（左/中/右交点各一张）对比",
        "练习2：简化背景，减少与主体竞争注意力的元素",
        "练习3：用引导线把视线引向主体",
    ],
    "清晰度": [
        "练习1：手持快门 ≥ 1/焦距，必要时提高 ISO",
        "练习2：对焦在眼睛或主体关键部位",
        "练习3：轻度锐化即可，避免过度 HDR",
    ],
    "水平": [
        "练习1：开启相机电子水平仪，保持地平线水平",
        "练习2：后期旋转微调 1–3°",
        "练习3：以海平线、建筑檐口为参考",
    ],
    "美学": [
        "练习1：同场景连拍 5 张，选美学分最高的一张复盘",
        "练习2：关注光线方向与主体分离",
        "练习3：参考高分图的色彩与构图平衡",
    ],
}


def _norm_centroid(val, img_size: float = 1.0) -> float | None:
    if val is None:
        return None
    try:
        v = float(val)
    except (TypeError, ValueError):
        return None
    if v > 1.0:
        if img_size > 1 and v <= img_size * 1.05:
            v /= img_size
        elif v <= 100.0:
            v /= 100.0
        else:
            v = min(1.0, v / max(img_size, 10000.0))
    return max(0.0, min(1.0, v))


def _centroid_phrase(comp: dict) -> str:
    w = float(comp.get("width") or comp.get("image_w") or 0)
    h = float(comp.get("height") or comp.get("image_h") or 0)
    cx = _norm_centroid(comp.get("centroid_x"), w if w > 1 else 1.0)
    cy = _norm_centroid(comp.get("centroid_y"), h if h > 1 else 1.0)
    if cx is None or cy is None:
        return ""
    hints: list[str] = []
    if cx < 0.38:
        hints.append("偏左")
    elif cx > 0.62:
        hints.append("偏右")
    if cy < 0.38:
        hints.append("偏上")
    elif cy > 0.62:
        hints.append("偏下")
    if not hints:
        return "兴趣点大致在画面中央，可试三分构图增加变化。"
    return f"兴趣点{'、'.join(hints)}，可移至三分交点附近。"


def _dedupe_lines(lines: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for ln in lines:
        s = ln.strip()
        if not s:
            continue
        key = s.replace("•", "").replace("【", "").split("·")[0][:36]
        if key in seen:
            continue
        seen.add(key)
        out.append(s)
    return out


def _effective_scene(scene_label: str, diag: DiagnosisResult) -> str:
    if scene_label in ("night", "street"):
        return scene_label
    exp = diag.exposure.get("level", "") or ""
    issues = " ".join(diag.exposure.get("issues", []))
    if "欠曝" in exp or "偏暗" in exp or "欠曝" in issues:
        return "night"
    if diag.clarity.get("score", 10) < 5.5 and "模糊" in str(diag.clarity.get("issues", [])):
        if scene_label in ("landscape", "architecture"):
            return "night"
    return scene_label or "indoor"


def _detection_highlight(detections: list[dict]) -> str:
    if not detections:
        return ""
    names: list[str] = []
    for d in detections[:3]:
        n = d.get("label_zh") or d.get("class", "")
        if n and n not in names:
            names.append(str(n))
    if not names:
        return ""
    if len(names) == 1:
        return f"画面主体：{names[0]}"
    return f"画面主体：{'、'.join(names)}"


def _build_weak_drills(diag: DiagnosisResult) -> list[str]:
    from engine.tutorial_rag import retrieve_tutorial_tips, weakest_axis
    axis, _ = weakest_axis(diag.radar or {})
    drills = list(_WEAK_DRILLS.get(axis, _WEAK_DRILLS["构图"]))[:3]
    rag = retrieve_tutorial_tips(diag.radar or {}, top_k=1)
    if rag:
        r = rag[0].lstrip("• ").strip()
        if r and not any(r[:20] in d for d in drills):
            drills.append(r)
    return _dedupe_lines(drills)[:4]


def build_reference_learn_bullets(ref: dict, diag: DiagnosisResult) -> list[str]:
    bullets: list[str] = []
    if ref.get("score"):
        bullets.append(f"美学 {ref['score']:.1f}/10，可作为同类型高分范例")
    tags = ref.get("composition_tags") or []
    if tags:
        zh = [COMPOSITION_ZH.get(t, t) for t in tags[:2]]
        bullets.append(f"构图手法：{', '.join(zh)}")
    if ref.get("same_scene"):
        bullets.append("同场景参考：机位、光线、时段可对标学习")
    else:
        bullets.append("跨场景灵感：学习构图/色彩手法，不必照搬场景")
    if "RoT" in tags and diag.composition_rules and "RoT" not in diag.composition_rules:
        bullets.append("参考图运用三分法，可对比其主体与交点位置")
    cx = diag.composition.get("centroid_x")
    if cx is not None:
        bullets.append("对比你的主体重心与参考图兴趣点分布")
    return bullets[:4]


def _pick_shooting_tips(scene_label: str, diag: DiagnosisResult) -> list[str]:
    tips: list[str] = []
    eff = _effective_scene(scene_label, diag)
    base = _SHOOTING_BY_SCENE.get(eff, _SHOOTING_BY_SCENE["indoor"])
    for key in ("机位", "光线", "时段", "器材"):
        if base.get(key):
            tips.append(f"{key}：{base[key][0]}")
    if diag.composition.get("issues"):
        tips.append(f"构图：{diag.composition['issues'][0]}")
    elif diag.horizon.get("issues"):
        tips.append(f"水平：{diag.horizon['issues'][0]}")
    return tips[:5]


def _build_post_actions(diag: DiagnosisResult) -> list[CoachAction]:
    actions: list[CoachAction] = []
    for it in diag.items:
        cat, score = it.get("category", ""), float(it.get("score", 10))
        if score >= 6.5 and cat not in ("美学",):
            continue
        key = it.get("card_key", "")
        if key == "horizon" and score < 6.5:
            actions.append(CoachAction(
                "straighten", "拉直地平线", it["text"],
                EditOptions(straighten=True), "后期",
            ))
        elif key == "exposure" and score < 6.0:
            actions.append(CoachAction(
                "exposure", "曝光补偿", it["text"],
                EditOptions(exposure=True), "后期",
            ))
        elif key == "color" and score < 6.0:
            actions.append(CoachAction(
                "white_balance", "白平衡校正", it["text"],
                EditOptions(white_balance=True), "后期",
            ))
        elif key == "clarity" and score < 6.0:
            actions.append(CoachAction(
                "clarity", "通透感增强", it["text"],
                EditOptions(clarity=True), "后期",
            ))
        elif key == "composition" and score < 6.0:
            actions.append(CoachAction(
                "crop_smart", "智能裁切突出主体", it["text"],
                EditOptions(
                    smart_crop=True,
                    composition=dict(diag.composition or {}),
                    detections=list(diag.detections or []),
                ), "后期",
            ))
    if diag.aesthetic_score is not None and diag.aesthetic_score < 5.5:
        actions.append(CoachAction(
            "grade_smart", "智能调色提亮", f"美学分 {diag.aesthetic_score:.1f} 偏低",
            EditOptions(smart_grade=True, clarity=True), "后期",
        ))
    actions.append(CoachAction(
        "greedy_opt", "贪心逐步优化", "每步尝试曝光/白平衡/通透，Swin 涨分才保留",
        EditOptions(
            greedy_optimize=True,
            composition=dict(diag.composition or {}),
            detections=list(diag.detections or []),
        ), "后期",
    ))
    return actions


def build_coach_report(
    diag: DiagnosisResult,
    references: list[dict] | None = None,
    *,
    exif_tips: list[str] | None = None,
    exif_summary: str = "",
) -> CoachReport:
    scene_label = diag.scene_label or "indoor"
    scene_zh = diag.scene_zh or SCENE_ZH.get(scene_label, "室内")

    highlights, problems = [], []
    for it in diag.items:
        cat, score = it.get("category", ""), float(it.get("score", 10))
        if cat in ("美学", "场景", "主体"):
            continue
        if score >= 7.0:
            highlights.append(it["text"])
        elif score < 6.0:
            problems.append(it["text"])

    det_line = _detection_highlight(list(diag.detections or []))
    if det_line:
        highlights.append(det_line)

    if diag.aesthetic_score is not None:
        if diag.aesthetic_score >= 6.5:
            highlights.insert(0, f"美学评分 {diag.aesthetic_score:.1f}/10，整体较好")
        elif diag.aesthetic_score < 5:
            problems.insert(0, f"美学评分 {diag.aesthetic_score:.1f}/10，有较大提升空间")

    highlights = _dedupe_lines(highlights)[:4]
    problems = _dedupe_lines(problems)[:5]

    comp_note = ""
    if diag.composition_rules:
        zh = [COMPOSITION_ZH.get(r, r) for r in diag.composition_rules[:2]]
        comp_note = f"构图手法：{'、'.join(zh)}。"
    phrase = _centroid_phrase(dict(diag.composition or {}))
    if phrase:
        comp_note = (comp_note + " " + phrase).strip()

    overall = diag.summary
    if scene_zh:
        overall = f"【{scene_zh}】{overall}"

    from engine.tutorial_rag import retrieve_for_problems, retrieve_tutorial_tips
    rag_tips = retrieve_tutorial_tips(diag.radar or {}, top_k=1)
    extra = retrieve_for_problems(problems, top_k=1)
    for t in extra:
        if t not in rag_tips:
            rag_tips.append(t)
    rag_tips = _dedupe_lines([t.lstrip("• ") for t in rag_tips])[:2]

    weak_drills = _build_weak_drills(diag)
    weak_keys = {d.replace("【", "").split("·")[0][:28] for d in weak_drills}
    rag_tips = [t for t in rag_tips if t.replace("【", "").split("·")[0][:28] not in weak_keys]

    ref_learn: list[str] = []
    if references:
        ref_learn = build_reference_learn_bullets(references[0], diag)

    return CoachReport(
        scene_zh=scene_zh,
        overall=overall,
        highlights=highlights[:4],
        problems=problems[:5],
        shooting_tips=_pick_shooting_tips(scene_label, diag),
        post_actions=_build_post_actions(diag),
        composition_note=comp_note.strip(),
        weak_drills=weak_drills,
        reference_learn=ref_learn,
        rag_tips=rag_tips,
        exif_tips=list(exif_tips or [])[:4],
        exif_summary=exif_summary or "",
    )


def format_coach_report_text(report: CoachReport) -> str:
    lines = [report.overall, ""]
    if report.highlights:
        lines.append("【亮点】")
        for h in report.highlights:
            lines.append(f"• {h}")
        lines.append("")
    if report.problems:
        lines.append("【待改进】")
        for p in report.problems:
            lines.append(f"• {p}")
        lines.append("")
    if report.composition_note:
        lines.append(f"【构图】{report.composition_note}")
        lines.append("")
    if report.exif_summary:
        lines.append(f"【拍摄参数】{report.exif_summary}")
        lines.append("")
    if report.exif_tips:
        lines.append("【EXIF 教练提示】")
        for t in report.exif_tips:
            lines.append(f"• {t}")
        lines.append("")
    if report.shooting_tips:
        lines.append("【下次怎么拍】")
        for t in report.shooting_tips:
            lines.append(f"• {t}")
        lines.append("")
    if report.weak_drills:
        lines.append("【今日练习·弱项专项】")
        for d in report.weak_drills:
            lines.append(f"• {d}")
        lines.append("")
    if report.rag_tips:
        lines.append("【教程参考】")
        for t in report.rag_tips:
            lines.append(f"• {t.lstrip('• ')}")
        lines.append("")
    if report.reference_learn:
        lines.append("【参考图学什么】")
        for b in report.reference_learn:
            lines.append(f"• {b}")
        lines.append("")
    if report.post_actions:
        lines.append("【后期可尝试】（点击下方「应用」预览）")
        for a in report.post_actions:
            lines.append(f"• {a.title}：{a.reason}")
    return "\n".join(lines)
