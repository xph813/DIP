"""单页摄影 Coach 面板。"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QPushButton,
    QScrollArea,
    QSplitter,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from dip.preset_lut import load_preset_names
from dip.image_io import SAVE_DIALOG_FILTER, read_bgr
from engine.coach_report import CoachAction, CoachReport, format_coach_report_text
from engine.edit_pipeline import EditOptions, apply_edits
from engine.edit_session import EditSession
from engine.edit_recipe import (
    apply_recipe,
    entry_from_instruction,
    entry_from_options,
    load_recipe,
    recipe_from_session_entries,
    save_recipe,
)
from engine.radar_delta import format_radar_delta, radar_improved
from ui.clickable_label import ClickableLabel
from ui.coach_canvas import CoachCanvas, ReferenceCompareView, bgr_to_qpixmap
from ui.radar_widget import RadarWidget


def _bgr_to_qimage(bgr: np.ndarray) -> QImage:
    rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    h, w, ch = rgb.shape
    return QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()


class CoachPanel(QWidget):
    """单屏：左图右报告，下参考+建议+编辑预览。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._image_path: str | None = None
        self._bgr: np.ndarray | None = None
        self._coach_report: CoachReport | None = None
        self._refs: list[dict] = []
        self._shown_ref_paths: set[str] = set()
        self._last_result: dict | None = None
        self._edit = EditSession()
        self._preview_score_worker = None
        self._original_aesthetic: float | None = None
        self._checkpoint: str = ""
        self._original_radar: dict[str, float] = {}
        self._preview_radar: dict[str, float] = {}
        self._preview_analyze_worker = None
        self._ai_edit_worker = None
        self._ai_progress_timer: QTimer | None = None
        self._pending_previews: list[dict] = []
        self._action_buttons: list[QPushButton] = []
        self._auto_preview_analyze = True
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(6, 4, 6, 6)
        root.setSpacing(8)

        main_split = QSplitter(Qt.Orientation.Horizontal)

        # ── 左：画面区 ──
        image_col = QWidget()
        il = QVBoxLayout(image_col)
        il.setContentsMargins(0, 0, 0, 0)
        il.setSpacing(6)
        self.canvas = CoachCanvas()
        il.addWidget(self.canvas, stretch=1)
        self.compare = ReferenceCompareView()
        self.compare.setVisible(False)
        il.addWidget(self.compare)
        main_split.addWidget(image_col)

        # ── 右：诊断侧栏 ──
        insight_col = QWidget()
        insight_col.setMinimumWidth(320)
        insight_col.setMaximumWidth(400)
        ir = QVBoxLayout(insight_col)
        ir.setContentsMargins(0, 0, 0, 0)
        ir.setSpacing(8)

        score_card = QFrame()
        score_card.setObjectName("scoreCard")
        sc_lay = QHBoxLayout(score_card)
        sc_lay.setContentsMargins(14, 10, 10, 10)
        score_text = QVBoxLayout()
        cap = QLabel("美学评分")
        cap.setObjectName("scoreCaption")
        self.lbl_score = QLabel("—")
        self.lbl_score.setObjectName("scoreValue")
        score_text.addWidget(cap)
        score_text.addWidget(self.lbl_score)
        score_text.addStretch()
        sc_lay.addLayout(score_text)
        self.radar = RadarWidget()
        self.radar.setMinimumSize(190, 190)
        self.radar.setMaximumSize(220, 220)
        sc_lay.addWidget(self.radar, stretch=1)
        ir.addWidget(score_card)

        self.txt_coach = QTextEdit()
        self.txt_coach.setReadOnly(True)
        self.txt_coach.setPlaceholderText("分析完成后显示教练报告…")
        ir.addWidget(self.txt_coach, stretch=1)

        vlm_row = QHBoxLayout()
        self.btn_vlm = QPushButton("AI 深度点评")
        self.btn_vlm.setObjectName("ghostBtn")
        self.btn_vlm.setEnabled(False)
        vlm_row.addWidget(self.btn_vlm)
        vlm_row.addStretch()
        ir.addLayout(vlm_row)

        self.txt_vlm = QTextEdit()
        self.txt_vlm.setReadOnly(True)
        self.txt_vlm.setMaximumHeight(96)
        self.txt_vlm.setPlaceholderText("VLM 结构化点评…")
        ir.addWidget(self.txt_vlm)

        main_split.addWidget(insight_col)
        main_split.setStretchFactor(0, 3)
        main_split.setStretchFactor(1, 2)
        main_split.setSizes([780, 360])

        # 上下可拖拽分割：保证底部 Tab 始终可见
        self.bottom_tabs = QTabWidget()
        self.bottom_tabs.setMinimumHeight(300)

        outer_split = QSplitter(Qt.Orientation.Vertical)
        outer_split.addWidget(main_split)
        outer_split.addWidget(self.bottom_tabs)
        outer_split.setStretchFactor(0, 3)
        outer_split.setStretchFactor(1, 2)
        outer_split.setSizes([480, 340])
        outer_split.setChildrenCollapsible(False)
        root.addWidget(outer_split)

        # ── 底部工作区 Tab ──

        # Tab 1 · 参考图
        ref_tab = QWidget()
        ref_lay = QVBoxLayout(ref_tab)
        ref_lay.setContentsMargins(8, 8, 8, 8)
        ref_top = QHBoxLayout()
        ref_title = QLabel("同场景参考 + 跨场景灵感")
        ref_title.setStyleSheet("color:#9aa0a8; font-size:12px;")
        self.btn_refresh_refs = QPushButton("换一批")
        self.btn_refresh_refs.setObjectName("ghostBtn")
        self.btn_refresh_refs.setEnabled(False)
        ref_top.addWidget(ref_title)
        ref_top.addStretch()
        ref_top.addWidget(self.btn_refresh_refs)
        ref_lay.addLayout(ref_top)
        ref_row = QHBoxLayout()
        self.ref_labels: list[ClickableLabel] = []
        for i in range(5):
            lb = ClickableLabel(i)
            lb.setText(f"参考 {i + 1}")
            lb.setAlignment(Qt.AlignmentFlag.AlignCenter)
            lb.setMinimumSize(110, 88)
            lb.setObjectName("refThumb")
            lb.clicked.connect(self._on_ref_click)
            ref_row.addWidget(lb)
            self.ref_labels.append(lb)
        ref_lay.addLayout(ref_row)
        self.bottom_tabs.addTab(ref_tab, "参考图")

        # Tab 2 · 后期建议
        act_tab = QWidget()
        act_lay = QVBoxLayout(act_tab)
        act_lay.setContentsMargins(4, 4, 4, 4)
        act_inner = QWidget()
        self.act_container = QVBoxLayout(act_inner)
        self.act_container.setSpacing(4)
        act_scroll = QScrollArea()
        act_scroll.setWidget(act_inner)
        act_scroll.setWidgetResizable(True)
        act_lay.addWidget(act_scroll)
        self.bottom_tabs.addTab(act_tab, "后期建议")

        # Tab 3 · 编辑工作室（可滚动）
        edit_tab = QWidget()
        edit_scroll = QScrollArea()
        edit_scroll.setWidgetResizable(True)
        edit_scroll.setFrameShape(QFrame.Shape.NoFrame)
        edit_inner = QWidget()
        el = QVBoxLayout(edit_inner)
        el.setContentsMargins(8, 8, 8, 8)
        el.setSpacing(8)

        ai_hint = QLabel("描述效果 → Qwen-VL 理解意图 → Swin Top3 预览，点击一张应用")
        ai_hint.setStyleSheet("color:#8b919a; font-size:11px;")
        el.addWidget(ai_hint)
        ai_row = QHBoxLayout()
        self.in_ai_goal = QLineEdit()
        self.in_ai_goal.setPlaceholderText("画面不直，请帮我摆正。然后调色")
        self.in_ai_goal.setEnabled(False)
        self.btn_ai_edit = QPushButton("AI 帮我改")
        self.btn_ai_edit.setObjectName("primaryBtn")
        self.btn_ai_edit.setEnabled(False)
        ai_row.addWidget(self.in_ai_goal, stretch=1)
        ai_row.addWidget(self.btn_ai_edit)
        el.addLayout(ai_row)
        self.txt_ai_plan = QTextEdit()
        self.txt_ai_plan.setReadOnly(True)
        self.txt_ai_plan.setMaximumHeight(80)
        self.txt_ai_plan.setPlaceholderText("Coach 计划将显示在这里…")
        el.addWidget(self.txt_ai_plan)
        self.preview_choice_row = QHBoxLayout()
        self.preview_choice_row.setSpacing(8)
        self._preview_choice_labels: list[ClickableLabel] = []
        for i in range(3):
            lb = ClickableLabel(i)
            lb.setObjectName("previewChoice")
            lb.setAlignment(Qt.AlignmentFlag.AlignCenter)
            lb.setMinimumSize(140, 120)
            lb.setMaximumSize(200, 150)
            lb.setVisible(False)
            lb.clicked.connect(self._on_preview_choice_click)
            self.preview_choice_row.addWidget(lb)
            self._preview_choice_labels.append(lb)
        self.preview_choice_row.addStretch()
        el.addLayout(self.preview_choice_row)

        hist_row = QHBoxLayout()
        self.lst_history = QListWidget()
        self.lst_history.setMaximumHeight(64)
        self.lst_history.currentRowChanged.connect(self._on_history_select)
        hist_row.addWidget(self.lst_history, stretch=2)

        tool_grid = QVBoxLayout()
        tool_grid.setSpacing(4)
        row_a = QHBoxLayout()
        self.btn_reset_edit = QPushButton("重置")
        self.btn_undo = QPushButton("撤销")
        self.btn_save_preview = QPushButton("保存")
        self.btn_score_preview = QPushButton("评分")
        self.btn_reset_edit.setEnabled(False)
        self.btn_undo.setEnabled(False)
        self.btn_save_preview.setEnabled(False)
        self.btn_score_preview.setEnabled(False)
        for b in (self.btn_reset_edit, self.btn_undo, self.btn_save_preview, self.btn_score_preview):
            b.setObjectName("ghostBtn")
            row_a.addWidget(b)
        tool_grid.addLayout(row_a)
        row_b = QHBoxLayout()
        self.btn_analyze_preview = QPushButton("深度分析")
        self.btn_save_recipe = QPushButton("存配方")
        self.btn_load_recipe = QPushButton("载配方")
        self.btn_apply_recipe = QPushButton("应用配方")
        self.btn_analyze_preview.setEnabled(False)
        for b in (self.btn_analyze_preview, self.btn_save_recipe, self.btn_load_recipe, self.btn_apply_recipe):
            b.setObjectName("ghostBtn")
            row_b.addWidget(b)
        tool_grid.addLayout(row_b)
        hist_row.addLayout(tool_grid, stretch=1)
        el.addLayout(hist_row)

        self.lbl_preview_score = QLabel("")
        self.lbl_preview_score.setStyleSheet("color:#6ecf8a; font-size:12px;")
        self.lbl_radar_delta = QLabel("")
        self.lbl_radar_delta.setWordWrap(True)
        self.lbl_radar_delta.setStyleSheet("color:#5b9cf5; font-size:11px;")
        el.addWidget(self.lbl_preview_score)
        el.addWidget(self.lbl_radar_delta)

        img_row = QHBoxLayout()
        self.lbl_preview_orig = QLabel("原图")
        self.lbl_preview_orig.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_preview_orig.setMinimumSize(200, 140)
        self.lbl_preview_orig.setMaximumSize(360, 220)
        self.lbl_preview = QLabel("预览")
        self.lbl_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_preview.setMinimumSize(200, 140)
        self.lbl_preview.setMaximumSize(360, 220)
        img_row.addWidget(self.lbl_preview_orig)
        img_row.addWidget(self.lbl_preview)
        img_row.addStretch()
        el.addLayout(img_row)

        radar_row = QHBoxLayout()
        for title, attr in (("原图", "radar_orig"), ("预览", "radar_preview")):
            col = QVBoxLayout()
            lbl = QLabel(title)
            lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            lbl.setStyleSheet("color:#8b919a; font-size:11px;")
            w = RadarWidget()
            w.setMinimumSize(120, 120)
            w.setMaximumSize(150, 150)
            setattr(self, attr, w)
            col.addWidget(lbl)
            col.addWidget(w)
            radar_row.addLayout(col)
        radar_row.addStretch()
        el.addLayout(radar_row)

        ctrl = QHBoxLayout()
        self.instruction = QComboBox()
        self.instruction.setEditable(True)
        self.instruction.addItems([
            "让画面更通透一点", "调暖一点", "再暖 5%", "对比度 +10%",
            "更电影感", "裁切特写", "裁切去掉左侧 10%", "尺寸减半",
        ])
        le = self.instruction.lineEdit()
        if le:
            le.setPlaceholderText("微调指令…")
        self.instruction.setEditText("")
        self.preset_combo = QComboBox()
        self.preset_combo.addItems(load_preset_names())
        self.btn_apply_instr = QPushButton("应用")
        self.btn_apply_instr.setObjectName("primaryBtn")
        self.chk_auto_analyze = QCheckBox("编辑后自动对比雷达")
        self.chk_auto_analyze.setChecked(True)
        self.chk_auto_analyze.toggled.connect(lambda v: setattr(self, "_auto_preview_analyze", v))
        ctrl.addWidget(QLabel("指令"))
        ctrl.addWidget(self.instruction, stretch=1)
        ctrl.addWidget(QLabel("风格"))
        ctrl.addWidget(self.preset_combo)
        ctrl.addWidget(self.btn_apply_instr)
        ctrl.addWidget(self.chk_auto_analyze)
        el.addLayout(ctrl)

        self.txt_steps = QTextEdit()
        self.txt_steps.setReadOnly(True)
        self.txt_steps.setMaximumHeight(40)
        el.addWidget(self.txt_steps)

        edit_scroll.setWidget(edit_inner)
        edit_tab_lay = QVBoxLayout(edit_tab)
        edit_tab_lay.setContentsMargins(0, 0, 0, 0)
        edit_tab_lay.addWidget(edit_scroll)
        self.bottom_tabs.addTab(edit_tab, "编辑工作室")

        self.btn_reset_edit.clicked.connect(self._reset_edits)
        self.btn_save_preview.clicked.connect(self._save_preview)
        self.btn_score_preview.clicked.connect(self._score_preview)
        self.btn_analyze_preview.clicked.connect(self._analyze_preview)
        self.btn_apply_instr.clicked.connect(self._apply_instruction)
        self.btn_ai_edit.clicked.connect(self._run_ai_edit)
        self.btn_undo.clicked.connect(self._undo_edit)
        self.btn_save_recipe.clicked.connect(self._save_recipe)
        self.btn_load_recipe.clicked.connect(self._load_recipe)
        self.btn_apply_recipe.clicked.connect(self._apply_loaded_recipe)

    def set_checkpoint(self, checkpoint: str) -> None:
        self._checkpoint = checkpoint

    def _refresh_history_list(self, select_row: int | None = None) -> None:
        self.lst_history.blockSignals(True)
        self.lst_history.clear()
        self.lst_history.addItems(self._edit.history_labels())
        row = select_row if select_row is not None else max(0, self.lst_history.count() - 1)
        if self.lst_history.count():
            self.lst_history.setCurrentRow(row)
        self.lst_history.blockSignals(False)
        has_edits = self._edit.depth > 0
        self.btn_undo.setEnabled(has_edits)
        self.btn_reset_edit.setEnabled(has_edits)
        self.btn_save_preview.setEnabled(self._edit.current() is not None and has_edits)
        self.btn_score_preview.setEnabled(has_edits)
        self.btn_analyze_preview.setEnabled(has_edits)

    def _analyze_preview(self) -> None:
        cur = self._edit.current()
        if cur is None or not self._checkpoint:
            return
        from ui.preview_analyze_worker import PreviewAnalyzeWorker
        self.btn_analyze_preview.setEnabled(False)
        self.lbl_radar_delta.setText("预览深度分析中（只读）…")
        self._preview_analyze_worker = PreviewAnalyzeWorker(cur, self._checkpoint)
        self._preview_analyze_worker.finished.connect(self._on_preview_analyzed)
        self._preview_analyze_worker.error.connect(
            lambda m: (self.lbl_radar_delta.setText(f"分析失败: {m}"), self.btn_analyze_preview.setEnabled(True))
        )
        self._preview_analyze_worker.start()

    def _on_preview_analyzed(self, result: dict) -> None:
        self.btn_analyze_preview.setEnabled(self._edit.depth > 0)
        diag = result["diagnosis"]
        self._preview_radar = dict(diag.radar or {})
        self.radar_preview.set_scores(self._preview_radar)
        delta = format_radar_delta(self._original_radar, self._preview_radar)
        improved = radar_improved(self._original_radar, self._preview_radar)
        tag = "整体提升 ✓" if improved else "部分维度变化"
        aes_b = self._original_aesthetic
        aes_a = diag.aesthetic_score
        aes_part = ""
        if aes_b is not None and aes_a is not None:
            d = aes_a - aes_b
            sign = "+" if d >= 0 else ""
            aes_part = f"美学 {aes_a:.2f}（{sign}{d:.2f}） · "
        self.lbl_radar_delta.setText(f"{aes_part}{tag}：{delta}")

    def load_preview_from_session(self, bgr: np.ndarray, label: str = "会话预览") -> None:
        self._push_edit(bgr, label, [label])

    def get_session_snapshot(self) -> dict:
        return {
            "preview_radar": self._preview_radar,
            "edit_history": self._edit.history_labels(),
            "vlm_text": self.txt_vlm.toPlainText(),
        }

    def restore_from_session(self, payload: dict) -> None:
        """从会话 JSON 恢复文本与雷达（不自动重建 edit 栈）。"""
        diag = payload.get("diagnosis") or {}
        if diag.get("radar"):
            self._original_radar = dict(diag["radar"])
            self.radar_orig.set_scores(self._original_radar)
            self.radar.set_scores(self._original_radar)
        if diag.get("aesthetic_score") is not None:
            self.lbl_score.setText(f"{diag['aesthetic_score']:.2f} / 10")
            self._original_aesthetic = float(diag["aesthetic_score"])
        pr = payload.get("preview_radar") or {}
        if pr:
            self._preview_radar = dict(pr)
            self.radar_preview.set_scores(self._preview_radar)
            self.lbl_radar_delta.setText(
                format_radar_delta(self._original_radar, self._preview_radar)
            )
        if payload.get("vlm_text"):
            self.txt_vlm.setText(payload["vlm_text"])
        report = payload.get("coach_report")
        if report and report.get("overall"):
            lines = [report["overall"]]
            for key, title in (
                ("highlights", "亮点"), ("problems", "待改进"),
                ("shooting_tips", "下次怎么拍"), ("weak_drills", "今日练习"),
            ):
                if report.get(key):
                    lines.append(f"\n【{title}】")
                    for item in report[key]:
                        lines.append(f"• {item}")
            self.txt_coach.setText("\n".join(lines))
        self.btn_vlm.setEnabled(True)

    def _on_history_select(self, row: int) -> None:
        if row < 0 or self._bgr is None:
            return
        labels = self._edit.history_labels()
        if row >= len(labels):
            return
        img = self._edit.jump_to(row)
        if img is not None:
            self._show_preview(img, [f"查看: {labels[row]}"])
            self._refresh_history_list(select_row=row)

    def _reset_edits(self) -> None:
        self._edit.reset()
        self.lbl_preview.setPixmap(QPixmap())
        self.lbl_preview.setText("预览")
        self.txt_steps.clear()
        self.lbl_preview_score.clear()
        self.lbl_radar_delta.clear()
        self.radar_preview.set_scores({})
        self._preview_radar = {}
        self._refresh_history_list()

    def _save_preview(self) -> None:
        from PySide6.QtWidgets import QFileDialog
        cur = self._edit.current()
        if cur is None or self._edit.depth == 0:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "保存预览", str(Path.home() / "coach_preview.jpg"), SAVE_DIALOG_FILTER,
        )
        if path:
            cv2.imwrite(path, cur)

    def _score_preview(self) -> None:
        cur = self._edit.current()
        if cur is None or not getattr(self, "_checkpoint", None):
            return
        from ui.preview_score_worker import PreviewScoreWorker
        self.btn_score_preview.setEnabled(False)
        self.lbl_preview_score.setText("预览评分计算中…")
        self._preview_score_worker = PreviewScoreWorker(cur, self._checkpoint)
        self._preview_score_worker.finished.connect(self._on_preview_scored)
        self._preview_score_worker.error.connect(
            lambda m: (self.lbl_preview_score.setText(f"评分失败: {m}"), self.btn_score_preview.setEnabled(True))
        )
        self._preview_score_worker.start()

    def _on_preview_scored(self, score: float) -> None:
        self.btn_score_preview.setEnabled(True)
        orig = self._original_aesthetic
        if orig is not None:
            delta = score - orig
            sign = "+" if delta >= 0 else ""
            self.lbl_preview_score.setText(f"预览美学 {score:.2f}（原图 {orig:.2f}，{sign}{delta:.2f}）")
        else:
            self.lbl_preview_score.setText(f"预览美学 {score:.2f} / 10")

    def set_image_path(self, path: str | None) -> None:
        self._image_path = path
        self._edit.clear()
        self._original_aesthetic = None
        self._original_radar = {}
        self._preview_radar = {}
        self.lbl_preview_score.clear()
        self.lbl_radar_delta.clear()
        self.radar_preview.set_scores({})
        self.radar_orig.set_scores({})
        self._refresh_history_list()
        self.instruction.setEditText("")
        self.in_ai_goal.clear()
        self.txt_ai_plan.clear()
        self._clear_preview_choices()
        if not path:
            self._bgr = None
            self.canvas.set_image(None)
            return
        self._bgr = read_bgr(path)
        if self._bgr is None:
            return
        self._edit.set_original(self._bgr)
        self.canvas.set_image(self._bgr, None)
        pix = bgr_to_qpixmap(self._bgr, self.lbl_preview_orig.size())
        self.lbl_preview_orig.setPixmap(pix)
        self.lbl_preview.setText("预览")
        self.lbl_preview.setPixmap(QPixmap())

    def fill_analysis(self, result: dict) -> None:
        self._last_result = result
        diag = result["diagnosis"]
        self._coach_report = result.get("coach_report")
        overlay = result.get("composition_overlay")
        self._refs = result.get("references", [])
        self.store_best_reference(self._refs)

        if self._bgr is not None:
            self.canvas.set_image(self._bgr, overlay)
            self.compare.set_user(self._bgr, overlay)
            self.lbl_preview_orig.setPixmap(
                bgr_to_qpixmap(self._bgr, self.lbl_preview_orig.size()))

        if diag.aesthetic_score is not None:
            self.lbl_score.setText(f"{diag.aesthetic_score:.2f} / 10")
            self._original_aesthetic = float(diag.aesthetic_score)
        else:
            self.lbl_score.setText("—" if result.get("has_model") else "未训练")

        if diag.radar:
            self.radar.set_scores(diag.radar)
            self._original_radar = dict(diag.radar)
            self.radar_orig.set_scores(self._original_radar)
            self.radar_preview.set_scores({})
            self.lbl_radar_delta.clear()
            self._preview_radar = {}

        if self._coach_report:
            self.txt_coach.setText(format_coach_report_text(self._coach_report))
        else:
            lines = [diag.summary, ""]
            for it in diag.items:
                lines.append(f"• {it['text']}")
            self.txt_coach.setText("\n".join(lines))

        self._fill_actions(self._coach_report.post_actions if self._coach_report else [])
        self._fill_refs(self._refs)
        self.btn_vlm.setEnabled(True)
        self.btn_ai_edit.setEnabled(self._bgr is not None)
        self.in_ai_goal.setEnabled(self._bgr is not None)
        self.btn_refresh_refs.setEnabled(result.get("retrieval_feat") is not None)
        self.txt_vlm.clear()
        if self._refs:
            self._show_ref_compare(0)
            self.bottom_tabs.setCurrentIndex(0)

    def _show_ref_compare(self, index: int) -> None:
        if index >= len(self._refs):
            return
        ref = self._refs[index]
        path = ref.get("path", "")
        if not path or not Path(path).is_file():
            return
        ref_bgr = read_bgr(path)
        if ref_bgr is None:
            return
        cap = f"参考 AVA {ref.get('score', 0):.1f}"
        if ref.get("scene_zh"):
            cap += f" · {ref['scene_zh']}"
        if ref.get("same_scene"):
            cap += " · 同场景"
        elif ref.get("ref_type") == "inspire":
            cap += " · 跨场景灵感"
        learn_bullets: list[str] = []
        report = self._coach_report
        if report and report.reference_learn:
            learn_bullets.extend(report.reference_learn)
        self.compare.set_learn_bullets(learn_bullets)
        self.compare.set_reference(ref_bgr, f"{cap}")
        self.compare.setVisible(True)

    def _fill_refs(self, refs: list[dict]) -> None:
        self._shown_ref_paths.update(r.get("path", "") for r in refs if r.get("path"))
        for i, lb in enumerate(self.ref_labels):
            lb.setToolTip("")
            if i < len(refs) and Path(refs[i]["path"]).is_file():
                cap = f"AVA {refs[i]['score']:.1f}"
                if refs[i].get("scene_zh"):
                    cap += f" | {refs[i]['scene_zh']}"
                rt = refs[i].get("ref_type", "")
                if refs[i].get("same_scene") or rt == "same_scene":
                    cap += " ✓同场景"
                elif rt == "inspire":
                    cap += " ✦灵感"
                elif rt.startswith("user"):
                    cap += " ★我的参考"
                pix = QPixmap(refs[i]["path"]).scaled(
                    lb.size(), Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
                lb.setPixmap(pix)
                lb.setToolTip(f"点击对比: {cap}")
            else:
                lb.setText("—")
                lb.setPixmap(QPixmap())

    def update_references(self, refs: list[dict]) -> None:
        self._refs = refs
        if self._last_result is not None:
            self._last_result["references"] = refs
        self.store_best_reference(refs)
        self._fill_refs(refs)
        if refs:
            self._show_ref_compare(0)

    def excluded_ref_paths(self) -> set[str]:
        return set(self._shown_ref_paths)

    def _on_ref_click(self, index: int) -> None:
        self._show_ref_compare(index)

    def _clear_actions(self) -> None:
        while self.act_container.count():
            item = self.act_container.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        self._action_buttons.clear()

    def _ai_progress_msgs(self, goal: str) -> list[str]:
        g = goal or ""
        if any(k in g for k in ("裁", "切", "框", "特写")) and any(k in g for k in ("猫", "狗", "人", "后面", "远处")):
            return ["正在理解你要裁哪只…", "在画面里定位目标…", "生成几种特写裁切…"]
        if any(k in g for k in ("调色", "色调", "色彩")):
            return ["正在理解调色方向…", "匹配参考图与预设…", "生成几种色调方案…"]
        return ["正在理解你的描述…", "规划编辑步骤…", "生成预览方案…"]

    def _start_ai_progress(self, goal: str) -> None:
        self._stop_ai_progress()
        self._ai_progress_lines = self._ai_progress_msgs(goal)
        self._ai_progress_idx = 0
        self.txt_ai_plan.setText(self._ai_progress_lines[0])
        self._ai_progress_timer = QTimer(self)
        self._ai_progress_timer.timeout.connect(self._tick_ai_progress)
        self._ai_progress_timer.start(2400)

    def _tick_ai_progress(self) -> None:
        self._ai_progress_idx = min(self._ai_progress_idx + 1, len(self._ai_progress_lines) - 1)
        self.txt_ai_plan.setText(self._ai_progress_lines[self._ai_progress_idx])

    def _stop_ai_progress(self) -> None:
        if self._ai_progress_timer is not None:
            self._ai_progress_timer.stop()
            self._ai_progress_timer.deleteLater()
            self._ai_progress_timer = None

    def _fill_actions(self, actions: list[CoachAction]) -> None:
        self._clear_actions()
        if not actions:
            lbl = QLabel("暂无后期建议，画面表现较好。")
            self.act_container.addWidget(lbl)
            return
        for act in actions[:8]:
            row = QHBoxLayout()
            lbl = QLabel(f"{act.title}：{act.reason[:60]}")
            lbl.setWordWrap(True)
            btn = QPushButton("应用")
            btn.setObjectName("primaryBtn")
            btn.clicked.connect(lambda checked=False, a=act: self._apply_action(a))
            row.addWidget(lbl, stretch=1)
            row.addWidget(btn)
            frame = QFrame()
            frame.setLayout(row)
            self.act_container.addWidget(frame)

    def _push_edit(
        self,
        bgr: np.ndarray,
        label: str,
        steps: list[str],
        recipe_entry: dict | None = None,
    ) -> None:
        self._edit.push(bgr, label, recipe_entry=recipe_entry)
        self._show_preview(bgr, steps)
        self._refresh_history_list()
        if self._auto_preview_analyze and self._edit.depth > 0:
            self._analyze_preview()

    def _save_recipe(self) -> None:
        from PySide6.QtWidgets import QFileDialog, QInputDialog, QMessageBox
        entries = self._edit.recipe_entries()
        if not entries:
            QMessageBox.information(self, "保存配方", "当前没有可保存的编辑步骤。")
            return
        name, ok = QInputDialog.getText(self, "配方名称", "名称:", text="我的配方")
        if not ok:
            return
        recipe = recipe_from_session_entries(entries)
        recipe.name = name.strip() or recipe.name
        path, _ = QFileDialog.getSaveFileName(
            self, "保存编辑配方", str(Path.home() / "coach_recipe.json"), "JSON (*.json)",
        )
        if path:
            save_recipe(path, recipe)

    def _load_recipe(self) -> None:
        from PySide6.QtWidgets import QFileDialog, QMessageBox
        path, _ = QFileDialog.getOpenFileName(
            self, "加载编辑配方", str(Path.home()), "JSON (*.json)",
        )
        if not path:
            return
        try:
            self._loaded_recipe = load_recipe(path)
            QMessageBox.information(
                self, "配方已加载",
                f"「{self._loaded_recipe.name}」共 {len(self._loaded_recipe.steps)} 步\n"
                "点击「应用配方」作用到当前图。",
            )
        except Exception as e:
            QMessageBox.warning(self, "加载失败", str(e))

    def _apply_loaded_recipe(self) -> None:
        if self._bgr is None:
            return
        recipe = getattr(self, "_loaded_recipe", None)
        if recipe is None:
            entries = self._edit.recipe_entries()
            if not entries:
                from PySide6.QtWidgets import QMessageBox
                QMessageBox.information(self, "应用配方", "请先加载配方或先进行编辑。")
                return
            recipe = recipe_from_session_entries(entries)
        base = self._edit.base_image(self._bgr)
        out, steps = apply_recipe(base, recipe)
        self._push_edit(out, recipe.name, steps, recipe_entry=None)

    def current_recipe_name(self) -> str:
        loaded = getattr(self, "_loaded_recipe", None)
        if loaded:
            return loaded.name
        if self._edit.recipe_entries():
            return "当前编辑栈"
        return ""

    def export_xmp_sidecar(self) -> str | None:
        if not self._image_path:
            return None
        from engine.xmp_export import write_xmp_sidecar
        diag = self._last_result.get("diagnosis") if self._last_result else None
        report = self._coach_report
        xmp = write_xmp_sidecar(
            self._image_path,
            aesthetic=getattr(diag, "aesthetic_score", None) if diag else None,
            scene_zh=getattr(diag, "scene_zh", "") if diag else "",
            coach_summary=report.overall if report else "",
            recipe_name=self.current_recipe_name(),
            radar=getattr(diag, "radar", None) if diag else None,
        )
        return str(xmp)

    def _clear_preview_choices(self) -> None:
        self._pending_previews = []
        for lb in self._preview_choice_labels:
            lb.clear()
            lb.setText("")
            lb.setVisible(False)
            lb.setStyleSheet("")

    def _show_preview_choices(self, previews: list[dict]) -> None:
        self._pending_previews = previews
        for i, lb in enumerate(self._preview_choice_labels):
            if i >= len(previews):
                lb.setVisible(False)
                continue
            p = previews[i]
            bgr = p.get("bgr")
            if bgr is None:
                lb.setVisible(False)
                continue
            sign = "+" if p.get("score_delta", 0) >= 0 else ""
            lb.setPixmap(bgr_to_qpixmap(bgr, lb.size()))
            lb.setToolTip(
                f"{p.get('label', '')}\n"
                f"美学 {p.get('score_before', 0):.2f} → {p.get('score', 0):.2f} "
                f"({sign}{p.get('score_delta', 0):.2f})"
            )
            lb.setVisible(True)

    def _on_preview_choice_click(self, index: int) -> None:
        if index < 0 or index >= len(self._pending_previews):
            return
        p = self._pending_previews[index]
        bgr = p.get("bgr")
        if bgr is None:
            return
        label = p.get("label") or "预览方案"
        steps = p.get("steps") or []
        opts_dict = p.get("edit_options") or {}
        entry = entry_from_options(
            EditOptions(**{k: v for k, v in opts_dict.items() if k in EditOptions.__dataclass_fields__}),
            label,
        ) if opts_dict else None
        self._push_edit(bgr, label[:24], steps, recipe_entry=entry)
        self._clear_preview_choices()
        plan = self.txt_ai_plan.toPlainText()
        if plan:
            self.txt_ai_plan.setText(plan + "\n\n已应用： " + label)

    def _run_ai_edit(self) -> None:
        if self._bgr is None:
            return
        goal = self.in_ai_goal.text().strip()
        if not goal:
            from PySide6.QtWidgets import QMessageBox
            QMessageBox.information(self, "AI 帮我改", "请先描述你想要的效果。")
            return
        self._start_edit_worker(goal=goal)

    def _start_edit_worker(
        self,
        *,
        goal: str = "",
        edit_options: EditOptions | None = None,
        label: str = "",
    ) -> None:
        if self._bgr is None:
            return
        from ui.ai_edit_worker import CoachEditWorker

        base = self._edit.base_image(self._bgr)
        diag = self._last_result.get("diagnosis") if self._last_result else None
        ref = self.best_reference_path or ""
        self.btn_ai_edit.setEnabled(False)
        self._clear_preview_choices()
        self._start_ai_progress(goal)
        self._ai_edit_worker = CoachEditWorker(
            base,
            goal=goal,
            edit_options=edit_options,
            diagnosis=diag,
            reference_path=ref or "",
            image_path=self._image_path or "",
            label=label,
        )
        self._ai_edit_worker.finished.connect(self._on_ai_edit_finished)
        self._ai_edit_worker.error.connect(self._on_ai_edit_error)
        self._ai_edit_worker.start()

    def _on_ai_edit_finished(self, result: dict) -> None:
        self._stop_ai_progress()
        self.btn_ai_edit.setEnabled(self._bgr is not None)
        self.txt_ai_plan.setText(result.get("summary") or "")
        if result.get("preview_only") and result.get("previews"):
            src = "VLM" if result.get("planner_source") == "vlm" else "诊断"
            self._show_preview_choices(result["previews"])
            self.txt_steps.setText(f"已生成 {len(result['previews'])} 个方案（{src}），请点击选择")
            return
        bgr = result.get("preview_bgr")
        steps = result.get("steps") or []
        if bgr is not None:
            label = result.get("label") or "AI 改图"
            opts_dict = result.get("edit_options") or {}
            entry = entry_from_options(
                EditOptions(**{k: v for k, v in opts_dict.items() if k in EditOptions.__dataclass_fields__}),
                label,
            ) if opts_dict else None
            self._push_edit(bgr, label, steps, recipe_entry=entry)
            self.txt_ai_plan.setText(
                (result.get("summary") or "") + "\n\n实际步骤： " + "；".join(steps),
            )

    def _on_ai_edit_error(self, message: str) -> None:
        self._stop_ai_progress()
        self.btn_ai_edit.setEnabled(self._bgr is not None)
        self.txt_ai_plan.setText(f"失败: {message}")

    def _apply_action(self, action: CoachAction) -> None:
        if self._bgr is None:
            return
        from dataclasses import replace
        opts = self.diagnosis_for_edit(replace(action.edit_options))
        if opts.smart_crop or opts.smart_grade or opts.greedy_optimize:
            self._start_edit_worker(edit_options=opts, label=action.title)
            return
        base = self._edit.base_image(self._bgr)
        out, steps = apply_edits(base, opts)
        entry = entry_from_options(opts, action.title)
        self._push_edit(out, action.title, steps, recipe_entry=entry)

    def diagnosis_for_edit(self, opts: EditOptions) -> EditOptions:
        diag = self._last_result.get("diagnosis") if self._last_result else None
        if diag is None:
            return opts
        if not opts.composition:
            opts.composition = dict(diag.composition or {})
        if not opts.detections:
            opts.detections = list(diag.detections or [])
        ref = self.best_reference_path
        if ref and not opts.reference_path:
            opts.reference_path = ref
        return opts

    def _apply_instruction(self) -> None:
        if self._bgr is None:
            return
        instr = self.instruction.currentText().strip()
        base = self._edit.base_image(self._bgr)
        opts = EditOptions(
            preset=self.preset_combo.currentText(),
            instruction=instr,
        )
        out, steps = apply_edits(base, opts)
        label = instr[:24] if instr else opts.preset
        entry = entry_from_options(opts, label) if (instr or opts.preset != "原图") else None
        self._push_edit(out, label, steps, recipe_entry=entry)

    def _undo_edit(self) -> None:
        if self._edit.undo():
            cur = self._edit.current()
            if cur is not None and self._edit.depth > 0:
                self._show_preview(cur, ["已撤销一步"])
            else:
                self.lbl_preview.setPixmap(QPixmap())
                self.lbl_preview.setText("预览")
                self.txt_steps.clear()
                self.lbl_preview_score.clear()
                self.lbl_radar_delta.clear()
                self.radar_preview.set_scores({})
            self._refresh_history_list()

    def _show_preview(self, bgr: np.ndarray, steps: list[str]) -> None:
        self.lbl_preview.setPixmap(bgr_to_qpixmap(bgr, self.lbl_preview.size()))
        self.txt_steps.setText("；".join(steps))

    def store_best_reference(self, refs: list[dict]) -> None:
        from engine.reference_pick import pick_grade_reference
        path = pick_grade_reference(refs)
        self._best_ref_path = path or None

    @property
    def best_reference_path(self) -> str | None:
        return getattr(self, "_best_ref_path", None)

    def set_vlm_text(self, text: str) -> None:
        self.txt_vlm.setText(text)

    def append_vlm_learn(self, vlm_ui_text: str) -> None:
        """VLM 完成后追加教学要点到对比区。"""
        bullets: list[str] = []
        if self._coach_report and self._coach_report.reference_learn:
            bullets.extend(self._coach_report.reference_learn)
        if "【参考图学什么】" in vlm_ui_text:
            part = vlm_ui_text.split("【参考图学什么】", 1)[-1].split("\n【")[0].strip()
            if part:
                bullets.append(part.replace("• ", "").strip())
        if "【构图分析】" in vlm_ui_text:
            part = vlm_ui_text.split("【构图分析】", 1)[-1].split("\n【")[0].strip()
            if part:
                bullets.append(part)
        if bullets:
            self.compare.set_learn_bullets(bullets[:5])

    def set_vlm_enabled(self, enabled: bool) -> None:
        self.btn_vlm.setEnabled(enabled)

