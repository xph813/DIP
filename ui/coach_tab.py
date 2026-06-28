"""摄影 Coach 主 Tab：单页 Coach + 发散能力。"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtWidgets import (
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from configs.loader import load_config
from dip.image_io import FILE_DIALOG_FILTER
from engine.export_report import export_markdown, save_report
from ui.batch_dialog import BatchResultDialog
from ui.batch_worker import BatchAnalyzeWorker
from ui.coach_panel import CoachPanel
from ui.compare_dialog import CompareDialog
from ui.compare_worker import CompareAnalyzeWorker
from ui.creative_panel import CreativePanel
from ui.pix2pix_worker import Pix2PixWorker
from ui.ref_refresh_worker import RefRefreshWorker
from ui.vlm_worker import VlmWorker
from ui.worker import AnalyzeWorker


class CoachTab(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        cfg = load_config("default.yaml")
        self.checkpoint = str(Path(cfg["project_root"]) / cfg["inference"]["checkpoint"])
        self.image_path: str | None = None
        self._last_result: dict | None = None
        self._worker: AnalyzeWorker | None = None
        self._vlm_worker: VlmWorker | None = None
        self._pix_worker: Pix2PixWorker | None = None
        self._ref_worker: RefRefreshWorker | None = None
        self._batch_worker: BatchAnalyzeWorker | None = None
        self._recipe_batch_worker = None
        self._compare_worker: CompareAnalyzeWorker | None = None
        self._build_ui()
        self._check_checkpoint()

    @staticmethod
    def _vline() -> QFrame:
        line = QFrame()
        line.setFrameShape(QFrame.Shape.VLine)
        line.setStyleSheet("color:#353b48;")
        return line

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(8)

        toolbar = QFrame()
        toolbar.setObjectName("toolbarFrame")
        top = QHBoxLayout(toolbar)
        top.setContentsMargins(8, 6, 8, 6)
        top.setSpacing(6)

        self.btn_open = QPushButton("选择图片")
        self.btn_analyze = QPushButton("开始分析")
        self.btn_analyze.setObjectName("primaryBtn")
        self.btn_analyze.setEnabled(False)
        self.btn_batch = QPushButton("批量")
        self.btn_album = QPushButton("相册")
        self.btn_compare = QPushButton("连拍")
        self.btn_export = QPushButton("导出")
        self.btn_export.setEnabled(False)
        self.btn_xmp = QPushButton("XMP")
        self.btn_xmp.setEnabled(False)
        self.btn_recipe_batch = QPushButton("配方批量")
        self.btn_save_session = QPushButton("存会话")
        self.btn_save_session.setEnabled(False)
        self.btn_load_session = QPushButton("加载会话")
        self.btn_settings = QPushButton("设置")

        for b in (self.btn_batch, self.btn_album, self.btn_compare, self.btn_export,
                  self.btn_xmp, self.btn_recipe_batch, self.btn_save_session,
                  self.btn_load_session, self.btn_settings):
            b.setObjectName("ghostBtn")

        self.btn_open.clicked.connect(self._open_image)
        self.btn_analyze.clicked.connect(self._analyze)
        self.btn_batch.clicked.connect(self._batch_analyze)
        self.btn_album.clicked.connect(self._album_project)
        self.btn_compare.clicked.connect(self._compare_shots)
        self.btn_export.clicked.connect(self._export_report)
        self.btn_xmp.clicked.connect(self._export_xmp)
        self.btn_recipe_batch.clicked.connect(self._recipe_batch)
        self.btn_settings.clicked.connect(self._open_settings)
        self.btn_save_session.clicked.connect(self._save_session)
        self.btn_load_session.clicked.connect(self._load_session)

        top.addWidget(self.btn_open)
        top.addWidget(self.btn_analyze)
        top.addWidget(self._vline())
        top.addWidget(self.btn_batch)
        top.addWidget(self.btn_album)
        top.addWidget(self.btn_compare)
        top.addWidget(self._vline())
        top.addWidget(self.btn_export)
        top.addWidget(self.btn_xmp)
        top.addWidget(self.btn_recipe_batch)
        top.addWidget(self._vline())
        top.addWidget(self.btn_save_session)
        top.addWidget(self.btn_load_session)
        top.addWidget(self.btn_settings)
        top.addStretch()
        layout.addWidget(toolbar)

        self.status_label = QLabel("选择照片或 RAW 原片 → 开始分析（支持 Sony / Nikon / Canon / DJI 等）")
        self.status_label.setObjectName("statusBar")
        layout.addWidget(self.status_label)

        self.panel = CoachPanel()
        self.panel.set_checkpoint(self.checkpoint)
        self.panel.btn_vlm.clicked.connect(self._run_vlm)
        self.panel.btn_refresh_refs.clicked.connect(self._refresh_refs)
        layout.addWidget(self.panel, stretch=1)

        self.creative = CreativePanel()
        self.panel.bottom_tabs.addTab(self.creative, "创意改图")
        self.creative.btn_run.clicked.connect(self._run_creative)

    def _check_checkpoint(self) -> None:
        if not Path(self.checkpoint).is_file():
            self.status_label.setText(
                f"⚠ 未找到美学权重 {self.checkpoint} — 仍可看 DIP 诊断"
            )

    def load_image_and_analyze(self, path: str) -> None:
        """相机 Tab / 批量结果跳转。"""
        if not path or not Path(path).is_file():
            return
        self.image_path = path
        self._last_result = None
        self.panel.set_image_path(path)
        self.panel.txt_coach.clear()
        self.panel.txt_vlm.clear()
        self.panel.btn_vlm.setEnabled(False)
        self.btn_export.setEnabled(False)
        self.creative.set_image(path)
        self.btn_analyze.setEnabled(True)
        self._analyze()

    def _open_image(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "选择图片", str(Path.home()), FILE_DIALOG_FILTER,
        )
        if not path:
            return
        self.image_path = path
        self._last_result = None
        self.panel.set_image_path(path)
        self.panel.txt_coach.clear()
        self.panel.txt_vlm.clear()
        self.panel.btn_vlm.setEnabled(False)
        self.btn_export.setEnabled(False)
        self.creative.set_image(path)
        self.btn_analyze.setEnabled(True)
        self.status_label.setText(f"已选择: {path} — 点击「开始分析」")

    def _analyze(self) -> None:
        if not self.image_path:
            return
        self.btn_analyze.setEnabled(False)
        self.panel.btn_vlm.setEnabled(False)
        self.status_label.setText("分析中（只读，不改图）…")
        self._worker = AnalyzeWorker(self.image_path, self.checkpoint)
        self._worker.finished.connect(self._on_analyze_done)
        self._worker.error.connect(self._on_error)
        self._worker.start()

    def _on_analyze_done(self, result: dict) -> None:
        self._last_result = result
        self.panel.fill_analysis(result)
        self.btn_analyze.setEnabled(True)
        self.btn_export.setEnabled(True)
        self.btn_xmp.setEnabled(True)
        self.btn_save_session.setEnabled(True)
        n_same = sum(1 for r in result.get("references", []) if r.get("same_scene"))
        n_inspire = sum(1 for r in result.get("references", []) if r.get("ref_type") == "inspire")
        self.status_label.setText(
            f"分析完成 — 参考 {len(result.get('references', []))} 张"
            f"（同场景 {n_same} · 跨场景灵感 {n_inspire}）· 可换一批或应用建议预览"
        )

    def _refresh_refs(self) -> None:
        if not self._last_result or self._last_result.get("retrieval_feat") is None:
            return
        feat = self._last_result["retrieval_feat"]
        if isinstance(feat, list):
            feat = np.array(feat, dtype=np.float32)
        diag = self._last_result["diagnosis"]
        self.panel.btn_refresh_refs.setEnabled(False)
        self.status_label.setText("换一批参考图…")
        self._ref_worker = RefRefreshWorker(
            feat,
            scene_label=diag.scene_label,
            composition_rules=diag.composition_rules or [],
            exclude_paths=self.panel.excluded_ref_paths(),
            image_path=self.image_path or "",
        )
        self._ref_worker.finished.connect(self._on_refs_refreshed)
        self._ref_worker.error.connect(lambda m: (
            self.status_label.setText(f"换参考失败: {m}"),
            self.panel.btn_refresh_refs.setEnabled(True),
        ))
        self._ref_worker.start()

    def _on_refs_refreshed(self, refs: list[dict]) -> None:
        self.panel.update_references(refs)
        if self._last_result:
            self._last_result["references"] = refs
            report = self._last_result.get("coach_report")
            if report and refs:
                from engine.coach_report import build_reference_learn_bullets
                report.reference_learn = build_reference_learn_bullets(
                    refs[0], self._last_result["diagnosis"],
                )
                from engine.coach_report import format_coach_report_text
                self.panel.txt_coach.setText(format_coach_report_text(report))
        self.panel.btn_refresh_refs.setEnabled(True)
        self.status_label.setText(f"已换一批参考 — 共 {len(refs)} 张")

    def _batch_analyze(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "选择相册文件夹")
        if not folder:
            return
        self.btn_batch.setEnabled(False)
        self.btn_album.setEnabled(False)
        self.status_label.setText("批量分析中…")
        self._batch_worker = BatchAnalyzeWorker(folder, self.checkpoint)
        self._batch_worker.progress.connect(
            lambda i, n, name: self.status_label.setText(f"批量分析 {i}/{n}: {name}")
        )
        self._batch_worker.finished.connect(self._on_batch_done)
        self._batch_worker.error.connect(self._on_batch_err)
        self._batch_worker.start()

    def _on_batch_done(self, results: list[dict]) -> None:
        self.btn_batch.setEnabled(True)
        self.btn_album.setEnabled(True)
        self.status_label.setText(f"批量完成 — {len(results)} 张")
        self._last_batch_results = results
        dlg = BatchResultDialog(results, self)
        dlg.exec()

    def _album_project(self) -> None:
        if getattr(self, "_last_batch_results", None):
            from ui.album_project_dialog import AlbumProjectDialog
            AlbumProjectDialog(self._last_batch_results, self).exec()
            return
        folder = QFileDialog.getExistingDirectory(self, "选择相册文件夹（相册项目）")
        if not folder:
            return
        self.btn_album.setEnabled(False)
        self.btn_batch.setEnabled(False)
        self.status_label.setText("相册项目分析中…")
        self._batch_worker = BatchAnalyzeWorker(folder, self.checkpoint)
        self._batch_worker.progress.connect(
            lambda i, n, name: self.status_label.setText(f"相册项目 {i}/{n}: {name}")
        )
        self._batch_worker.finished.connect(self._on_album_batch_done)
        self._batch_worker.error.connect(self._on_batch_err)
        self._batch_worker.start()

    def _on_album_batch_done(self, results: list[dict]) -> None:
        self.btn_batch.setEnabled(True)
        self.btn_album.setEnabled(True)
        self._last_batch_results = results
        self.status_label.setText(f"相册项目完成 — {len(results)} 张")
        from ui.album_project_dialog import AlbumProjectDialog
        AlbumProjectDialog(results, self).exec()

    def _export_xmp(self) -> None:
        if not self.image_path:
            return
        try:
            path = self.panel.export_xmp_sidecar()
            if path:
                self.status_label.setText(f"XMP 侧车已导出: {path}")
        except Exception as e:
            QMessageBox.warning(self, "XMP 导出失败", str(e))

    def _recipe_batch(self) -> None:
        from engine.edit_recipe import load_recipe
        from ui.recipe_batch_worker import RecipeBatchWorker
        recipe_path, _ = QFileDialog.getOpenFileName(
            self, "选择编辑配方", str(Path.home()), "JSON (*.json)",
        )
        if not recipe_path:
            return
        folder = QFileDialog.getExistingDirectory(self, "选择要批量处理的文件夹")
        if not folder:
            return
        out_dir = QFileDialog.getExistingDirectory(self, "选择输出文件夹")
        if not out_dir:
            return
        try:
            recipe = load_recipe(recipe_path)
        except Exception as e:
            QMessageBox.warning(self, "配方无效", str(e))
            return
        self.btn_recipe_batch.setEnabled(False)
        self.status_label.setText(f"批量应用配方「{recipe.name}」…")
        self._recipe_batch_worker = RecipeBatchWorker(folder, recipe, out_dir)
        self._recipe_batch_worker.progress.connect(
            lambda i, n, name: self.status_label.setText(f"配方批量 {i}/{n}: {name}")
        )
        self._recipe_batch_worker.finished.connect(self._on_recipe_batch_done)
        self._recipe_batch_worker.error.connect(self._on_recipe_batch_err)
        self._recipe_batch_worker.start()

    def _on_recipe_batch_done(self, paths: list[str]) -> None:
        self.btn_recipe_batch.setEnabled(True)
        self.status_label.setText(f"配方批量完成 — {len(paths)} 张已输出")
        QMessageBox.information(self, "完成", f"已处理 {len(paths)} 张，输出目录见对话框选择。")

    def _on_recipe_batch_err(self, msg: str) -> None:
        self.btn_recipe_batch.setEnabled(True)
        QMessageBox.warning(self, "配方批量失败", msg)
        self.status_label.setText("配方批量失败")

    def _on_batch_err(self, msg: str) -> None:
        self.btn_batch.setEnabled(True)
        self.btn_album.setEnabled(True)
        QMessageBox.warning(self, "批量分析失败", msg)
        self.status_label.setText("批量分析失败")

    def _compare_shots(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            self, "连拍对比（选 2–3 张）", str(Path.home()), FILE_DIALOG_FILTER,
        )
        if len(paths) < 2:
            QMessageBox.information(self, "提示", "请至少选择 2 张图片")
            return
        self.btn_compare.setEnabled(False)
        self.status_label.setText("连拍对比分析中…")
        self._compare_worker = CompareAnalyzeWorker(paths[:3], self.checkpoint)
        self._compare_worker.finished.connect(self._on_compare_done)
        self._compare_worker.error.connect(self._on_compare_err)
        self._compare_worker.start()

    def _on_compare_done(self, results: list[dict]) -> None:
        self.btn_compare.setEnabled(True)
        self.status_label.setText("连拍对比完成")
        CompareDialog(results, self).exec()

    def _on_compare_err(self, msg: str) -> None:
        self.btn_compare.setEnabled(True)
        QMessageBox.warning(self, "连拍对比失败", msg)

    def _open_settings(self) -> None:
        from ui.settings_dialog import SettingsDialog
        dlg = SettingsDialog(self)
        if dlg.exec():
            dlg.apply()
            self.status_label.setText("设置已保存 — 换一批参考时将使用新配置")

    def _export_report(self) -> None:
        if not self._last_result or not self.image_path:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "导出 Markdown 报告", str(Path.home() / "coach_report.md"),
            "Markdown (*.md)",
        )
        if not path:
            return
        diag = self._last_result["diagnosis"]
        report = self._last_result.get("coach_report")
        md = export_markdown(
            self.image_path, diag, report,
            references=self._last_result.get("references"),
            vlm_text=self.panel.txt_vlm.toPlainText(),
            weak_drills=report.weak_drills if report else None,
            rag_tips=report.rag_tips if report else None,
            ref_learn=report.reference_learn if report else None,
        )
        save_report(path, md)
        self.status_label.setText(f"报告已导出: {path}")

    def _save_session(self) -> None:
        if not self._last_result or not self.image_path:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "保存 Coach 会话", str(Path.home() / "coach_session.json"),
            "JSON (*.json)",
        )
        if not path:
            return
        import cv2
        import tempfile
        snap = self.panel.get_session_snapshot()
        preview_path = ""
        cur = self.panel._edit.current()
        if cur is not None and self.panel._edit.depth > 0:
            fd, preview_path = tempfile.mkstemp(suffix=".jpg", prefix="coach_sess_")
            import os
            os.close(fd)
            cv2.imwrite(preview_path, cur)
        from engine.coach_session import build_session_payload, save_session
        payload = build_session_payload(
            self.image_path, self._last_result,
            vlm_text=snap.get("vlm_text", ""),
            preview_path=preview_path,
            preview_radar=snap.get("preview_radar"),
            edit_labels=snap.get("edit_history"),
        )
        save_session(path, payload)
        self.status_label.setText(f"会话已保存: {path}")

    def _load_session(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "加载 Coach 会话", str(Path.home()),
            "JSON (*.json)",
        )
        if not path:
            return
        from engine.coach_session import load_session
        payload = load_session(path)
        img = payload.get("image_path", "")
        if not img or not Path(img).is_file():
            QMessageBox.warning(self, "加载失败", f"原图不存在: {img}")
            return
        self.image_path = img
        self.panel.set_image_path(img)
        self.panel.restore_from_session(payload)
        self.creative.set_image(img)
        self.btn_analyze.setEnabled(True)
        self.btn_export.setEnabled(True)
        self.btn_save_session.setEnabled(True)
        prev = payload.get("preview_path", "")
        if prev and Path(prev).is_file():
            from dip.image_io import read_bgr
            bgr = read_bgr(prev)
            if bgr is not None:
                self.panel.load_preview_from_session(bgr)
        self.status_label.setText(f"会话已加载 — 可继续微调或重新分析")

    def _run_vlm(self) -> None:
        if not self.image_path or self._last_result is None:
            return
        diag = self._last_result["diagnosis"]
        self.panel.btn_vlm.setEnabled(False)
        self.panel.set_vlm_text("加载 Qwen2.5-VL 并生成点评…")
        self._vlm_worker = VlmWorker(
            self.image_path, diag,
            coach_report=self._last_result.get("coach_report"),
            references=self._last_result.get("references", []),
        )
        self._vlm_worker.finished.connect(lambda t: (
            self.panel.set_vlm_text(t),
            self.panel.append_vlm_learn(t),
            self.panel.set_vlm_enabled(True),
        ))
        self._vlm_worker.error.connect(lambda m: (
            self.panel.set_vlm_text(f"VLM 失败: {m}"),
            self.panel.set_vlm_enabled(True),
        ))
        self._vlm_worker.start()

    def _run_creative(self) -> None:
        if not self.image_path:
            return
        if not self.creative.chk_generative.isChecked():
            QMessageBox.warning(
                self, "提示",
                "创意改图使用扩散模型，可能严重失真。\n"
                "摄影后期请用上方建议卡片或指令栏。\n\n"
                "若确需创意效果，请勾选确认框后再试。",
            )
            return
        instruction = self.creative.instruction.currentText().strip()
        if not instruction:
            QMessageBox.warning(self, "提示", "请输入英文创意指令")
            return
        self.creative.btn_run.setEnabled(False)
        self.status_label.setText("生成式改图中（首次加载较慢）…")
        self._pix_worker = Pix2PixWorker(
            self.image_path, instruction, force_generative=True,
        )
        self._pix_worker.status.connect(self.status_label.setText)
        self._pix_worker.finished.connect(self._on_creative_done)
        self._pix_worker.error.connect(self._on_creative_err)
        self._pix_worker.start()

    def _on_creative_done(self, qimage) -> None:
        self.creative.show_result(qimage)
        self.status_label.setText("创意改图完成 — 请查看高级区预览")
        self.creative.btn_run.setEnabled(True)

    def _on_creative_err(self, msg: str) -> None:
        QMessageBox.warning(self, "创意改图失败", msg)
        self.creative.btn_run.setEnabled(True)

    def _on_error(self, msg: str) -> None:
        QMessageBox.critical(self, "错误", msg)
        self.status_label.setText("分析失败")
        self.btn_analyze.setEnabled(True)
