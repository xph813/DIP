"""实时摄像头引导 Tab。"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from configs.loader import load_config
from dip.overlays import draw_guide_overlay
from models.loader import ModelManager


def bgr_to_qpixmap(bgr: np.ndarray, size) -> QPixmap:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    qimg = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()
    return QPixmap.fromImage(qimg).scaled(
        size, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation,
    )


class CameraTab(QWidget):
    def __init__(self, parent=None, on_send_to_coach=None):
        super().__init__(parent)
        self._on_send_to_coach = on_send_to_coach
        cfg = load_config("default.yaml")
        self.checkpoint = str(Path(cfg["project_root"]) / cfg["inference"]["checkpoint"])
        self._cfg = cfg
        self._cap: cv2.VideoCapture | None = None
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._on_frame)
        self._mgr = ModelManager()
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        top = QHBoxLayout()
        self.btn_start = QPushButton("打开摄像头")
        self.btn_stop = QPushButton("停止")
        self.btn_stop.setEnabled(False)
        self.btn_score = QPushButton("评估当前帧")
        self.btn_score.setEnabled(False)
        self.btn_scene = QPushButton("识别场景")
        self.btn_scene.setEnabled(False)
        self.btn_capture = QPushButton("抓拍 → Coach 详析")
        self.btn_capture.setEnabled(False)
        self.btn_start.clicked.connect(self._start)
        self.btn_stop.clicked.connect(self._stop)
        self.btn_score.clicked.connect(self._score_frame)
        self.btn_scene.clicked.connect(self._detect_scene)
        self.btn_capture.clicked.connect(self._capture_to_coach)
        top.addWidget(self.btn_start)
        top.addWidget(self.btn_stop)
        top.addWidget(self.btn_score)
        top.addWidget(self.btn_scene)
        top.addWidget(self.btn_capture)
        self.chk_thirds = QCheckBox("三分法网格")
        self.chk_thirds.setChecked(True)
        self.chk_horizon = QCheckBox("水平仪")
        self.chk_horizon.setChecked(True)
        self.chk_live_coach = QCheckBox("实时美学/场景提示")
        self.chk_live_coach.setChecked(False)
        self._live_timer = QTimer(self)
        self._live_timer.setInterval(3000)
        self._live_timer.timeout.connect(self._live_coach_tick)
        self.chk_live_coach.toggled.connect(self._toggle_live_coach)
        top.addWidget(self.chk_thirds)
        top.addWidget(self.chk_horizon)
        top.addWidget(self.chk_live_coach)
        top.addStretch()
        layout.addLayout(top)

        self.preview = QLabel("摄像头预览")
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview.setMinimumSize(640, 480)
        self.preview.setStyleSheet("background:#111; color:#888; border:1px solid #444;")
        layout.addWidget(self.preview, stretch=1)

        info = QGroupBox("实时信息")
        il = QVBoxLayout(info)
        self.lbl_info = QLabel("未启动")
        self.lbl_score = QLabel("美学分: —")
        self.lbl_scene = QLabel("场景: —")
        il.addWidget(self.lbl_info)
        il.addWidget(self.lbl_score)
        il.addWidget(self.lbl_scene)
        layout.addWidget(info)

        self._last_frame: np.ndarray | None = None

    def _start(self) -> None:
        self._cap = cv2.VideoCapture(0)
        if not self._cap.isOpened():
            self.lbl_info.setText("无法打开摄像头 (索引 0)")
            self._cap = None
            return
        self._timer.start(33)
        self.btn_start.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.btn_score.setEnabled(True)
        self.btn_scene.setEnabled(True)
        self.btn_capture.setEnabled(True)
        self.lbl_info.setText("预览中 — 请构图并观察水平仪")
        if self.chk_live_coach.isChecked():
            self._live_timer.start()

    def _stop(self) -> None:
        self._timer.stop()
        self._live_timer.stop()
        if self._cap:
            self._cap.release()
            self._cap = None
        self.btn_start.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self.btn_score.setEnabled(False)
        self.btn_scene.setEnabled(False)
        self.btn_capture.setEnabled(False)
        self.lbl_info.setText("已停止")

    def _toggle_live_coach(self, on: bool) -> None:
        if on and self._cap and self._cap.isOpened():
            self._live_timer.start()
            self._live_coach_tick()
        else:
            self._live_timer.stop()

    def _live_coach_tick(self) -> None:
        if self._last_frame is None:
            return
        if Path(self.checkpoint).is_file():
            try:
                rgb = cv2.cvtColor(self._last_frame, cv2.COLOR_BGR2RGB)
                pil = Image.fromarray(rgb)
                model = self._mgr.load_aesthetic(self.checkpoint)
                score, _ = model.predict_image(
                    pil, self._mgr.device,
                    self._cfg["model"]["resize_short"],
                    self._cfg["model"]["input_size"],
                )
                self._mgr.unload_aesthetic()
                self.lbl_score.setText(f"美学分: {score:.2f} / 10")
            except Exception:
                pass
        scene_ckpt = self._cfg["paths"].get("scene_checkpoint", "")
        if self._cfg.get("inference", {}).get("use_scene_head") and Path(scene_ckpt).is_file():
            try:
                rgb = cv2.cvtColor(self._last_frame, cv2.COLOR_BGR2RGB)
                pil = Image.fromarray(rgb)
                label, zh, conf = self._mgr.run_scene(
                    pil, scene_ckpt,
                    self._cfg["model"]["resize_short"],
                    self._cfg["model"]["input_size"],
                )
                self._mgr.unload_scene()
                self.lbl_scene.setText(f"场景: {zh} ({conf:.0%})")
            except Exception:
                pass

    def _on_frame(self) -> None:
        if not self._cap:
            return
        ok, frame = self._cap.read()
        if not ok:
            return
        self._last_frame = frame
        vis = draw_guide_overlay(
            frame,
            show_thirds=self.chk_thirds.isChecked(),
            show_horizon=self.chk_horizon.isChecked(),
        )
        self.preview.setPixmap(bgr_to_qpixmap(vis, self.preview.size()))

    def _score_frame(self) -> None:
        if self._last_frame is None or not Path(self.checkpoint).is_file():
            self.lbl_score.setText("美学分: 无法评估")
            return
        self.lbl_score.setText("美学分: 计算中…")
        self.btn_score.setEnabled(False)
        try:
            rgb = cv2.cvtColor(self._last_frame, cv2.COLOR_BGR2RGB)
            pil = Image.fromarray(rgb)
            model = self._mgr.load_aesthetic(self.checkpoint)
            score, _ = model.predict_image(
                pil, self._mgr.device,
                self._cfg["model"]["resize_short"],
                self._cfg["model"]["input_size"],
            )
            self._mgr.unload_aesthetic()
            self.lbl_score.setText(f"美学分: {score:.2f} / 10")
        except Exception as e:
            self.lbl_score.setText(f"美学分: 失败 ({e})")
        finally:
            self.btn_score.setEnabled(True)

    def _detect_scene(self) -> None:
        if self._last_frame is None:
            return
        scene_ckpt = self._cfg["paths"].get("scene_checkpoint", "")
        if not self._cfg.get("inference", {}).get("use_scene_head") or not Path(scene_ckpt).is_file():
            self.lbl_info.setText("场景头未启用或未训练")
            return
        self.btn_scene.setEnabled(False)
        self.lbl_info.setText("场景识别中…")
        try:
            rgb = cv2.cvtColor(self._last_frame, cv2.COLOR_BGR2RGB)
            pil = Image.fromarray(rgb)
            label, zh, conf = self._mgr.run_scene(
                pil, scene_ckpt,
                self._cfg["model"]["resize_short"],
                self._cfg["model"]["input_size"],
            )
            self._mgr.unload_scene()
            self.lbl_info.setText(f"场景: {zh} ({label}, {conf:.0%}) — 可抓拍后 Coach 详析")
        except Exception as e:
            self.lbl_info.setText(f"场景识别失败: {e}")
        finally:
            self.btn_scene.setEnabled(True)

    def _capture_to_coach(self) -> None:
        if self._last_frame is None:
            return
        import tempfile
        fd, path = tempfile.mkstemp(suffix=".jpg", prefix="coach_capture_")
        import os
        os.close(fd)
        cv2.imwrite(path, self._last_frame)
        self.lbl_info.setText(f"已抓拍 → 跳转 Coach 详析")
        if self._on_send_to_coach:
            self._on_send_to_coach(path)

    def closeEvent(self, event) -> None:
        self._stop()
        super().closeEvent(event)
