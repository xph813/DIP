"""教练画布：原图 + 三分法/主体/水平仪叠加 + 参考对比。"""
from __future__ import annotations

import cv2
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import QCheckBox, QHBoxLayout, QLabel, QSplitter, QTextEdit, QVBoxLayout, QWidget


def bgr_to_qpixmap(bgr: np.ndarray, size) -> QPixmap:
    rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    h, w, ch = rgb.shape
    qimg = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()
    return QPixmap.fromImage(qimg).scaled(
        size, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation,
    )


def draw_coach_overlay(
    bgr: np.ndarray,
    overlay: dict | None,
    *,
    show_thirds: bool = True,
    show_subject: bool = True,
    show_horizon: bool = False,
) -> np.ndarray:
    out = bgr.copy()
    h, w = out.shape[:2]
    if not overlay:
        if show_thirds or show_horizon:
            from dip.overlays import draw_guide_overlay
            return draw_guide_overlay(out, show_thirds=show_thirds, show_horizon=show_horizon)
        return out

    if show_horizon:
        angle = float(overlay.get("horizon_angle", 0))
        cx, cy = w // 2, h // 2
        length = int(w * 0.42)
        rad = np.radians(angle)
        x1 = int(cx - length * np.cos(rad))
        y1 = int(cy - length * np.sin(rad))
        x2 = int(cx + length * np.cos(rad))
        y2 = int(cy + length * np.sin(rad))
        color = (80, 200, 255) if abs(angle) <= 2 else (80, 80, 255)
        cv2.line(out, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
        cv2.putText(out, f"{angle:+.1f}°", (10, h - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)

    if show_thirds:
        c = (0, 255, 180)
        for i in (1, 2):
            x, y = w * i // 3, h * i // 3
            cv2.line(out, (x, 0), (x, h), c, 1, cv2.LINE_AA)
            cv2.line(out, (0, y), (w, y), c, 1, cv2.LINE_AA)
        rot_pt = overlay.get("rot_highlight")
        for i, (px, py) in enumerate(overlay.get("thirds_points", [])):
            is_rot = rot_pt and abs(px - rot_pt[0]) < 2 and abs(py - rot_pt[1]) < 2
            color = (0, 255, 255) if is_rot else (0, 200, 255)
            radius = 12 if is_rot else 8
            cv2.circle(out, (int(px), int(py)), radius, color, 2, cv2.LINE_AA)
            cv2.putText(out, str(i + 1), (int(px) - 4, int(py) + 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)
        if overlay.get("has_rot") and rot_pt:
            cv2.putText(out, "RoT", (int(rot_pt[0]) - 16, int(rot_pt[1]) - 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)

    if show_subject:
        cx, cy = overlay.get("centroid_px", (w / 2, h / 2))
        cv2.circle(out, (int(cx), int(cy)), 10, (0, 140, 255), 2, cv2.LINE_AA)
        ntx, nty = overlay.get("nearest_third", (cx, cy))
        cv2.arrowedLine(out, (int(cx), int(cy)), (int(ntx), int(nty)), (255, 180, 0), 2, tipLength=0.15)
        dist = overlay.get("move_dist_px", 0)
        if dist and dist > 15:
            cv2.putText(out, f"移向交点 ~{int(dist)}px", (int(cx) + 8, int(cy) - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 180, 0), 1, cv2.LINE_AA)
    return out


class CoachCanvas(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._bgr: np.ndarray | None = None
        self._overlay: dict | None = None
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        row = QHBoxLayout()
        self.chk_thirds = QCheckBox("三分法网格")
        self.chk_thirds.setChecked(True)
        self.chk_subject = QCheckBox("主体重心")
        self.chk_subject.setChecked(True)
        self.chk_horizon = QCheckBox("水平仪")
        self.chk_horizon.setChecked(False)
        self.chk_thirds.stateChanged.connect(self._refresh)
        self.chk_subject.stateChanged.connect(self._refresh)
        self.chk_horizon.stateChanged.connect(self._refresh)
        row.addWidget(self.chk_thirds)
        row.addWidget(self.chk_subject)
        row.addWidget(self.chk_horizon)
        row.addStretch()
        layout.addLayout(row)

        self.lbl = QLabel("原图")
        self.lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl.setMinimumSize(400, 360)
        self.lbl.setStyleSheet("border:1px solid #444; background:#222; color:#888;")
        layout.addWidget(self.lbl, stretch=1)

    def set_image(self, bgr: np.ndarray | None, overlay: dict | None = None) -> None:
        self._bgr = bgr
        self._overlay = overlay
        self._refresh()

    def _refresh(self) -> None:
        if self._bgr is None:
            self.lbl.setText("原图")
            self.lbl.setPixmap(QPixmap())
            return
        vis = draw_coach_overlay(
            self._bgr, self._overlay,
            show_thirds=self.chk_thirds.isChecked(),
            show_subject=self.chk_subject.isChecked(),
            show_horizon=self.chk_horizon.isChecked(),
        )
        self.lbl.setPixmap(bgr_to_qpixmap(vis, self.lbl.size()))

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._refresh()


class ReferenceCompareView(QWidget):
    """用户图 vs 参考图并排对比 + 教学 bullet。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._user_bgr: np.ndarray | None = None
        self._user_overlay: dict | None = None
        self._ref_bgr: np.ndarray | None = None
        self._ref_overlay: dict | None = None
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        row = QHBoxLayout()
        self.chk_thirds = QCheckBox("三分法")
        self.chk_thirds.setChecked(True)
        self.chk_subject = QCheckBox("主体重心")
        self.chk_subject.setChecked(True)
        self.chk_thirds.stateChanged.connect(self._refresh)
        self.chk_subject.stateChanged.connect(self._refresh)
        row.addWidget(self.chk_thirds)
        row.addWidget(self.chk_subject)
        row.addStretch()
        layout.addLayout(row)

        split = QSplitter(Qt.Orientation.Horizontal)
        self.lbl_user = QLabel("你的照片")
        self.lbl_user.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_user.setMinimumSize(280, 240)
        self.lbl_user.setStyleSheet("border:1px solid #444; background:#222; color:#888;")
        self.lbl_ref = QLabel("参考图")
        self.lbl_ref.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_ref.setMinimumSize(280, 240)
        self.lbl_ref.setStyleSheet("border:1px solid #444; background:#222; color:#888;")
        split.addWidget(self.lbl_user)
        split.addWidget(self.lbl_ref)
        split.setSizes([400, 400])
        layout.addWidget(split, stretch=1)

        self.lbl_hint = QLabel("点击参考图缩略图可在此对比构图")
        self.lbl_hint.setStyleSheet("color:#888; font-size:11px;")
        layout.addWidget(self.lbl_hint)

        self.txt_learn = QTextEdit()
        self.txt_learn.setReadOnly(True)
        self.txt_learn.setMaximumHeight(72)
        self.txt_learn.setPlaceholderText("参考图教学要点…")
        layout.addWidget(self.txt_learn)

    def set_user(self, bgr: np.ndarray | None, overlay: dict | None = None) -> None:
        self._user_bgr = bgr
        self._user_overlay = overlay
        self._refresh()

    def set_reference(self, bgr: np.ndarray | None, caption: str = "") -> None:
        self._ref_bgr = bgr
        if bgr is not None:
            from dip.composition import composition_overlay_info
            self._ref_overlay = composition_overlay_info(bgr)
        else:
            self._ref_overlay = None
        if caption:
            self.lbl_hint.setText(caption)
        self._refresh()

    def set_learn_bullets(self, bullets: list[str]) -> None:
        if not bullets:
            self.txt_learn.clear()
            return
        self.txt_learn.setText("\n".join(f"• {b}" for b in bullets))

    def _refresh(self) -> None:
        show_t = self.chk_thirds.isChecked()
        show_s = self.chk_subject.isChecked()
        if self._user_bgr is None:
            self.lbl_user.setText("你的照片")
            self.lbl_user.setPixmap(QPixmap())
        else:
            vis = draw_coach_overlay(self._user_bgr, self._user_overlay, show_thirds=show_t, show_subject=show_s)
            self.lbl_user.setPixmap(bgr_to_qpixmap(vis, self.lbl_user.size()))
        if self._ref_bgr is None:
            self.lbl_ref.setText("参考图")
            self.lbl_ref.setPixmap(QPixmap())
        else:
            vis = draw_coach_overlay(self._ref_bgr, self._ref_overlay, show_thirds=show_t, show_subject=show_s)
            self.lbl_ref.setPixmap(bgr_to_qpixmap(vis, self.lbl_ref.size()))

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._refresh()
