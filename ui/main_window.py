"""PySide6 主窗口 — 摄影 Coach + 实时引导。"""
from __future__ import annotations

from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QApplication, QMainWindow, QTabWidget

from ui.camera_tab import CameraTab
from ui.coach_tab import CoachTab
from ui.theme import apply_theme


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("AI 摄影 Coach")
        self.setMinimumSize(1280, 820)

        screen = QGuiApplication.primaryScreen()
        if screen:
            geo = screen.availableGeometry()
            w = max(1280, int(geo.width() * 0.94))
            h = max(820, int(geo.height() * 0.94))
            self.resize(w, h)
        else:
            self.resize(1680, 1050)

        tabs = QTabWidget()
        self.coach = CoachTab()
        self.camera = CameraTab(on_send_to_coach=self._send_frame_to_coach)
        tabs.addTab(self.coach, "摄影 Coach")
        tabs.addTab(self.camera, "实时引导")
        self.setCentralWidget(tabs)

    def _send_frame_to_coach(self, image_path: str) -> None:
        tabs = self.centralWidget()
        tabs.setCurrentIndex(0)
        self.coach.load_image_and_analyze(image_path)

    def closeEvent(self, event) -> None:
        if hasattr(self.camera, "_stop"):
            self.camera._stop()
        super().closeEvent(event)


def run_app() -> None:
    import sys
    app = QApplication(sys.argv)
    apply_theme(app)
    win = MainWindow()
    win.showMaximized()
    sys.exit(app.exec())
