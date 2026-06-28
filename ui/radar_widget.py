"""雷达图（matplotlib 嵌入 PySide6，支持中文轴标签）。"""
from __future__ import annotations

import math

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtWidgets import QSizePolicy, QVBoxLayout, QWidget

from engine.radar import RADAR_AXES
from ui.theme import get_matplotlib_fontproperties, setup_matplotlib_cjk


class RadarWidget(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        setup_matplotlib_cjk()
        self._label_font = get_matplotlib_fontproperties()
        self._fig = Figure(figsize=(3.0, 3.0), facecolor="#1a1d26")
        self._ax = self._fig.add_subplot(111, polar=True)
        self._canvas = FigureCanvasQTAgg(self._fig)
        self._canvas.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self._canvas)
        self.set_scores({})

    def set_scores(self, scores: dict[str, float]) -> None:
        self._ax.clear()
        self._ax.set_facecolor("#1a1d26")
        labels = list(RADAR_AXES)
        vals = [float(scores.get(k, 5)) for k in labels]
        n = len(labels)
        angles = [2 * math.pi * i / n for i in range(n)]
        angles += angles[:1]
        vals_plot = vals + vals[:1]

        self._ax.plot(angles, vals_plot, "o-", linewidth=2.2, color="#5b9cf5", markersize=5)
        self._ax.fill(angles, vals_plot, alpha=0.22, color="#5b9cf5")
        self._ax.set_xticks(angles[:-1])
        self._ax.set_xticklabels(
            labels, fontsize=10, color="#c8ccd2", fontproperties=self._label_font,
        )
        self._ax.set_ylim(0, 10)
        self._ax.set_yticks([2, 4, 6, 8, 10])
        self._ax.tick_params(colors="#666", labelsize=7)
        self._ax.grid(color="#353b48", alpha=0.7, linewidth=0.8)
        self._ax.spines["polar"].set_color("#353b48")
        self._fig.subplots_adjust(left=0.08, right=0.92, top=0.92, bottom=0.08)
        self._canvas.draw()
