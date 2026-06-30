#!/usr/bin/env python3
"""用 COCO 预训练 RT-DETR 在自采照片上检测，生成 figures/detect_custom.png。

依赖：ultralytics, cv2, matplotlib, 权重 weights/rtdetr/rtdetr-l.pt。
图内文字英文 + Times New Roman。用法：python DIP/latex/make_detect_figure.py
"""
from __future__ import annotations
import os

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from ultralytics import RTDETR

_TNR = "/System/Library/Fonts/Supplemental/Times New Roman.ttf"
if os.path.exists(_TNR):
    font_manager.fontManager.addfont(_TNR)
    plt.rcParams["font.family"] = "Times New Roman"

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
LAB = os.path.expanduser("~/Desktop/lr_export")
WEIGHTS = os.path.join(ROOT, "weights", "rtdetr", "rtdetr-l.pt")

PHOTOS = [
    ("schrodinger.png", "Cats"),
    ("DSC00012.JPG", "Indoor (crowd)"),
    ("_DSC1673.JPG", "Outdoor scene"),
    ("DSC00130.JPG", "Night scene"),
]
COLOR = (37, 78, 121)  # BGR-ish for RGB use below


def draw(rgb, result, max_side=900):
    h, w = rgb.shape[:2]
    s = max_side / max(h, w)
    img = cv2.resize(rgb, (int(w * s), int(h * s))) if s < 1 else rgb.copy()
    sx = img.shape[1] / w
    sy = img.shape[0] / h
    for b in result.boxes:
        x1, y1, x2, y2 = b.xyxy[0].cpu().numpy()
        name = result.names[int(b.cls[0])]
        conf = float(b.conf[0])
        p1 = (int(x1 * sx), int(y1 * sy))
        p2 = (int(x2 * sx), int(y2 * sy))
        cv2.rectangle(img, p1, p2, (255, 70, 70), 2)
        txt = f"{name} {conf:.2f}"
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(img, (p1[0], p1[1] - th - 4), (p1[0] + tw, p1[1]),
                      (255, 70, 70), -1)
        cv2.putText(img, txt, (p1[0], p1[1] - 3), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def main():
    m = RTDETR(WEIGHTS)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    for ax, (rel, title) in zip(axes.ravel(), PHOTOS):
        bgr = cv2.imread(os.path.join(LAB, rel))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        r = m.predict(rgb, conf=0.35, verbose=False)[0]
        n = len(r.boxes)
        ax.imshow(draw(rgb, r))
        ax.set_title(f"{title}  ({n} objects)")
        ax.axis("off")
    fig.tight_layout()
    p = os.path.join(OUT, "detect_custom.png")
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("saved", p)


if __name__ == "__main__":
    main()
