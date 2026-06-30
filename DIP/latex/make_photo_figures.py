#!/usr/bin/env python3
"""用自采照片 + 公开数据集样例生成报告插图。

生成到 DIP/latex/figures/：
  u2net_saliency.png  U2-Net 显著性（原图 / 热力图 / 叠加）
  dip_basic.png       基础 DIP 处理（单排：原图/灰度/均值/高斯/中值）
  exposure_hist.png   三张照片亮度直方图（暗 / 中 / 亮）
  data_samples.png    四个公开数据集样例（AVA/KU-PCP/Places365/FiveK）

依赖：cv2, numpy, matplotlib, onnxruntime, rawpy(读 FiveK 的 .dng),
      U2-Net 权重 weights/u2net/u2net.onnx。
图内文字统一英文 + Times New Roman，中文说明放 LaTeX 图注。

用法：python DIP/latex/make_photo_figures.py
"""
from __future__ import annotations
import glob
import os
import sys

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
from models.saliency import U2NetSaliency  # noqa: E402

_TNR = "/System/Library/Fonts/Supplemental/Times New Roman.ttf"
if os.path.exists(_TNR):
    font_manager.fontManager.addfont(_TNR)
    plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.size"] = 12

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(OUT, exist_ok=True)
LR = os.path.expanduser("~/Desktop/lr_export")
SAMPLES = os.path.expanduser("~/Desktop/samples")
ONNX = os.path.join(ROOT, "weights", "u2net", "u2net.onnx")

# U2-Net 显著性示例（主体清晰）
SALIENCY_PHOTOS = [
    (os.path.join(LR, "schrodinger.png"), "Cats"),
    (os.path.join(LR, "DSC00029.jpg"), "Hand gesture"),
]
# DIP 基础处理示例（学校建筑群全景）
DIP_PHOTO = os.path.join(LR, "DSC00031.jpg")
# 曝光直方图示例
EXPOSURE_PHOTOS = [
    os.path.join(LR, "DSC00130.JPG"),
    os.path.join(LR, "DSC00026.jpg"),
    os.path.join(LR, "DSC00031.jpg"),
]
# 公开数据集样例（每个取前 3 张）
DATASETS = ["AVA", "KU-PCP", "Places365", "FiveK"]


def load_bgr(path, max_side=1000):
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(path)
    h, w = img.shape[:2]
    s = max_side / max(h, w)
    if s < 1:
        img = cv2.resize(img, (int(w * s), int(h * s)))
    return img


def load_any_rgb(path, max_side=600):
    """读取常规图或 .dng RAW，返回 RGB。"""
    if path.lower().endswith(".dng"):
        import rawpy
        with rawpy.imread(path) as raw:
            rgb = raw.postprocess(use_camera_wb=True, no_auto_bright=False,
                                  output_bps=8)
        h, w = rgb.shape[:2]
        s = max_side / max(h, w)
        if s < 1:
            rgb = cv2.resize(rgb, (int(w * s), int(h * s)))
        return rgb
    bgr = load_bgr(path, max_side)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def fig_saliency():
    sal = U2NetSaliency(ONNX)
    n = len(SALIENCY_PHOTOS)
    fig, axes = plt.subplots(n, 3, figsize=(9, 3.0 * n))
    axes = np.atleast_2d(axes)
    for i, (path, name) in enumerate(SALIENCY_PHOTOS):
        bgr = load_bgr(path)
        m = sal.predict_map(bgr)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        heat = cv2.applyColorMap((m * 255).astype(np.uint8), cv2.COLORMAP_JET)
        heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
        overlay = (0.5 * rgb + 0.5 * heat).astype(np.uint8)
        for ax, im, t in zip(axes[i], [rgb, heat, overlay],
                             [name, "Saliency map", "Overlay"]):
            ax.imshow(im)
            ax.set_title(t)
            ax.axis("off")
    fig.tight_layout()
    p = os.path.join(OUT, "u2net_saliency.png")
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("saved", p)


def fig_dip_basic():
    bgr = load_bgr(DIP_PHOTO, max_side=1400)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    mean = cv2.cvtColor(cv2.blur(bgr, (7, 7)), cv2.COLOR_BGR2RGB)
    gauss = cv2.cvtColor(cv2.GaussianBlur(bgr, (7, 7), 0), cv2.COLOR_BGR2RGB)
    median = cv2.cvtColor(cv2.medianBlur(bgr, 7), cv2.COLOR_BGR2RGB)
    panels = [(rgb, "Original"), (gray, "Grayscale"), (mean, "Mean blur"),
              (gauss, "Gaussian blur"), (median, "Median blur")]
    fig, axes = plt.subplots(1, 5, figsize=(16, 2.6))
    for ax, (im, t) in zip(axes, panels):
        ax.imshow(im, cmap="gray" if im.ndim == 2 else None)
        ax.set_title(t)
        ax.axis("off")
    fig.tight_layout()
    p = os.path.join(OUT, "dip_basic.png")
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("saved", p)


def fig_exposure_hist():
    items = []
    for path in EXPOSURE_PHOTOS:
        bgr = load_bgr(path)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        items.append((cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), gray, float(gray.mean())))
    items.sort(key=lambda x: x[2])
    terms = ["Underexposed", "Normal", "Bright"]
    n = len(items)
    fig, axes = plt.subplots(2, n, figsize=(4.0 * n, 6.0),
                             gridspec_kw={"height_ratios": [3, 2]})
    for j, ((rgb, gray, mu), term) in enumerate(zip(items, terms)):
        axes[0, j].imshow(rgb)
        axes[0, j].set_title(f"{term} (mean={mu:.0f})")
        axes[0, j].axis("off")
        axes[1, j].hist(gray.ravel(), bins=256, range=(0, 255),
                        color="#1f4e79", alpha=0.8)
        axes[1, j].axvline(mu, color="red", ls="--", lw=1.3)
        axes[1, j].set_xlim(0, 255)
        axes[1, j].set_xlabel("Luminance")
        axes[1, j].set_ylabel("Pixels")
    fig.tight_layout()
    p = os.path.join(OUT, "exposure_hist.png")
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("saved", p)


def fig_data_samples(per=3):
    fig, axes = plt.subplots(len(DATASETS), per,
                             figsize=(3.0 * per, 2.6 * len(DATASETS)))
    for i, ds in enumerate(DATASETS):
        files = sorted(glob.glob(os.path.join(SAMPLES, ds, "*")))
        files = [f for f in files if f.lower().endswith(
            (".jpg", ".jpeg", ".png", ".dng"))][:per]
        for j in range(per):
            ax = axes[i, j]
            ax.axis("off")
            if j < len(files):
                ax.imshow(load_any_rgb(files[j]))
            if j == 0:
                ax.set_ylabel(ds, rotation=0, ha="right", va="center",
                              fontsize=14, labelpad=30)
                ax.axis("on")
                ax.set_xticks([]); ax.set_yticks([])
                for s in ax.spines.values():
                    s.set_visible(False)
    fig.tight_layout()
    p = os.path.join(OUT, "data_samples.png")
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("saved", p)


if __name__ == "__main__":
    fig_saliency()
    fig_dip_basic()
    fig_exposure_hist()
    fig_data_samples()
    print("done →", OUT)
