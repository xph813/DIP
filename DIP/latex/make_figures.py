#!/usr/bin/env python3
"""生成报告所需的数据类插图到 DIP/latex/figures/。

在带有 numpy / opencv / matplotlib 的环境（例如外置盘上的 conda DL 环境）运行：

    cd DIP/latex
    python make_figures.py --image /path/to/your_sample.jpg

会生成：
  figures/dip_basic.png      原图 / 灰度 / 均值 / 高斯 / 中值滤波 对比
  figures/exposure_hist.png  直方图均衡前后的灰度直方图
  figures/radar.png          六维雷达（用示例分数，可改）

检测、前后对比、界面截图等需要完整模型/系统的图，仍需在系统里手动导出。
"""
import argparse
import os

import cv2
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams["font.sans-serif"] = ["Times New Roman", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

FIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")


def ensure_dir():
    os.makedirs(FIG_DIR, exist_ok=True)


def load_image(path):
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"读不到图片：{path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def fig_dip_basic(img):
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    mean = cv2.blur(img, (5, 5))
    gauss = cv2.GaussianBlur(img, (5, 5), 0)
    median = cv2.medianBlur(img, 5)
    panels = [(img, "原图"), (gray, "灰度"), (mean, "均值滤波"),
              (gauss, "高斯滤波"), (median, "中值滤波")]
    fig, axes = plt.subplots(1, 5, figsize=(15, 3.2))
    for ax, (im, title) in zip(axes, panels):
        ax.imshow(im, cmap="gray" if im.ndim == 2 else None)
        ax.set_title(title, fontsize=12)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "dip_basic.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_exposure_hist(img):
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    eq = cv2.equalizeHist(gray)
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2))
    axes[0].hist(gray.ravel(), bins=256, range=(0, 255), color="#555")
    axes[0].set_title("均衡前", fontsize=12)
    axes[1].hist(eq.ravel(), bins=256, range=(0, 255), color="#555")
    axes[1].set_title("均衡后", fontsize=12)
    for ax in axes:
        ax.set_xlabel("灰度值")
        ax.set_ylabel("像素数")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "exposure_hist.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_radar():
    labels = ["曝光", "构图", "色彩", "清晰度", "主体", "美学"]
    values = [7.5, 6.0, 7.0, 5.5, 8.0, 7.1]  # 示例分数，可替换为真实输出
    n = len(labels)
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False).tolist()
    values = values + values[:1]
    angles = angles + angles[:1]
    fig = plt.figure(figsize=(4.2, 4.2))
    ax = fig.add_subplot(111, polar=True)
    ax.plot(angles, values, color="#2b6cb0", linewidth=2)
    ax.fill(angles, values, color="#2b6cb0", alpha=0.25)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=12)
    ax.set_ylim(0, 10)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "radar.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True, help="一张示例照片的路径")
    args = ap.parse_args()
    ensure_dir()
    img = load_image(args.image)
    fig_dip_basic(img)
    fig_exposure_hist(img)
    fig_radar()
    print(f"已生成图片到 {FIG_DIR}")


if __name__ == "__main__":
    main()
