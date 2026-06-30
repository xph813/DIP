#!/usr/bin/env python3
"""从 logs/experiments 的 metrics.csv / 预测结果生成报告插图。

生成到 DIP/latex/figures/：
  train_curves.png   四个模型的训练曲线（美学 SRCC、构图 F1、场景 acc、3D-LUT PSNR）
  aesthetic_scatter.png  美学预测分 vs 真值散点
  lut3d_compare.png  FiveK 标准版 vs 专家版 PSNR 对比
  radar.png          六维雷达示例

英文字体统一为 Times New Roman。无需 GPU / 模型，只读日志。
用法：python DIP/latex/make_log_figures.py
"""
from __future__ import annotations
import csv
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

# ---- Times New Roman ----
_TNR = "/System/Library/Fonts/Supplemental/Times New Roman.ttf"
if os.path.exists(_TNR):
    font_manager.fontManager.addfont(_TNR)
    plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.size"] = 12

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
LOGS = os.path.join(ROOT, "logs", "experiments")
OUT = os.path.join(HERE, "figures")
os.makedirs(OUT, exist_ok=True)


def find_exp(prefix: str) -> str | None:
    hits = sorted(glob.glob(os.path.join(LOGS, prefix + "*")))
    return hits[-1] if hits else None


def read_metrics(exp_dir: str) -> list[dict]:
    rows = []
    with open(os.path.join(exp_dir, "metrics.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append(r)
    return rows


def col(rows, name):
    return [float(r[name]) for r in rows]


def train_curves():
    specs = [
        ("aesthetic_full_base", "srcc", "Aesthetic SRCC", "SRCC"),
        ("composition", "srcc", "Composition macro-F1", "macro-F1"),
        ("scene_v2", "srcc", "Scene accuracy", "Accuracy"),
        ("lut3d_fivek_2", "srcc", "3D-LUT PSNR (FiveK)", "PSNR (dB)"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.4))
    for ax, (prefix, c, title, ylab) in zip(axes.ravel(), specs):
        exp = find_exp(prefix)
        if not exp:
            ax.set_title(title + " (missing)")
            continue
        rows = read_metrics(exp)
        ep = col(rows, "epoch")
        ax.plot(ep, col(rows, c), color="#1f4e79", lw=2, label="val")
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylab)
        ax.grid(True, alpha=0.3)
    fig.tight_layout()
    p = os.path.join(OUT, "train_curves.png")
    fig.savefig(p, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("saved", p)


def aesthetic_scatter():
    exp = find_exp("aesthetic_full_base")
    pred_csv = os.path.join(exp, "predictions", "val_best.csv")
    gt, pred = [], []
    with open(pred_csv, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            gt.append(float(r["gt_mean"]))
            pred.append(float(r["pred_mean"]))
    gt, pred = np.asarray(gt), np.asarray(pred)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(gt, pred, s=6, alpha=0.2, color="#1f4e79")
    ax.plot([2, 8], [2, 8], "r--", lw=1.2)
    ax.set_xlabel("Ground-truth mean score")
    ax.set_ylabel("Predicted mean score")
    ax.set_xlim(2, 8); ax.set_ylim(2, 8)
    ax.set_title("Aesthetic prediction (AVA val)")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    p = os.path.join(OUT, "aesthetic_scatter.png")
    fig.savefig(p, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("saved", p)


def lut3d_compare():
    a = find_exp("lut3d_fivek_2")
    b = find_exp("lut3d_fivek_expert")
    fig, ax = plt.subplots(figsize=(6, 4))
    if a:
        r = read_metrics(a)
        ax.plot(col(r, "epoch"), col(r, "srcc"), color="#1f4e79", lw=2,
                label="Standard FiveK")
    if b:
        r = read_metrics(b)
        ax.plot(col(r, "epoch"), col(r, "srcc"), color="#c00000", lw=2,
                ls="--", label="Expert WebP")
    ax.set_xlabel("Epoch"); ax.set_ylabel("PSNR (dB)")
    ax.set_title("3D-LUT: standard vs expert data")
    ax.legend(); ax.grid(True, alpha=0.3)
    fig.tight_layout()
    p = os.path.join(OUT, "lut3d_compare.png")
    fig.savefig(p, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("saved", p)


def radar():
    labels = ["Exposure", "Composition", "Color", "Sharpness", "Subject", "Aesthetic"]
    vals = [7.5, 6.0, 7.0, 5.5, 8.0, 7.1]
    ang = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
    vals += vals[:1]; ang += ang[:1]
    fig = plt.figure(figsize=(4.6, 4.6))
    ax = fig.add_subplot(111, polar=True)
    ax.plot(ang, vals, color="#1f4e79", lw=2)
    ax.fill(ang, vals, color="#1f4e79", alpha=0.25)
    ax.set_xticks(ang[:-1]); ax.set_xticklabels(labels)
    ax.set_ylim(0, 10)
    fig.tight_layout()
    p = os.path.join(OUT, "radar.png")
    fig.savefig(p, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("saved", p)


if __name__ == "__main__":
    train_curves()
    aesthetic_scatter()
    lut3d_compare()
    radar()
    print("done →", OUT)
