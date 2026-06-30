"""从 metrics.csv / predictions 复现报告用图表。"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.family"] = "Times New Roman"


def _read_metrics(exp_dir: Path) -> list[dict]:
    rows = []
    with open(exp_dir / "metrics.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append({k: float(row[k]) if k not in ("epoch",) else int(row[k]) for k in row})
    return rows


def _read_predictions(exp_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    path = exp_dir / "predictions" / "val_best.csv"
    if not path.is_file():
        return np.array([]), np.array([])
    gt, pred = [], []
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            gt.append(float(row["gt_mean"]))
            pred.append(float(row["pred_mean"]))
    return np.asarray(gt), np.asarray(pred)


def plot_all(exp_dir: Path) -> None:
    fig_dir = exp_dir / "figures"
    fig_dir.mkdir(exist_ok=True)
    rows = _read_metrics(exp_dir)
    if not rows:
        return

    epochs = [r["epoch"] for r in rows]

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(epochs, [r["train_loss"] for r in rows], label="train")
    ax.plot(epochs, [r["val_loss"] for r in rows], label="val")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("EMD Loss")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "loss_curve.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(epochs, [r["srcc"] for r in rows], label="SRCC")
    ax.plot(epochs, [r["plcc"] for r in rows], label="PLCC")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Correlation")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "srcc_plcc_curve.png", dpi=150)
    plt.close(fig)

    gt, pred = _read_predictions(exp_dir)
    if len(gt) > 0:
        fig, ax = plt.subplots(figsize=(5, 5))
        ax.scatter(gt, pred, alpha=0.25, s=8)
        ax.plot([1, 10], [1, 10], "r--", lw=1)
        ax.set_xlabel("Ground truth mean score")
        ax.set_ylabel("Predicted mean score")
        ax.set_xlim(1, 10)
        ax.set_ylim(1, 10)
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(fig_dir / "scatter_pred_vs_gt.png", dpi=150)
        plt.close(fig)

        err = pred - gt
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.hist(err, bins=40, edgecolor="white")
        ax.set_xlabel("Prediction error")
        ax.set_ylabel("Count")
        fig.tight_layout()
        fig.savefig(fig_dir / "error_hist.png", dpi=150)
        plt.close(fig)

    print(f"图表已保存 → {fig_dir}")


def main() -> None:
    ap = argparse.ArgumentParser(description="复现实验图表")
    ap.add_argument("--exp", required=True, help="logs/experiments/<name> 目录")
    args = ap.parse_args()
    plot_all(Path(args.exp))


if __name__ == "__main__":
    main()
