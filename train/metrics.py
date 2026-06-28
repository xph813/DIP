"""训练指标：EMD 损失与 SRCC / PLCC / MAE。"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import pearsonr, spearmanr


class EMDLoss(nn.Module):
    """Earth Mover's Distance（NIMA 常用）。"""

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        cdf_p = torch.cumsum(pred, dim=1)
        cdf_t = torch.cumsum(target, dim=1)
        return torch.mean(torch.sum(torch.abs(cdf_p - cdf_t), dim=1))


def distribution_to_score(probs: torch.Tensor) -> torch.Tensor:
    """(B,10) 概率 -> (B,) 1–10 加权均值。"""
    weights = torch.arange(1, 11, device=probs.device, dtype=probs.dtype)
    return (probs * weights).sum(dim=1)


def compute_regression_metrics(pred_scores: np.ndarray, gt_scores: np.ndarray) -> dict[str, float]:
    pred_scores = np.asarray(pred_scores, dtype=np.float64)
    gt_scores = np.asarray(gt_scores, dtype=np.float64)
    if len(pred_scores) < 2:
        return {"srcc": 0.0, "plcc": 0.0, "mae": 0.0, "acc_binary": 0.0}
    srcc = float(spearmanr(pred_scores, gt_scores).statistic)
    plcc = float(pearsonr(pred_scores, gt_scores).statistic)
    mae = float(np.mean(np.abs(pred_scores - gt_scores)))
    acc = float(np.mean((pred_scores > 5) == (gt_scores > 5)))
    return {"srcc": srcc, "plcc": plcc, "mae": mae, "acc_binary": acc}
