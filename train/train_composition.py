#!/usr/bin/env python3
"""KU-PCP 构图规则多标签训练（Swin 头）。"""
from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from configs.loader import load_config
from data.kupcp_dataset import KUPCPDataset
from models.swin_composition import SwinComposition
from train.experiment import ExperimentLogger
from train.train_aesthetic import build_scheduler, gpu_mem_mb, load_checkpoint, save_checkpoint, set_seed


def multilabel_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    eps = 1e-8
    tp = (y_true * y_pred).sum(axis=0)
    fp = ((1 - y_true) * y_pred).sum(axis=0)
    fn = (y_true * (1 - y_pred)).sum(axis=0)
    prec = tp / (tp + fp + eps)
    rec = tp / (tp + fn + eps)
    f1 = 2 * prec * rec / (prec + rec + eps)
    exact = (y_true == y_pred).all(axis=1).mean()
    return {
        "macro_f1": float(f1.mean()),
        "micro_f1": float(2 * tp.sum() / (2 * tp.sum() + fp.sum() + fn.sum() + eps)),
        "exact_match": float(exact),
    }


@torch.inference_mode()
def evaluate(model, loader, criterion, device, threshold: float) -> tuple[float, dict]:
    model.eval()
    losses = []
    ys, ps = [], []
    for x, y, _name in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        losses.append(criterion(logits, y).item())
        prob = torch.sigmoid(logits).cpu().numpy()
        pred = (prob >= threshold).astype(np.float32)
        ys.append(y.cpu().numpy())
        ps.append(pred)
    metrics = multilabel_metrics(np.vstack(ys), np.vstack(ps))
    return float(np.mean(losses) if losses else 0), metrics


def train_one_epoch(model, loader, optimizer, criterion, device, scaler, freeze_backbone: bool) -> float:
    model.train()
    if freeze_backbone:
        model.backbone.eval()
    losses = []
    for x, y, _name in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, enabled=scaler is not None):
            logits = model(x)
            loss = criterion(logits, y)
        if scaler:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        losses.append(loss.item())
    return float(np.mean(losses))


def main() -> None:
    ap = argparse.ArgumentParser(description="训练 Swin 构图多标签头")
    ap.add_argument("--config", default="composition.yaml")
    ap.add_argument("--resume", default="")
    args = ap.parse_args()

    cfg = load_config(args.config)
    tcfg = cfg["train"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cmd = " ".join(sys.argv)
    ckpt_dir = Path(cfg["paths"]["checkpoints"])
    threshold = float(tcfg.get("threshold", 0.5))
    freeze_backbone = float(tcfg.get("backbone_lr", 0)) <= 0

    resume_ck: Optional[dict] = None
    if args.resume:
        resume_ck = load_checkpoint(Path(args.resume), device)
    set_seed(tcfg["seed"])

    if resume_ck and resume_ck.get("experiment_dir"):
        logger = ExperimentLogger.resume(Path(resume_ck["experiment_dir"]), cmd)
    else:
        logger = ExperimentLogger.create(Path(cfg["paths"]["experiments"]), cfg.get("experiment_name", "composition"), cfg, cmd)

    train_ds = KUPCPDataset(
        cfg["paths"]["kupcp"], split="train",
        resize_short=cfg["model"]["resize_short"], crop_size=cfg["model"]["input_size"],
    )
    val_ds = KUPCPDataset(
        cfg["paths"]["kupcp"], split="test",
        resize_short=cfg["model"]["resize_short"], crop_size=cfg["model"]["input_size"],
    )
    logger.log(f"KU-PCP 训练 {len(train_ds)} 张，验证 {len(val_ds)} 张")

    train_loader = DataLoader(
        train_ds, batch_size=tcfg["batch_size"], shuffle=True,
        num_workers=tcfg["num_workers"], pin_memory=True, drop_last=len(train_ds) > tcfg["batch_size"],
    )
    val_loader = DataLoader(
        val_ds, batch_size=tcfg["batch_size"], shuffle=False,
        num_workers=tcfg["num_workers"], pin_memory=True,
    )

    model = SwinComposition(
        cfg["model"]["backbone"], cfg["paths"]["swin_pretrained"],
    ).to(device)
    if freeze_backbone:
        for p in model.backbone.parameters():
            p.requires_grad = False
        logger.log("骨干已冻结，仅训练构图头")

    criterion = nn.BCEWithLogitsLoss()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=tcfg["head_lr"], weight_decay=tcfg["weight_decay"])
    scheduler = build_scheduler(optimizer, tcfg)
    scaler = torch.amp.GradScaler("cuda") if tcfg.get("amp") and device.type == "cuda" else None

    start_epoch = 1
    best_f1 = -1.0
    if resume_ck:
        model.load_state_dict(resume_ck["model_state_dict"])
        optimizer.load_state_dict(resume_ck["optimizer_state_dict"])
        if resume_ck.get("scheduler_state_dict"):
            scheduler.load_state_dict(resume_ck["scheduler_state_dict"])
        start_epoch = resume_ck.get("epoch", 0) + 1
        best_f1 = resume_ck.get("best_f1", resume_ck.get("metrics", {}).get("macro_f1", -1.0))
        logger.log(f"恢复 epoch {start_epoch}, best macro_f1={best_f1:.4f}")

    for epoch in range(start_epoch, tcfg["epochs"] + 1):
        t0 = time.time()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device, scaler, freeze_backbone)
        val_loss, metrics = evaluate(model, val_loader, criterion, device, threshold)
        scheduler.step()
        lr = optimizer.param_groups[0]["lr"]
        elapsed = time.time() - t0

        row = {
            "epoch": epoch,
            "train_loss": round(train_loss, 6),
            "val_loss": round(val_loss, 6),
            "srcc": round(metrics["macro_f1"], 6),
            "plcc": round(metrics["micro_f1"], 6),
            "mae": round(metrics["exact_match"], 6),
            "acc_binary": 0.0,
            "lr": lr,
            "epoch_time_s": round(elapsed, 1),
            "gpu_mem_mb": round(gpu_mem_mb(), 1),
        }
        logger.log_epoch(row)
        logger.log(
            f"Epoch {epoch}/{tcfg['epochs']} | loss {train_loss:.4f}/{val_loss:.4f} | "
            f"macro-F1 {metrics['macro_f1']:.4f} micro-F1 {metrics['micro_f1']:.4f} "
            f"exact {metrics['exact_match']:.4f}"
        )

        ckpt_kw = dict(
            model=model, optimizer=optimizer, scheduler=scheduler, scaler=scaler,
            epoch=epoch, metrics=metrics, config=cfg, best_srcc=best_f1,
            experiment_dir=logger.dir,
        )
        save_checkpoint(ckpt_dir / "last.pt", **ckpt_kw)
        if epoch % int(tcfg.get("save_every", 10)) == 0:
            save_checkpoint(ckpt_dir / f"epoch_{epoch:03d}.pt", **ckpt_kw)

        if metrics["macro_f1"] > best_f1:
            best_f1 = metrics["macro_f1"]
            save_checkpoint(ckpt_dir / "best_f1.pt", **ckpt_kw, tag="best_f1")
            logger.log(f"  ★ 新 best macro-F1={best_f1:.4f} → {ckpt_dir / 'best_f1.pt'}")

    logger.log("构图头训练完成。")
    logger.finalize({"best_macro_f1": best_f1, "epochs": tcfg["epochs"]})


if __name__ == "__main__":
    main()
