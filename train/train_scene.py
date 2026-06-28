#!/usr/bin/env python3
"""Places365 粗场景分类训练（8 类）。"""
from __future__ import annotations

import argparse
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
from data.places365_dataset import Places365SceneDataset
from models.swin_scene import SwinScene
from train.experiment import ExperimentLogger
from train.progress import log_batch_progress, train_batch_iterator
from train.train_aesthetic import build_scheduler, gpu_mem_mb, load_checkpoint, save_checkpoint, set_seed


@torch.inference_mode()
def evaluate(model, loader, criterion, device) -> tuple[float, dict]:
    model.eval()
    losses, correct, total = [], 0, 0
    for x, y, _ in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        losses.append(criterion(logits, y).item())
        pred = logits.argmax(dim=1)
        correct += (pred == y).sum().item()
        total += y.size(0)
    acc = correct / max(total, 1)
    return float(np.mean(losses) if losses else 0), {"acc": acc, "total": total}


def train_one_epoch(
    model,
    loader,
    optimizer,
    criterion,
    device,
    scaler,
    freeze_backbone: bool,
    *,
    logger=None,
    epoch: int = 1,
    total_epochs: int = 1,
    log_every: int = 200,
) -> float:
    model.train()
    if freeze_backbone:
        model.backbone.eval()
    losses: list[float] = []
    n_batches = len(loader)
    if logger:
        logger.log(f"Epoch {epoch}/{total_epochs} 训练开始 ({n_batches} batches)…")

    bar = train_batch_iterator(
        loader,
        desc=f"Ep {epoch}/{total_epochs} train",
        total=n_batches,
    )
    for bi, (x, y, _) in enumerate(bar):
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, enabled=scaler is not None):
            loss = criterion(model(x), y)
        if scaler:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        losses.append(loss.item())
        avg = float(np.mean(losses[-20:]))
        if hasattr(bar, "set_postfix") and len(losses) >= 5:
            bar.set_postfix(loss=f"{avg:.4f}")
        log_batch_progress(
            logger, epoch=epoch, total_epochs=total_epochs,
            batch_idx=bi, n_batches=n_batches, loss=avg, log_every=log_every,
        )
    return float(np.mean(losses))


def main() -> None:
    ap = argparse.ArgumentParser(description="训练 Swin 场景分类头")
    ap.add_argument("--config", default="scene.yaml")
    ap.add_argument("--resume", default="")
    args = ap.parse_args()

    cfg = load_config(args.config)
    tcfg = cfg["train"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cmd = " ".join(sys.argv)
    ckpt_dir = Path(cfg["paths"]["checkpoints"])
    freeze_backbone = float(tcfg.get("backbone_lr", 0)) <= 0
    set_seed(tcfg["seed"])

    resume_ck: Optional[dict] = None
    if args.resume:
        resume_ck = load_checkpoint(Path(args.resume), device)

    if resume_ck and resume_ck.get("experiment_dir"):
        logger = ExperimentLogger.resume(Path(resume_ck["experiment_dir"]), cmd)
    else:
        logger = ExperimentLogger.create(Path(cfg["paths"]["experiments"]), cfg.get("experiment_name", "scene"), cfg, cmd)

    subset = int(tcfg.get("subset_size", 0))
    train_ds = Places365SceneDataset(
        cfg["paths"]["places365"], split="train",
        resize_short=cfg["model"]["resize_short"], crop_size=cfg["model"]["input_size"],
        subset_size=subset, seed=tcfg["seed"],
    )
    val_ds = Places365SceneDataset(
        cfg["paths"]["places365"], split="val",
        resize_short=cfg["model"]["resize_short"], crop_size=cfg["model"]["input_size"],
    )
    logger.log(f"Places365 训练 {len(train_ds)} 张，验证 {len(val_ds)} 张")

    train_loader = DataLoader(
        train_ds, batch_size=tcfg["batch_size"], shuffle=True,
        num_workers=tcfg["num_workers"], pin_memory=True, drop_last=True,
        persistent_workers=tcfg["num_workers"] > 0,
    )
    val_loader = DataLoader(
        val_ds, batch_size=tcfg["batch_size"], shuffle=False,
        num_workers=tcfg["num_workers"], pin_memory=True,
    )

    model = SwinScene(cfg["model"]["backbone"], cfg["paths"]["swin_pretrained"]).to(device)
    backbone_lr = float(tcfg.get("backbone_lr", 0))
    head_lr = float(tcfg.get("head_lr", 1e-3))
    freeze_backbone = backbone_lr <= 0
    if freeze_backbone:
        for p in model.backbone.parameters():
            p.requires_grad = False
        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=head_lr, weight_decay=tcfg.get("weight_decay", 0.01),
        )
        logger.log("骨干已冻结，仅训练场景头")
    else:
        optimizer = torch.optim.AdamW([
            {"params": model.backbone.parameters(), "lr": backbone_lr},
            {"params": model.head.parameters(), "lr": head_lr},
        ], weight_decay=tcfg.get("weight_decay", 0.01))
        logger.log(f"骨干微调 lr={backbone_lr:g}，场景头 lr={head_lr:g}")

    criterion = nn.CrossEntropyLoss()
    scheduler = build_scheduler(optimizer, tcfg)
    scaler = torch.amp.GradScaler("cuda") if tcfg.get("amp") and device.type == "cuda" else None

    start_epoch = 1
    best_acc = -1.0
    if resume_ck:
        model.load_state_dict(resume_ck["model_state_dict"])
        optimizer.load_state_dict(resume_ck["optimizer_state_dict"])
        if resume_ck.get("scheduler_state_dict"):
            scheduler.load_state_dict(resume_ck["scheduler_state_dict"])
        start_epoch = resume_ck.get("epoch", 0) + 1
        best_acc = resume_ck.get(
            "best_acc",
            resume_ck.get("best_srcc", resume_ck.get("metrics", {}).get("acc", -1.0)),
        )
        logger.log(f"恢复 epoch {start_epoch}, best_acc={best_acc:.4f}")

    for epoch in range(start_epoch, tcfg["epochs"] + 1):
        t0 = time.time()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        train_loss = train_one_epoch(
            model, train_loader, optimizer, criterion, device, scaler, freeze_backbone,
            logger=logger, epoch=epoch, total_epochs=int(tcfg["epochs"]),
            log_every=int(tcfg.get("log_every", 200)),
        )
        if logger:
            logger.log(f"Epoch {epoch}/{tcfg['epochs']} 验证中 ({len(val_loader)} batches)…")
        val_loss, metrics = evaluate(model, val_loader, criterion, device)
        scheduler.step()
        elapsed = time.time() - t0
        row = {
            "epoch": epoch,
            "train_loss": round(train_loss, 6),
            "val_loss": round(val_loss, 6),
            "srcc": round(metrics["acc"], 6),
            "plcc": 0.0, "mae": 0.0, "acc_binary": 0.0,
            "lr": optimizer.param_groups[0]["lr"],
            "epoch_time_s": round(elapsed, 1),
            "gpu_mem_mb": round(gpu_mem_mb(), 1),
        }
        logger.log_epoch(row)
        logger.log(
            f"Epoch {epoch}/{tcfg['epochs']} | loss {train_loss:.4f}/{val_loss:.4f} | "
            f"val_acc {metrics['acc']:.4f}"
        )

        ckpt_kw = dict(
            model=model, optimizer=optimizer, scheduler=scheduler, scaler=scaler,
            epoch=epoch, metrics=metrics, config=cfg, best_srcc=best_acc,
            experiment_dir=logger.dir,
        )
        save_checkpoint(ckpt_dir / "last.pt", **ckpt_kw)
        if epoch % int(tcfg.get("save_every", 5)) == 0:
            save_checkpoint(ckpt_dir / f"epoch_{epoch:03d}.pt", **ckpt_kw)

        if metrics["acc"] > best_acc:
            best_acc = metrics["acc"]
            ckpt_kw["best_srcc"] = best_acc
            save_checkpoint(ckpt_dir / "best_acc.pt", **ckpt_kw, tag="best_acc")
            logger.log(f"  ★ best val_acc={best_acc:.4f} → {ckpt_dir / 'best_acc.pt'}")

    logger.log("场景头训练完成。")
    logger.finalize({"best_val_acc": best_acc})


if __name__ == "__main__":
    main()
