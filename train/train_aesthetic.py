#!/usr/bin/env python3
"""AVA 美学评分训练（MVP）— 含实验记录、完整断点续训。"""
from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from configs.loader import load_config
from data.ava_dataset import AVADataset, build_train_val_ids
from models.swin_aesthetic import SwinAesthetic
from train.experiment import ExperimentLogger
from train.metrics import EMDLoss, compute_regression_metrics, distribution_to_score
from train.plot_results import plot_all


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True


def gpu_mem_mb() -> float:
    if torch.cuda.is_available():
        return torch.cuda.max_memory_allocated() / 1024**2
    return 0.0


@torch.inference_mode()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: EMDLoss,
    device: torch.device,
    max_batches: int | None = None,
) -> tuple[float, dict, list, list, list]:
    model.eval()
    losses = []
    pred_scores, gt_scores, image_ids = [], [], []
    for bi, (x, dist, mean, iid) in enumerate(loader):
        if max_batches and bi >= max_batches:
            break
        x = x.to(device)
        dist = dist.to(device)
        probs = model(x)
        losses.append(criterion(probs, dist).item())
        pred_scores.extend(distribution_to_score(probs).cpu().numpy().tolist())
        gt_scores.extend(mean.cpu().numpy().tolist() if isinstance(mean, torch.Tensor) else list(mean))
        image_ids.extend(iid.cpu().tolist() if isinstance(iid, torch.Tensor) else list(iid))
    metrics = compute_regression_metrics(np.array(pred_scores), np.array(gt_scores))
    return float(np.mean(losses) if losses else 0), metrics, image_ids, gt_scores, pred_scores


def train_one_epoch(model, loader, optimizer, criterion, device, scaler) -> float:
    model.train()
    losses = []
    for x, dist, _mean, _iid in loader:
        x, dist = x.to(device, non_blocking=True), dist.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, enabled=scaler is not None):
            probs = model(x)
            loss = criterion(probs, dist)
        if scaler:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        losses.append(loss.item())
    return float(np.mean(losses))


def build_scheduler(optimizer, tcfg: dict) -> torch.optim.lr_scheduler.LRScheduler:
    epochs = int(tcfg["epochs"])
    warmup = int(tcfg.get("warmup_epochs", 0))
    if warmup > 0 and warmup < epochs:
        warm = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=0.01, total_iters=warmup,
        )
        cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=epochs - warmup,
        )
        return torch.optim.lr_scheduler.SequentialLR(
            optimizer, schedulers=[warm, cosine], milestones=[warmup],
        )
    return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)


def save_checkpoint(
    path: Path,
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: Optional[torch.amp.GradScaler],
    epoch: int,
    metrics: dict,
    config: dict,
    best_srcc: float,
    experiment_dir: Path,
    tag: str = "",
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "epoch": epoch,
        "metrics": metrics,
        "best_srcc": best_srcc,
        "config": config,
        "experiment_dir": str(experiment_dir),
        "tag": tag,
    }
    if scaler is not None:
        payload["scaler_state_dict"] = scaler.state_dict()
    torch.save(payload, path)


def load_checkpoint(path: Path, device: torch.device) -> dict[str, Any]:
    return torch.load(path, map_location=device, weights_only=False)


def main() -> None:
    ap = argparse.ArgumentParser(description="训练 Swin 美学评分头")
    ap.add_argument("--config", default="aesthetic_50k.yaml")
    ap.add_argument("--resume", default="", help="checkpoint 路径，如 checkpoints/aesthetic/last.pt")
    args = ap.parse_args()

    cfg = load_config(args.config)
    tcfg = cfg["train"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cmd = " ".join(sys.argv)
    exp_name = cfg.get("experiment_name", "aesthetic")
    ckpt_dir = Path(cfg["paths"]["checkpoints"])

    resume_ck: Optional[dict] = None
    if args.resume:
        resume_ck = load_checkpoint(Path(args.resume), device)
        set_seed(tcfg["seed"])
    else:
        set_seed(tcfg["seed"])

    if resume_ck and resume_ck.get("experiment_dir"):
        logger = ExperimentLogger.resume(Path(resume_ck["experiment_dir"]), cmd)
    else:
        logger = ExperimentLogger.create(Path(cfg["paths"]["experiments"]), exp_name, cfg, cmd)

    train_ids, val_ids = build_train_val_ids(
        cfg["paths"]["ava_meta"],
        cfg["paths"]["ava_test_list"],
        subset_size=int(tcfg.get("subset_size", 0)),
        seed=tcfg["seed"],
    )
    logger.log(f"训练集 {len(train_ids):,} 张，验证集 {len(val_ids):,} 张")

    train_ds = AVADataset(
        cfg["paths"]["ava_images"], cfg["paths"]["ava_meta"], train_ids, train=True,
        resize_short=cfg["model"]["resize_short"], crop_size=cfg["model"]["input_size"],
    )
    val_ds = AVADataset(
        cfg["paths"]["ava_images"], cfg["paths"]["ava_meta"], val_ids, train=False,
        resize_short=cfg["model"]["resize_short"], crop_size=cfg["model"]["input_size"],
    )
    val_max = int(tcfg.get("val_max_samples", 0))
    if val_max and val_max < len(val_ds):
        rng = np.random.default_rng(tcfg["seed"])
        val_idx = rng.choice(len(val_ds), size=val_max, replace=False).tolist()
        val_ds = Subset(val_ds, val_idx)
        logger.log(f"验证子采样 {val_max} 张")

    train_loader = DataLoader(
        train_ds, batch_size=tcfg["batch_size"], shuffle=True,
        num_workers=tcfg["num_workers"], pin_memory=True, drop_last=True,
        persistent_workers=tcfg["num_workers"] > 0,
        prefetch_factor=4 if tcfg["num_workers"] > 0 else None,
    )
    val_loader = DataLoader(
        val_ds, batch_size=tcfg["batch_size"], shuffle=False,
        num_workers=tcfg["num_workers"], pin_memory=True,
        persistent_workers=tcfg["num_workers"] > 0,
        prefetch_factor=4 if tcfg["num_workers"] > 0 else None,
    )

    model = SwinAesthetic(cfg["model"]["backbone"], cfg["paths"]["swin_pretrained"]).to(device)
    criterion = EMDLoss()
    optimizer = torch.optim.AdamW([
        {"params": model.backbone.parameters(), "lr": tcfg["backbone_lr"]},
        {"params": model.head.parameters(), "lr": tcfg["head_lr"]},
    ], weight_decay=tcfg["weight_decay"])
    scheduler = build_scheduler(optimizer, tcfg)
    if int(tcfg.get("warmup_epochs", 0)) > 0:
        logger.log(f"LR schedule: {tcfg['warmup_epochs']} epoch warmup → cosine ({tcfg['epochs']} epochs total)")
    scaler = torch.amp.GradScaler("cuda") if tcfg.get("amp") and device.type == "cuda" else None

    start_epoch = 1
    best_srcc = -1.0
    if resume_ck:
        model.load_state_dict(resume_ck["model_state_dict"])
        optimizer.load_state_dict(resume_ck["optimizer_state_dict"])
        if resume_ck.get("scheduler_state_dict"):
            scheduler.load_state_dict(resume_ck["scheduler_state_dict"])
        else:
            # 兼容旧 checkpoint：手动推进 scheduler 到已完成的 epoch
            done = resume_ck.get("epoch", 0)
            for _ in range(done):
                scheduler.step()
        if scaler is not None and resume_ck.get("scaler_state_dict"):
            scaler.load_state_dict(resume_ck["scaler_state_dict"])
        start_epoch = resume_ck.get("epoch", 0) + 1
        best_srcc = resume_ck.get("best_srcc", resume_ck.get("metrics", {}).get("srcc", -1.0))
        logger.log(
            f"从 {args.resume} 恢复 → epoch {start_epoch}/{tcfg['epochs']}, "
            f"best_srcc={best_srcc:.4f}, lr={optimizer.param_groups[0]['lr']:.2e}"
        )

    for epoch in range(start_epoch, tcfg["epochs"] + 1):
        t0 = time.time()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device, scaler)
        val_loss, metrics, iids, gts, preds = evaluate(model, val_loader, criterion, device)
        scheduler.step()
        lr = optimizer.param_groups[0]["lr"]
        elapsed = time.time() - t0

        row = {
            "epoch": epoch,
            "train_loss": round(train_loss, 6),
            "val_loss": round(val_loss, 6),
            "srcc": round(metrics["srcc"], 6),
            "plcc": round(metrics["plcc"], 6),
            "mae": round(metrics["mae"], 6),
            "acc_binary": round(metrics["acc_binary"], 6),
            "lr": lr,
            "epoch_time_s": round(elapsed, 1),
            "gpu_mem_mb": round(gpu_mem_mb(), 1),
        }
        logger.log_epoch(row)
        logger.log(
            f"Epoch {epoch}/{tcfg['epochs']} | loss {train_loss:.4f}/{val_loss:.4f} | "
            f"SRCC {metrics['srcc']:.4f} PLCC {metrics['plcc']:.4f} MAE {metrics['mae']:.4f}"
        )

        ckpt_kw = dict(
            model=model, optimizer=optimizer, scheduler=scheduler, scaler=scaler,
            epoch=epoch, metrics=metrics, config=cfg, best_srcc=best_srcc,
            experiment_dir=logger.dir,
        )
        save_checkpoint(ckpt_dir / "last.pt", **ckpt_kw)
        if epoch % int(tcfg.get("save_every", 10)) == 0:
            save_checkpoint(ckpt_dir / f"epoch_{epoch:03d}.pt", **ckpt_kw)

        if metrics["srcc"] > best_srcc:
            best_srcc = metrics["srcc"]
            save_checkpoint(ckpt_dir / "best_srcc.pt", **ckpt_kw, tag="best_srcc")
            logger.save_predictions(
                "val_best.csv", iids, gts, preds, Path(cfg["paths"]["ava_images"]),
            )
            logger.log(f"  ★ 新 best SRCC={best_srcc:.4f} → {ckpt_dir / 'best_srcc.pt'}")

    plot_all(logger.dir)
    logger.log("训练完成。图表: python train/plot_results.py --exp " + str(logger.dir))
    logger.finalize({"best_srcc": best_srcc, "epochs": tcfg["epochs"]})


if __name__ == "__main__":
    main()
