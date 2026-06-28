#!/usr/bin/env python3
"""Image-Adaptive 3D-LUT 训练（FiveK 或 AVA 伪标签）。"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from configs.loader import load_config
from data.lut_dataset import LUTDataset, build_ava_pairs, build_fivek_expert_pairs, build_fivek_pairs
from models.color_3dlut import LUT3D
from train.experiment import ExperimentLogger
from train.train_aesthetic import gpu_mem_mb, save_checkpoint, set_seed


@torch.inference_mode()
def evaluate(model, loader, criterion, device) -> tuple[float, float]:
    model.eval()
    losses, psnrs = [], []
    for inp, tgt, _ in loader:
        inp, tgt = inp.to(device), tgt.to(device)
        out = model(inp)
        losses.append(criterion(out, tgt).item())
        mse = ((out - tgt) ** 2).mean(dim=(1, 2, 3))
        psnrs.extend((-10 * torch.log10(mse + 1e-8)).cpu().tolist())
    return float(np.mean(losses)), float(np.mean(psnrs))


def train_one_epoch(model, loader, optimizer, criterion, device, scaler, *, logger=None, epoch=1, total_epochs=1, log_every=50) -> float:
    model.train()
    losses: list[float] = []
    n_batches = len(loader)
    if logger:
        logger.log(f"Epoch {epoch}/{total_epochs} 训练开始 ({n_batches} batches)…")
    from train.progress import log_batch_progress, train_batch_iterator
    bar = train_batch_iterator(loader, desc=f"Ep {epoch}/{total_epochs}", total=n_batches)
    for bi, (inp, tgt, _) in enumerate(bar):
        inp, tgt = inp.to(device, non_blocking=True), tgt.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, enabled=scaler is not None):
            out = model(inp)
            loss = criterion(out, tgt)
        if scaler:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        losses.append(loss.item())
        avg = float(np.mean(losses[-20:]))
        if hasattr(bar, "set_postfix") and len(losses) >= 3:
            bar.set_postfix(loss=f"{avg:.4f}")
        log_batch_progress(
            logger, epoch=epoch, total_epochs=total_epochs,
            batch_idx=bi, n_batches=n_batches, loss=avg, log_every=log_every,
        )
    return float(np.mean(losses))


def main() -> None:
    ap = argparse.ArgumentParser(description="训练 3D-LUT 调色网络")
    ap.add_argument("--config", default="3dlut.yaml")
    ap.add_argument("--resume", default="")
    args = ap.parse_args()

    cfg = load_config(args.config)
    tcfg = cfg["train"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cmd = " ".join(sys.argv)
    ckpt_dir = Path(cfg["paths"]["checkpoints"])
    cache_dir = Path(cfg["paths"]["lut_cache"])
    set_seed(tcfg["seed"])

    logger = ExperimentLogger.create(Path(cfg["paths"]["experiments"]), cfg.get("experiment_name", "lut3d"), cfg, cmd)

    source = tcfg.get("source", "ava")
    if source == "fivek_expert":
        train_pairs, val_pairs = build_fivek_expert_pairs(
            cache_dir,
            max_pairs=int(tcfg.get("fivek_max_pairs", 0)),
            seed=tcfg["seed"],
        )
        logger.log(f"FiveK 专家修图对: 训练 {len(train_pairs)}, 验证 {len(val_pairs)}")
    elif source == "fivek":
        train_pairs, val_pairs = build_fivek_pairs(
            Path(cfg["paths"]["fivek"]), cache_dir,
            max_pairs=int(tcfg.get("fivek_max_pairs", 500)),
            seed=tcfg["seed"],
        )
        logger.log(f"FiveK 伪标签对: 训练 {len(train_pairs)}, 验证 {len(val_pairs)}")
    else:
        train_pairs, val_pairs = build_ava_pairs(
            Path(cfg["paths"]["ava_images"]),
            Path(cfg["paths"]["ava_meta"]),
            Path(cfg["paths"]["ava_test_list"]),
            cache_dir,
            subset_size=int(tcfg.get("subset_size", 5000)),
            seed=tcfg["seed"],
        )
        logger.log(f"AVA 伪标签对: 训练 {len(train_pairs)}, 验证 {len(val_pairs)}")

    train_ds = LUTDataset(train_pairs)
    val_ds = LUTDataset(val_pairs)
    train_loader = DataLoader(train_ds, batch_size=tcfg["batch_size"], shuffle=True, num_workers=tcfg["num_workers"], pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=tcfg["batch_size"], shuffle=False, num_workers=tcfg["num_workers"])

    mcfg = cfg.get("model", {})
    model = LUT3D(n_luts=int(mcfg.get("n_luts", 3)), lut_size=int(mcfg.get("lut_size", 33))).to(device)
    criterion = nn.L1Loss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=tcfg["lr"], weight_decay=tcfg.get("weight_decay", 1e-5))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=tcfg["epochs"])
    scaler = torch.amp.GradScaler("cuda") if tcfg.get("amp") and device.type == "cuda" else None

    best_psnr = -1.0
    for epoch in range(1, tcfg["epochs"] + 1):
        t0 = time.time()
        train_loss = train_one_epoch(
            model, train_loader, optimizer, criterion, device, scaler,
            logger=logger, epoch=epoch, total_epochs=int(tcfg["epochs"]),
            log_every=int(tcfg.get("log_every", 50)),
        )
        val_loss, val_psnr = evaluate(model, val_loader, criterion, device)
        scheduler.step()
        row = {
            "epoch": epoch,
            "train_loss": round(train_loss, 6),
            "val_loss": round(val_loss, 6),
            "srcc": round(val_psnr, 4),
            "plcc": 0.0, "mae": 0.0, "acc_binary": 0.0,
            "lr": tcfg["lr"],
            "epoch_time_s": round(time.time() - t0, 1),
            "gpu_mem_mb": round(gpu_mem_mb(), 1),
        }
        logger.log_epoch(row)
        logger.log(f"Epoch {epoch}/{tcfg['epochs']} | loss {train_loss:.4f}/{val_loss:.4f} | PSNR {val_psnr:.2f} dB")

        ckpt_kw = dict(
            model=model, optimizer=optimizer, scheduler=scheduler, scaler=scaler,
            epoch=epoch, metrics={"psnr": val_psnr}, config=cfg, best_srcc=best_psnr,
            experiment_dir=logger.dir,
        )
        save_checkpoint(ckpt_dir / "last.pt", **ckpt_kw)
        if epoch % int(tcfg.get("save_every", 5)) == 0:
            save_checkpoint(ckpt_dir / f"epoch_{epoch:03d}.pt", **ckpt_kw)
        if val_psnr > best_psnr:
            best_psnr = val_psnr
            save_checkpoint(ckpt_dir / "best.pt", **ckpt_kw, tag="best_psnr")
            logger.log(f"  ★ best PSNR={best_psnr:.2f} dB")

    logger.log("3D-LUT 训练完成。")
    logger.finalize({"best_psnr": best_psnr})


if __name__ == "__main__":
    main()
