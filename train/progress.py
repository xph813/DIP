"""训练 batch 级进度：终端用 tqdm，后台/nohup 只写 train.log。"""
from __future__ import annotations

import sys
from typing import Any, Iterator


def train_batch_iterator(
    loader,
    *,
    desc: str,
    total: int,
    use_tqdm: bool | None = None,
) -> Iterator[Any]:
    """交互终端显示 tqdm；重定向/nohup 时不刷屏，只靠 log_batch_progress。"""
    if use_tqdm is None:
        use_tqdm = sys.stdout.isatty()
    if not use_tqdm:
        return iter(loader)
    from tqdm import tqdm

    return tqdm(
        loader,
        desc=desc,
        total=total,
        unit="batch",
        file=sys.stdout,
        dynamic_ncols=True,
        mininterval=2.0,
    )


def log_batch_progress(
    logger,
    *,
    epoch: int,
    total_epochs: int,
    batch_idx: int,
    n_batches: int,
    loss: float,
    log_every: int,
) -> None:
    if not logger or log_every <= 0:
        return
    step = batch_idx + 1
    if step % log_every != 0 and step != n_batches:
        return
    pct = 100.0 * step / max(n_batches, 1)
    logger.log(
        f"  Epoch {epoch}/{total_epochs} [{step}/{n_batches} {pct:.1f}%] "
        f"loss={loss:.4f}"
    )
