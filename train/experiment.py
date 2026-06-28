"""实验记录：meta / metrics.csv / predictions / 配置快照；支持续训追加。"""
from __future__ import annotations

import csv
import json
import platform
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Optional


class ExperimentLogger:
    METRIC_FIELDS = [
        "epoch", "train_loss", "val_loss", "srcc", "plcc", "mae", "acc_binary",
        "lr", "epoch_time_s", "gpu_mem_mb",
    ]

    def __init__(self, exp_dir: Path, *, resumed: bool = False):
        self.dir = exp_dir
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / "predictions").mkdir(exist_ok=True)
        (self.dir / "figures").mkdir(exist_ok=True)
        self._csv_path = self.dir / "metrics.csv"
        self._jsonl_path = self.dir / "metrics.jsonl"
        self._log_file = open(self.dir / "train.log", "a", encoding="utf-8")
        if not resumed:
            with open(self._csv_path, "w", newline="", encoding="utf-8") as f:
                csv.DictWriter(f, fieldnames=self.METRIC_FIELDS).writeheader()

    @classmethod
    def create(cls, root: Path, name: str, config: dict[str, Any], command: str) -> ExperimentLogger:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        exp_dir = root / f"{name}_{ts}"
        logger = cls(exp_dir, resumed=False)

        cfg_path = Path(config.get("_config_path", ""))
        if cfg_path.is_file():
            shutil.copy2(cfg_path, exp_dir / "config.yaml")

        meta = {
            "experiment": name,
            "started_at": datetime.now().isoformat(timespec="seconds"),
            "command": command,
            "config_path": str(cfg_path),
            "python": sys.version,
            "platform": platform.platform(),
            "seed": config.get("train", {}).get("seed", 42),
            "subset_size": config.get("train", {}).get("subset_size", 0),
            "backbone": config.get("model", {}).get("backbone"),
            "paths": config.get("paths", {}),
        }
        try:
            meta["git_commit"] = (
                subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True).strip()
            )
        except Exception:
            meta["git_commit"] = None
        try:
            import torch
            meta["torch"] = torch.__version__
            meta["cuda"] = torch.version.cuda
            if torch.cuda.is_available():
                meta["gpu"] = torch.cuda.get_device_name(0)
        except Exception:
            pass
        cls._write_json(exp_dir / "meta.json", meta)
        logger.log(f"实验目录: {exp_dir}")
        return logger

    @classmethod
    def resume(cls, exp_dir: Path, command: str) -> ExperimentLogger:
        if not exp_dir.is_dir():
            raise FileNotFoundError(f"实验目录不存在: {exp_dir}")
        logger = cls(exp_dir, resumed=True)
        meta_path = exp_dir / "meta.json"
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            meta["resumed_at"] = datetime.now().isoformat(timespec="seconds")
            meta["resume_command"] = command
            cls._write_json(meta_path, meta)
        logger.log(f"续训 — 追加写入实验目录: {exp_dir}")
        return logger

    def log(self, msg: str) -> None:
        line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        self._log_file.write(line + "\n")
        self._log_file.flush()

    def log_epoch(self, row: dict[str, Any]) -> None:
        data = {k: row.get(k, "") for k in self.METRIC_FIELDS}
        with open(self._csv_path, "a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=self.METRIC_FIELDS).writerow(data)
        with open(self._jsonl_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(data, ensure_ascii=False) + "\n")

    def save_predictions(
        self,
        filename: str,
        image_ids: list[int],
        gt_means: list[float],
        pred_means: list[float],
        image_dir: Optional[Path] = None,
    ) -> Path:
        path = self.dir / "predictions" / filename
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["image_id", "image_path", "gt_mean", "pred_mean", "error"])
            for iid, gt, pred in zip(image_ids, gt_means, pred_means):
                ip = str(image_dir / f"{iid}.jpg") if image_dir else ""
                w.writerow([iid, ip, f"{gt:.4f}", f"{pred:.4f}", f"{pred - gt:.4f}"])
        return path

    def finalize(self, summary: dict[str, Any]) -> None:
        summary["finished_at"] = datetime.now().isoformat(timespec="seconds")
        self._write_json(self.dir / "summary.json", summary)
        self._log_file.close()

    @staticmethod
    def _write_json(path: Path, data: dict) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
