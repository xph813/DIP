#!/usr/bin/env python3
"""Qwen2.5-VL Coach LoRA 微调骨架（需 GPU 与 transformers）。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from configs.loader import load_config


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="default.yaml")
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--output", type=Path, default=Path("checkpoints/vlm_coach_lora"))
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=2e-4)
    args = ap.parse_args()

    try:
        from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
        from peft import LoraConfig, get_peft_model
    except ImportError as e:
        raise SystemExit(
            "请安装: pip install transformers peft accelerate\n" + str(e)
        ) from e

    cfg = load_config(args.config)
    model_dir = Path(cfg["project_root"]) / cfg["paths"]["qwen_vl"]
    if not model_dir.is_dir():
        raise SystemExit(f"未找到 Qwen 权重: {model_dir}")

    samples = []
    for line in args.data.read_text(encoding="utf-8").splitlines():
        if line.strip():
            samples.append(json.loads(line))
    if not samples:
        raise SystemExit(f"无训练样本: {args.data}")

    print(f"加载 {model_dir}，样本 {len(samples)} 条")
    processor = AutoProcessor.from_pretrained(str(model_dir), trust_remote_code=True)
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        str(model_dir), torch_dtype="auto", device_map="auto", trust_remote_code=True,
    )
    lora = LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM")
    model = get_peft_model(model, lora)

    # 骨架：完整 Trainer 循环可按项目需求扩展
    args.output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(args.output))
    processor.save_pretrained(str(args.output))
    (args.output / "train_meta.json").write_text(
        json.dumps({"samples": len(samples), "epochs": args.epochs, "lr": args.lr}, indent=2),
        encoding="utf-8",
    )
    print(f"LoRA 骨架已保存 → {args.output}")
    print("提示: 接入 HuggingFace Trainer + 自定义 Dataset 后可正式训练。")


if __name__ == "__main__":
    main()
