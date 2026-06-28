# VLM 微调基础设施（Qwen2.5-VL Coach 点评）

本目录提供 **Coach 结构化点评** 的微调骨架，用于在本地 JSONL 数据上继续训练 Qwen2.5-VL。

## 数据格式

`data/coach_vlm_train.jsonl` 每行一条：

```json
{
  "image": "datasets/AVA/images/.../000001.jpg",
  "prompt": "你是摄影教练，请输出 JSON：highlights, problems, shooting_tips",
  "response": "{\"highlights\": [...], \"problems\": [...], \"shooting_tips\": [...]}"
}
```

可从现有 Coach 会话导出：

```bash
python train/vlm_finetune/export_from_sessions.py --sessions-dir ~/coach_sessions
```

## 训练（LoRA 示例）

```bash
conda activate DL
cd /path/to/DIP_project
python train/vlm_finetune/train_lora.py \
  --config configs/default.yaml \
  --data data/coach_vlm_train.jsonl \
  --output checkpoints/vlm_coach_lora
```

## 推理接入

在 `configs/local.yaml` 覆盖 VLM 路径（待实现 loader 钩子）：

```yaml
inference:
  vlm_lora: checkpoints/vlm_coach_lora
```

## 依赖

- transformers >= 4.45
- peft, bitsandbytes（4bit 可选）
- 与主项目相同的 `weights/qwen2.5-vl` 基座
