#!/usr/bin/env bash
# 顺序训练：场景头 v2 → 3D-LUT FiveK
set -euo pipefail
export PYTHONUNBUFFERED=1
cd "$(dirname "$0")/.."
ROOT="$(pwd)"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate DL

LOG_DIR="$ROOT/logs"
mkdir -p "$LOG_DIR"
STAMP="$(date +%Y%m%d_%H%M%S)"
LOG="$LOG_DIR/retrain_${STAMP}.log"

exec > >(tee -a "$LOG") 2>&1
echo "========== 重训开始 $(date) =========="
echo "日志: $LOG"
echo "GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo '无 GPU')"

echo ""
echo ">>> [1/2] 场景头 scene_v2（50 万 Places365 + 骨干微调，约数小时）"
python train/train_scene.py --config scene.yaml

echo ""
echo ">>> [2/2] 3D-LUT FiveK（5000 对，约 1–2 小时）"
python train/train_3dlut.py --config 3dlut_fivek.yaml

echo ""
echo "========== 全部完成 $(date) =========="
echo "场景权重: checkpoints/scene/best_acc.pt"
echo "LUT 权重: checkpoints/lut3d/best.pt"
