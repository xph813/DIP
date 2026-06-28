#!/usr/bin/env bash
# AI Photo Coach — 本地打包脚本（PyInstaller）
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

APP_NAME="AI-Photo-Coach"
ENTRY="app.py"
DIST="$ROOT/dist/$APP_NAME"

echo "==> 检查 PyInstaller"
python -c "import PyInstaller" 2>/dev/null || pip install pyinstaller

echo "==> 打包 $APP_NAME"
pyinstaller --noconfirm --clean \
  --name "$APP_NAME" \
  --windowed \
  --add-data "configs:configs" \
  --add-data "engine/tutorial_cards.yaml:engine" \
  --hidden-import=PIL \
  --hidden-import=cv2 \
  --hidden-import=yaml \
  "$ENTRY"

echo "==> 复制权重与索引提示"
mkdir -p "$DIST/README_PACKAGING"
cat > "$DIST/README_PACKAGING/weights.txt" <<'EOF'
打包后请手动放置以下资源（体积过大未内置）：
  checkpoints/aesthetic_base/best_srcc.pt
  checkpoints/scene/best_acc.pt
  checkpoints/composition/best_f1.pt
  indexes/faiss_ava/
  weights/swin/ weights/u2net/ weights/rtdetr/ weights/qwen2.5-vl/ (可选)
EOF

echo "完成: $DIST"
