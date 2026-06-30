#!/usr/bin/env bash
# 清理 LaTeX 中间文件
set -euo pipefail
TEX="/Library/TeX/texbin"
cd "$(dirname "$0")"
export PATH="${TEX}:${PATH}"
"${TEX}/latexmk" -C egpaper_final.tex
echo "✅ 已清理中间文件"
