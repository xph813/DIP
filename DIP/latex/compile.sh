#!/usr/bin/env bash
# 一键编译 PDF。所有 TeX 命令用绝对路径，不依赖 Cursor 的 PATH。
set -euo pipefail
TEX="/Library/TeX/texbin"
cd "$(dirname "$0")"
export PATH="${TEX}:${PATH}"
exec "${TEX}/latexmk" -f egpaper_final.tex
