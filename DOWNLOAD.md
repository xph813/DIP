# 数据与模型下载指南

克隆仓库后，`datasets/`、`weights/`、`checkpoints/` 不在 Git 中，需本地下载或自行训练。

## 快速开始

```bash
pip install -r requirements.txt
pip install huggingface_hub tqdm   # 下载脚本依赖

# 查看当前进度
python scripts/download/cli.py status

# 最小可跑分析（AVA + Swin，~34GB）
python scripts/download/cli.py mvp

# 完整训练/推理（+ U2-Net / KU-PCP / RT-DETR）
python scripts/download/cli.py full

# 加分项（+ Qwen-VL / Pix2Pix / Unsplash）
python scripts/download/cli.py bonus

# §9 大项（Places365 + FiveK + Pix2Pix diffusers，~100GB）
python scripts/download/cli.py section9

# FiveK 专家修图 parquet（LUT 实验，可选）
python scripts/download/cli.py expert

# 全部
python scripts/download/cli.py all
```

验证目录结构：

```bash
python verify_data.py
```

## 下载阶段说明

| 阶段 | 命令 | 主要内容 | 约体积 |
|------|------|----------|--------|
| **mvp** | `cli.py mvp` | AVA 元数据 + 全量图、Swin-Tiny 预训练 | ~34GB |
| **full** | `cli.py full` | mvp + U2-Net、KU-PCP、RT-DETR | +~2GB |
| **bonus** | `cli.py bonus` | full + Qwen2.5-VL、InstructPix2Pix、Unsplash Lite | +~55GB |
| **section9** | `cli.py section9` | Pix2Pix diffusers、Places365、FiveK tar | ~100GB |
| **expert** | `cli.py expert` | FiveK 专家修图 HF parquet | ~12GB/6 分片 |

## 运行时真正用到的组件

### 核心（Web / 分析主路径）

| 组件 | 数据/权重 | 用途 |
|------|-----------|------|
| Swin 美学头 | AVA + `checkpoints/aesthetic_base/best_srcc.pt` | 评分、雷达、智能裁切 |
| U2-Net | `weights/u2net/u2net.onnx` | 显著性、构图重心 |
| RT-DETR | `weights/rtdetr/rtdetr-l.pt` | 目标检测 |
| 构图头 | KU-PCP + `checkpoints/composition/best_f1.pt` | 构图规则 |
| 场景头 | Places365 + `checkpoints/scene/best_acc.pt` | 场景分类、检索 |
| Qwen-VL | `weights/qwen2.5-vl/` | 自然语言点评、AI Coach |
| FAISS | AVA 子集 + 上面几个头 | 相似参考图 |

### 可选

| 组件 | 说明 |
|------|------|
| 3D-LUT | 需 `checkpoints/lut3d/best.pt` + FiveK 训练数据 |
| InstructPix2Pix | 默认 generative 关闭，多数改图走 Develop / VLM |
| FiveK 专家 parquet | 仅 LUT 专家实验 |
| Unsplash Lite | 可选参考图索引 |

**自训 checkpoint**（`checkpoints/`）需自行训练或从 Release 获取，不在下载脚本中。

## 实验效果参考

| 任务 | 最佳结果 | 评价 |
|------|----------|------|
| 美学评分（AVA 全量） | SRCC **0.732** | 主引擎可靠 |
| 构图（KU-PCP） | macro-F1 **0.719** | 可用 |
| 场景（Places365） | acc **79.9%** | 检索够用 |
| 3D-LUT（FiveK tar 版） | PSNR **19.36 dB** | 推荐 checkpoint |

谨慎展示：FiveK 专家 WebP 版 LUT（PSNR ~13–14 dB）、Pix2Pix 生成式改图、VLM 规划稳定性。

## 常用选项

```bash
# 指定项目根（默认当前仓库根）
python scripts/download/cli.py mvp --root .

# Mac 下载到外置目录后再 rsync
python scripts/download/cli.py mvp --root ~/Downloads/ai_photo_coach

# 海外直连 HuggingFace
python scripts/download/cli.py mvp --endpoint https://huggingface.co

# Places365 先尝试 OpenDataLab（需 openxlab login）
python scripts/download/cli.py places365 --china

# §9 进度监视
python scripts/download/cli.py watch

# FiveK 专家：指定专家字母与分片数
python scripts/download/cli.py expert --expert c --shards 6
```

导出 FiveK 专家训练对（需已下载 parquet）：

```bash
python scripts/download_fivek_expert.py --skip-download
```

## 旧脚本（仍可用，内部转发到新 CLI）

| 旧脚本 | 等价命令 |
|--------|----------|
| `download_mac.py mvp` | `scripts/download/cli.py mvp --root ~/Downloads/ai_photo_coach` |
| `download_section9.py all` | `scripts/download/cli.py section9` |
| `download_mac_section9.py all` | Places365 + FiveK（Mac，不含 Pix2Pix） |
| `bash download_mac.sh` | `scripts/download/cli.py` |

## 依赖工具

- **aria2c**（可选）：大文件多线程，`apt install aria2` / `brew install aria2`
- **openxlab**（可选）：`--china` 下载 Places365 时需要 `openxlab login`

## 不上传 GitHub 的内容

见 `.gitignore`：`datasets/`、`weights/`、`checkpoints/`、`cache/`、`logs/`、`.venv/`、`.copy_log.txt` 等。
