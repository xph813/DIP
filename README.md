# AI 摄影 Coach

本地桌面摄影分析工具：Swin 美学评分 + 六维雷达图 + DIP 诊断 + RT-DETR 主体提示 + 中文建议 + 一键优化。

## 环境

```bash
conda activate DL
cd /path/to/DIP_project   # 项目根目录，路径可任意
pip install -r requirements.txt
```

所有 `configs/*.yaml` 中的路径均相对 `project_root`（默认 `.`），整项目拷贝到其他磁盘后无需改配置。

硬件：NVIDIA GPU 推荐（Swin / U2-Net / RT-DETR）；CPU 可跑 DIP 与训练（较慢）。

## 数据与权重

克隆后需自行下载数据与预训练权重（Git 不含 `datasets/`、`weights/`、`checkpoints/`）。详见 **[DOWNLOAD.md](DOWNLOAD.md)**。

```bash
python scripts/download/cli.py status   # 查看进度
python scripts/download/cli.py mvp      # 最小集：AVA + Swin (~34GB)
python scripts/download/cli.py full     # + U2-Net / KU-PCP / RT-DETR
python verify_data.py                   # 检查目录结构
```

阶段 B 额外权重：`weights/u2net/u2net.onnx`、`weights/rtdetr/rtdetr-l.pt`。

## 训练

### 美学头

**5 万子集快速验证：**

```bash
python train/train_aesthetic.py --config aesthetic_50k.yaml
```

**全量 Swin-Base（已训 SRCC 0.732）：**

```bash
python train/train_aesthetic.py --config aesthetic_full_base.yaml
```

Checkpoint：`checkpoints/aesthetic_base/best_srcc.pt`

### 构图头（KU-PCP 9 类多标签）

```bash
python train/train_composition.py --config composition.yaml
```

Checkpoint：`checkpoints/composition/best_f1.pt`  
训练完成后在 `configs/default.yaml` 设 `inference.use_composition_head: true`。

### 实验记录

每次训练在 `logs/experiments/<name>_<timestamp>/` 自动保存 metrics、预测、图表与 `train.log`。

**断点续训：**

```bash
python train/train_aesthetic.py --config aesthetic_50k.yaml --resume checkpoints/aesthetic/last.pt
python train/train_composition.py --config composition.yaml --resume checkpoints/composition/last.pt
```

## 运行 GUI

```bash
python app.py
```

界面包含两个 Tab：

- **上传分析**：原图/优化对比、雷达图、FAISS 参考图、风格预设、**InstructPix2Pix 一句话改图**、Qwen VLM 点评
- **实时引导**：摄像头预览 + 三分法网格 + 水平仪 + 按需评估当前帧美学分

无美学 checkpoint 时仍可进行 DIP 诊断；各模型按需加载，用完释放显存。

### InstructPix2Pix 改图

权重：`weights/instruct-pix2pix/`（diffusers 格式）。选图后输入中文/英文指令，点击「AI 改图」。首次加载约 1 分钟，单张 ~10–20 秒（512 边长，15 步）。

### 实时引导

打开「实时引导」Tab →「打开摄像头」。勾选三分法/水平仪叠加；「评估当前帧」会短暂加载 Swin 美学头。

## 功能范围

- [x] Swin 美学训练 + 推理
- [x] DIP + 六维雷达 + RT-DETR + 构图头
- [x] FAISS 检索 + 预设 LUT + 3D-LUT + VLM 点评
- [x] InstructPix2Pix 一句话改图
- [x] 实时摄像头引导（三分法 + 水平仪 + 美学评估）
