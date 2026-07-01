# AI 摄影教练

数字图像处理课程大作业。

给一张照片，它会打一个美学分、画出六维雷达图，指出曝光、构图、色彩这些方面的问题，再用中文给出拍摄和后期的改进建议；也可以一键调色、智能裁切。桌面版和网页版都能跑。

仓库地址：<https://github.com/xph813/DIP>  
演示视频（B 站）：<https://www.bilibili.com/video/BV1b2Th6oEUm>

![网页端分析界面](DIP/latex/figures/ui_main.png)

整个思路是把传统 DIP 算法和神经网络结合起来：直方图、白平衡、霍夫直线这些用 OpenCV 算，美学分和构图、场景类别交给训练好的网络判断，最后汇总成一张雷达图，再据此生成建议。

## 能做什么

- **美学评分 + 六维雷达**：曝光、构图、色彩、清晰度、主体、美学六个维度
- **传统 DIP 诊断**：曝光直方图、白平衡偏色、水平线倾斜、色彩协调、清晰度
- **主体分析**：RT-DETR 检测主体，U2-Net 算显著性，判断主体位置是否落在三分点附近
- **教练报告**：把上面的结果整理成一段中文点评，包含分项诊断、拍摄参数复盘和下次怎么拍的建议
- **自动调色**：内置预设 LUT，以及在 FiveK 上训练的可学习 3D-LUT
- **智能裁切**：生成多个候选裁切框，用美学头逐个打分，选得分最高的几个
- **参考图检索**：用 Swin 的特征向量在 AVA 高分库里找风格、场景相近的照片（FAISS）
- **实时引导**：摄像头预览叠加三分法网格和水平仪，可随时评估当前画面
- **选做模块**：Qwen2.5-VL 生成更口语化的点评、InstructPix2Pix 一句话改图（默认关闭，效果一般，详见报告）

下面分别是教练报告和 RT-DETR 在自己拍的照片上的检测结果：

| 教练报告 | 主体检测 |
| --- | --- |
| ![教练报告](DIP/latex/figures/ui_report.png) | ![检测结果](DIP/latex/figures/detect_custom.png) |

## 用到的模型与结果

| 任务 | 方法 | 数据集 | 最终结果 |
| --- | --- | --- | --- |
| 美学评分 | Swin Transformer + EMD 损失 | AVA | SRCC 0.732 / PLCC 0.733 |
| 构图分类（9 类多标签） | Swin 多标签头 | KU-PCP | macro-F1 0.719 |
| 场景识别 | Swin 分类头 | Places365 | acc 79.9% |
| 自动调色 | 可学习 3D-LUT | FiveK | 验证 PSNR 19.36 dB |
| 主体检测 | RT-DETR（COCO 预训练） | — | 直接推理 |
| 显著性 | U2-Net（预训练 ONNX） | — | 直接推理 |

美学、构图、场景三个任务共用同一个 Swin 主体，只在末尾换不同的小头。训练曲线：

![训练曲线](DIP/latex/figures/train_curves.png)

## 环境

建议 Python 3.10+，有 NVIDIA GPU 跑 Swin / U2-Net / RT-DETR 会快很多；纯 CPU 也能跑传统 DIP 诊断和推理，只是慢。

```bash
# 新建并激活一个虚拟环境（conda 或 venv 都行）
conda create -n photo python=3.10 -y
conda activate photo

pip install -r requirements.txt
```

所有 `configs/*.yaml` 里的路径都相对项目根目录（`project_root: .`），整个项目拷到别的盘也不用改配置。

## 数据与权重

数据集、预训练权重和 checkpoint 都比较大，没有放进 Git（`datasets/`、`weights/`、`checkpoints/` 已在 `.gitignore` 里）。克隆后用下载脚本拉取，详细说明见 [DOWNLOAD.md](DOWNLOAD.md)。

```bash
python scripts/download/cli.py status   # 看当前下了哪些
python scripts/download/cli.py mvp       # 最小集：AVA + Swin（约 34GB）
python scripts/download/cli.py full      # 再加 U2-Net / KU-PCP / RT-DETR
python verify_data.py                    # 检查目录结构是否齐全
```

## 训练

每次训练都会在 `logs/experiments/<名字>_<时间戳>/` 下自动保存 metrics、预测结果、图表和 `train.log`，方便复盘。

```bash
# 美学头：先用 5 万子集快速验证
python train/train_aesthetic.py --config aesthetic_50k.yaml
# 全量 Swin-Base（最终模型，SRCC 0.732）
python train/train_aesthetic.py --config aesthetic_full_base.yaml

# 构图头（KU-PCP 9 类多标签）
python train/train_composition.py --config composition.yaml

# 场景头（Places365）
python train/train_scene.py --config scene.yaml

# 可学习 3D-LUT（FiveK）
python train/train_3dlut.py --config 3dlut_fivek.yaml
```

中途断了可以接着练：

```bash
python train/train_aesthetic.py --config aesthetic_50k.yaml --resume checkpoints/aesthetic/last.pt
```

构图头训练完后，在 `configs/default.yaml` 里把 `inference.use_composition_head` 设为 `true` 即可启用。

## 运行

```bash
# 桌面版（PySide6）
python app.py

# 网页版（FastAPI，默认 http://127.0.0.1:7860）
python web_app.py
```

没有美学 checkpoint 时仍然可以做传统 DIP 诊断；各模型都是按需加载、用完释放显存，所以单卡也能把这些模型挨个跑下来。

## 目录结构

```
.
├── app.py / web_app.py     # 桌面版 / 网页版入口
├── configs/                # YAML 配置与加载器
├── dip/                    # 传统 DIP：曝光、白平衡、构图、清晰度、调色…
├── models/                 # Swin / RT-DETR / U2-Net / 3D-LUT / VLM 封装
├── engine/                 # 诊断、建议、检索、裁切、调色等业务逻辑
├── train/                  # 各任务训练脚本与实验记录
├── data/                   # 数据集 Dataset 与 FAISS 建库
├── ui/                     # 桌面版界面
├── web/                    # 网页版前后端
├── scripts/download/       # 数据集 / 权重下载脚本
└── DIP/latex/              # 课程报告（LaTeX 源码与图）
```

## 数据集与致谢

- **AVA** — 美学评分，约 25 万张带评分分布的照片
- **KU-PCP** — 户外构图分类，9 类构图手法
- **Places365** — 场景识别
- **MIT-Adobe FiveK** — 专家修图配对，用于训练 3D-LUT

主体检测用 RT-DETR 的 COCO 预训练权重，显著性用 U2-Net 预训练权重。另外自己拍了一批照片，用 LabelImg 标了边界框做测试。各方法的论文出处见课程报告的参考文献。

## 关于 AI 工具的使用

项目里的核心模型（Swin、RT-DETR、U2-Net、3D-LUT 等）由我自己调用、训练和调参。网页前端的部分布局和交互代码、报告的排版以及几个画图脚本，借助了 AI 编程助手；后端 API 和模型调用是我自己写的。所有实验数据和结论都来自真实运行的结果。
