# 任务:实现一个本地桌面软件「AI 摄影教练 (AI Photo Coach)」

你是一名资深的计算机视觉 + 桌面应用工程师。请完整实现下面描述的项目,产出可运行的代码、依赖文件和说明文档。代码要模块化、可读、带必要注释,并附 requirements.txt 和 README。遇到设计细节可自行做合理默认选择并在 README 注明。

## 0. 运行环境
- 硬件:单张 NVIDIA RTX 3090 (24GB) + AMD 7950X,本地运行,无需云服务。
- 系统:跨平台,优先在 Windows/Linux 可跑。
- 语言:Python 3.10+,PyTorch (CUDA),界面用 PySide6。
- 原则:所有模型本地运行;按需加载、用完释放显存,任何时刻不要同时加载全部大模型。

## 1. 项目目标
做一个桌面软件,帮没有专业摄影知识的人「拍好 + 修好」照片。它对一张照片给出:美学评分、分项诊断、可执行的中文建议(并关联摄影教程)、自动优化、风格调色、相似的专业参考图,以及(可选)自然语言点评。主线是「上传图片分析」,实时摄像头引导作为后期功能。

## 2. 总体架构:3 个引擎 + 配角(务必按此组织,避免模型冗余)
- 引擎 A(核心,需自训):一个 Swin Transformer 骨干,多任务共用,完成:
  1) 美学评分  2) 构图分类  3) 场景分类  4) 检索特征(取倒数第二层向量)  5) 智能裁剪(进阶)
- 引擎 B(调色/改图):预设 LUT/曲线起步,进阶加可学习 3D-LUT。
- 引擎 C(多模态,预训练):VLM 自然语言点评;可选 InstructPix2Pix 一句话调色。
- 配角(预训练,零训练):U2-Net 显著性抠主体;RT-DETR(或 Swin+检测头)目标检测。
- 传统 DIP(非 AI,OpenCV/numpy 实现):曝光直方图、白平衡、CLAHE/色调曲线、地平线检测、色彩和谐。

数据流:输入图 -> Swin 多任务 + DIP 分析 + 检测/显著性 + 检索相似图 -> 融合成评分/诊断/建议 -> 风格调色与一键优化 -> (可选)VLM 点评 -> PySide6 界面展示。

## 3. 各模块详细规格

### 3.1 引擎 A:Swin 多任务模型(核心,自训)
- 骨干:用 timm 加载 ImageNet 预训练 Swin。先用 `swin_tiny_patch4_window7_224` 跑通,支持切换到 `swin_base_patch4_window7_224`。
- 美学评分头(NIMA 方式,推荐):输出 10 维分布,用 EMD (Earth Mover's Distance) 损失训练;最终分数 = 各分桶概率加权均值(1–10)。数据集:AVA(含每图 1–10 分的评分分布,官方 train/test split)。报告指标 SRCC、PLCC、以及二分类(>5 为好)准确率。
- 构图分类头:多标签分类,9 类(rule of thirds, center, horizontal, vertical, symmetric, diagonal, curved, triangle, pattern)。数据集:KU-PCP。损失:BCEWithLogits。
- 场景分类头(可选):风光/人像/夜景/街景/美食/建筑等若干类,可用 Places365 预训练或自建小标注集。
- 检索特征:暴露一个接口,返回骨干 global pooling 后的特征向量(L2 归一化)。
- 训练实现要点:
  - 优化器 AdamW;骨干 lr 1e-4,新头 lr 1e-3;cosine 退火;weight decay 0.05。
  - batch:Tiny 用 64,Base 用 32;开启 AMP (torch.cuda.amp)。
  - 输入 224;数据增强要克制(美学/构图对裁剪敏感):用「保持长宽比 resize 到短边 256 + 居中裁 224 + 轻微水平翻转」,不要用会破坏构图的强随机裁剪/旋转。
  - 支持「先用 AVA 子集(如 5 万张)快速验证 pipeline,再全量训练」。
  - 多任务训练:美学(AVA)与构图(KU-PCP)数据集不同,采用「交替 batch 或分别训练再合并骨干」的策略,二者择优实现并说明。
  - 保存最优权重 checkpoint,提供单图推理接口。

### 3.2 引擎 B:调色模块
- 一期(传统,必做):支持加载 .cube LUT 文件与色调曲线,提供「日系 / 胶片 / 电影感 / 黑白 / 清新」等若干预设,一键套用,输出前后对比。基于 OpenCV/numpy/Pillow 实现。
- 二期(可学习,进阶):实现「Learning Image-Adaptive 3D LUTs」(Zeng et al.)类的小网络,在 FiveK(Adobe-MIT FiveK)上训练自动调色映射。
- 说明:调色是图像变换,不依赖 Swin,也不需要语言模型。

### 3.3 引擎 C:多模态点评 + 一句话调色
- VLM 点评(默认开启,预训练):用 transformers 加载 Qwen2.5-VL-7B-Instruct(支持 4-bit 量化以省显存)。输入:用户图 + 提示词。提示词中要注入 Swin/DIP 的客观指标(美学分、构图类型、曝光/白平衡诊断、检测到的主体)以约束输出,生成结构化中文点评:「整体评价 / 好在哪 / 可改进 / 下次拍摄建议」。
- 一句话调色(高阶选做,预训练):用 diffusers 加载 `timbrooks/instruct-pix2pix`,按用户中文/英文指令改图(如「调暖一点、更电影感」)。作为最后加分项,失败不影响主流程。

### 3.4 配角:检测与显著性(预训练,零训练)
- 目标检测:用 COCO 预训练的 RT-DETR(可来自 Ultralytics 或 transformers 的 RT-DETR 实现),输出主体类别与框,用于语义化构图建议。
- 显著性:用预训练 U2-Net 抠出主体区域,计算主体重心相对画面的位置。

### 3.5 检索式构图(复用 Swin 特征 + FAISS)
- 建库脚本:对一批专业参考图(公开高分图,如 Unsplash Lite / AVA 高分图 + 用户自有收藏目录)用引擎 A 的检索特征接口提特征,按场景标签存入 FAISS 索引并落盘。
- 查询:对用户图提同款特征,在「同场景」子集中找 top-k 最相似的参考图返回。界面展示参考图并给「你的构图 vs 参考」的对比建议。

### 3.6 传统 DIP 分析与一键优化(OpenCV/numpy)
- 曝光诊断:灰度直方图分析,判断过曝/欠曝/动态范围不足。
- 白平衡/偏色:灰度世界 + 白点估计,给色温偏冷/偏暖判断。
- 影调/对比度:CLAHE、gamma、色调曲线。
- 地平线检测:Canny + Hough 直线,估计倾斜角度,提供自动拉直(旋转 + 裁切)。
- 构图辅助:基于显著性主体重心,判断是否居中,给「移到三分点」建议;界面叠加三分法网格。
- 色彩和谐:HSV/色轮分析冷暖与互补色关系。
- 一键自动优化:综合上述,自动做曝光修正、白平衡、拉直、裁剪,输出优化后图与前后对比。

### 3.7 诊断与建议引擎(模板版,不需语言模型,保底)
- 把 Swin 输出 + DIP 指标 + 检测结果,用规则 + 中文模板拼成结构化诊断与可执行建议。
- 每条建议关联一张「摄影教程卡片」,卡片内容对应摄影学习阶段(曝光/构图/光线/色彩/后期)。教程文案放在一个可编辑的 JSON/YAML 资源文件中,便于扩展。
- 与 VLM 点评并存:界面可切换「结构化诊断(模板)」与「自然语言点评(VLM)」。

## 4. 软件 / UI(PySide6 桌面)
- Tab 1「上传分析」(主线):选择图片 -> 显示美学评分 + 分项雷达图(曝光/构图/色彩/清晰度) -> 结构化诊断 + 建议卡片 -> 检测/显著性可视化 -> 检索参考图 -> 风格调色下拉选择 + 一键优化前后对比 -> (按钮)生成 VLM 自然语言点评。
- Tab 2「实时引导」(后期):用 OpenCV 读 USB/笔记本摄像头,实时叠加三分法网格、水平仪、推荐裁剪框、实时美学分。支持索尼相机当 USB webcam;不做手机相机直连。
- 雷达图用 pyqtgraph 或 matplotlib 嵌入。
- 推理在后台线程进行,避免界面卡顿。

## 5. 目录结构(建议)
- `models/`:swin_multitask、retrieval、detection、saliency、color_lut、color_3dlut、vlm、instructpix2pix 各自封装,统一「按需加载/释放」接口。
- `dip/`:exposure、white_balance、tone、horizon、composition、color_harmony、auto_enhance。
- `engine/`:diagnosis(模板规则)、suggestion、tutorial_cards 资源。
- `data/`:数据集准备与 FAISS 建库脚本。
- `train/`:train_aesthetic、train_composition、train_3dlut 脚本 + 配置。
- `ui/`:PySide6 主窗口与各 Tab。
- `app.py`:程序入口。
- `requirements.txt`、`README.md`、`configs/`。

## 6. 依赖
torch、torchvision、timm、opencv-python、numpy、Pillow、pyside6、pyqtgraph 或 matplotlib、faiss-cpu(或 faiss-gpu)、transformers、accelerate、bitsandbytes(量化)、diffusers、scipy、scikit-image、pyyaml、tqdm。版本用最新稳定版,写进 requirements.txt。

## 7. 实现顺序(请按里程碑分阶段交付,先保证可运行)
1. MVP:Swin-Tiny 美学评分 + DIP 曝光/白平衡/拉直 + 上传界面 + 规则裁剪 + 模板建议。
2. 完整版:构图头 + 场景头 + 雷达图 + 教程卡片 + 一键优化 + 预设 LUT 调色 + RT-DETR 语义建议。
3. 加分版:检索式构图(Swin 特征 + FAISS)+ VLM 点评 + 可学习 3D-LUT。
4. 高阶选做:InstructPix2Pix 一句话调色 + 实时摄像头引导。

## 8. 关键约束
- 只有引擎 A 的 Swin 需要自己训练,其余模型一律用官方预训练权重,提供自动下载或下载说明。
- 显存:模型按需加载、用完 `torch.cuda.empty_cache()` 释放;VLM 支持 4-bit。
- 训练脚本要支持「子集快速验证」和「全量训练」两种模式,记录并打印 SRCC/PLCC 等指标。
- 数据集不随仓库附带,提供下载与放置路径说明(AVA、KU-PCP、GAICv2、FiveK、Unsplash Lite)。
- 全程中文界面与中文建议文案。

## 9. 交付物
- 完整可运行代码、requirements.txt、README(含环境安装、数据集下载与放置、训练命令、运行命令、各模型权重获取方式)、配置文件、示例运行说明。
- 若有无法完成项,在 README 标注 TODO 与原因。
