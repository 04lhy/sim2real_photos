# Sim2Real Patch Translation

基于 CUT (Contrastive Unpaired Translation) 的仿真到真实图像风格迁移，专为机器人视觉场景设计。

## 概述

将仿真环境中的图像（白色/灰色物体 + 冷色调桌面背景）迁移为真实环境风格（红色物体 + 暖色调背景），同时保持物体结构和机械臂原样保留。

核心思路：**Patch 级无配对翻译**——将整图拆分为物体 patch 和背景 patch 分别训练，消除位置偏置，让判别器专注学习纹理和颜色映射。

## 效果对比

| 输入 (Sim) | 输出 (Translated) |
|------------|-------------------|
| 白/灰物体, 仿真桌面 | 红色物体, 真实桌面纹理 |

## 方法架构

```
仿真图 ──→ 分割 ──→ 物体 patch ──→ Obj Model (CUT)  ──→ 颜色迁移 (白→红)
        │                                              │
        └──→ 背景图 ────→ Bg Model (FastCUT) ──→ 纹理迁移 (仿真→真实)
                        │
                    机械臂 ──────────────────────────→ 原样保留 + LAB 色调匹配
                                                     │
                                                ──→ 合成输出
```

## 数据集

所有 patch 已预处理为 128×128 RGB PNG：

| 数据集 | trainA (sim) | trainB (real) | 用途 |
|--------|-------------|---------------|------|
| Obj | 4,597 | 5,866 | 物体白→红 + 纹理迁移 |
| Bg | 13,791 | 13,799 | 桌面/墙壁纹理迁移 |

## 快速开始

### 环境要求

- Python 3.13+
- CUDA 12.8+
- GPU: NVIDIA Blackwell 架构 (RTX 50 系列)，8GB+ 显存

### 安装

完整部署步骤见 [startup_guide.md](startup_guide.md)。

```bash
# 1. 克隆项目
git clone <repo-url> && cd transform_picture

# 2. 克隆 CUT
git clone https://github.com/taesungp/contrastive-unpaired-translation.git

# 3. 创建环境
conda create -n cut2 python=3.13 -y && conda activate cut2
pip install --pre torch torchvision --index-url https://download.pytorch.org/whl/nightly/cu128
pip install dominate opencv-python pillow numpy tqdm packaging

# 4. 修复 CUT 源码: cut_model.py L22, choices 从字符串改为列表
# '(CUT, cut, FastCUT, fastcut)' → ['CUT', 'cut', 'FastCUT', 'fastcut']
```

### 训练

```bash
# Obj Model (~10h)
python contrastive-unpaired-translation/train.py \
    --dataroot output_plan_a/cut_dataset/obj --name sim2real_obj \
    --CUT_mode CUT --batch_size 8 --gpu_ids 0 \
    --load_size 128 --crop_size 128 --input_nc 3 --output_nc 3 \
    --n_epochs 200 --n_epochs_decay 200 --lr 0.0002 \
    --netG resnet_9blocks --netD basic \
    --lambda_NCE 2.0 --lambda_GAN 0.5 \
    --no_flip --preprocess none --display_id -1

# Bg Model (~3.5h)
python contrastive-unpaired-translation/train.py \
    --dataroot output_plan_a/cut_dataset/bg --name sim2real_bg \
    --CUT_mode FastCUT --batch_size 16 --gpu_ids 0 \
    --load_size 128 --crop_size 128 --input_nc 3 --output_nc 3 \
    --n_epochs 100 --n_epochs_decay 100 --lr 0.0002 \
    --netG resnet_6blocks --netD basic \
    --lambda_NCE 1.0 --lambda_GAN 1.0 \
    --no_flip --preprocess none --display_id -1
```

### 推理

```bash
python plan_a_inference.py \
    --obj-ckpt contrastive-unpaired-translation/checkpoints/sim2real_obj/latest_net_G.pth \
    --bg-ckpt contrastive-unpaired-translation/checkpoints/sim2real_bg/latest_net_G.pth \
    --gpu 0
```

## 核心设计决策

| 决策 | 理由 |
|------|------|
| Patch 级训练 (128×128) | 消除物体位置偏置，让判别器学纹理而非位置 |
| Obj + Bg 双模型 | 物体需结构保持 (高 NCE)，背景需纹理真实感 (高 GAN) |
| CUT > CycleGAN | 单向翻译更快、更省显存，PatchNCE 对比损失保结构 |
| 机械臂不参与翻译 | 保持结构完整性，通过 LAB 色彩空间色调匹配融入背景 |

## 文件结构

```
transform_picture/
├── plan_a_pipeline.py              # 数据预处理 (分割 + patch 提取)
├── plan_a_inference.py             # 推理脚本
├── plan_a_cut_training.md          # 方案详细文档
├── plan_d_cut.md                   # CUT 原理速查
├── startup_guide.md                # 环境部署指南
├── output_plan_a/
│   └── cut_dataset/                # 预处理训练数据
│       ├── obj/  (trainA/B, testA/B)
│       └── bg/   (trainA/B, testA/B)
└── contrastive-unpaired-translation/  # CUT 仓库 (需克隆)
```

## 硬件兼容性

本项目使用 RTX 5060 (Blackwell sm_120)，需 PyTorch nightly cu128。其他 GPU 兼容性：

| GPU 架构 | CUDA 计算能力 | 可用 PyTorch |
|----------|--------------|-------------|
| RTX 5060+ (Blackwell) | sm_120 | nightly cu128 |
| RTX 30/40 系列 | sm_80-sm_90 | stable cu124 |
| 更旧 GPU | sm_50-sm_75 | stable cu124 |

## License

MIT
