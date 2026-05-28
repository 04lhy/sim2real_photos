# 方案 A — CUT 训练计划与配置方案

## 1. 项目概述

### 1.1 目标

训练两个 CUT (Contrastive Unpaired Translation) 模型，将仿真图风格迁移为真实图风格：

| 模型 | 用途 | 源域 (A) | 目标域 (B) | 核心任务 |
|------|------|----------|------------|----------|
| **Obj Model** | 物体翻译 | Sim 白/灰物体 patch | Real 红色物体 patch | 白→红, 仿真纹理→真实纹理 |
| **Bg Model** | 背景翻译 | Sim 桌面/墙壁 patch | Real 桌面/墙壁 patch | 仿真桌面→真实桌面 |

### 1.2 数据集

```
output_plan_a/cut_dataset/
├── obj/
│   ├── trainA/  4597 patches    (sim 物体)
│   ├── testA/    511 patches
│   ├── trainB/  5866 patches    (real 物体)
│   └── testB/    652 patches
├── bg/
│   ├── trainA/ 13791 patches    (sim 背景)
│   ├── testA/  1533 patches
│   ├── trainB/ 13799 patches    (real 背景)
│   └── testB/  1534 patches
```

- 所有 patch 已预处理为 **128×128 RGB PNG**
- 背景 patch 已排除机械臂和顶部非桌面区域，纯度 > 99.9%
- 物体 patch 带 25% padding + 边缘羽化

### 1.3 为什么用 Patch 级翻译

Sim 物体在图像中央（白色），Real 物体在右上角（红色）。如果把整图喂给 GAN，判别器会学到位置偏置（"红色在右上=真"），导致生成质量差。Patch 级翻译去除了位置信息，判别器只能学习纹理和颜色映射。

---

## 2. 硬件与软件要求

### 2.1 当前硬件

| 组件 | 规格 | 评估 |
|------|------|------|
| GPU | NVIDIA RTX 5060 Laptop (8GB) | 满足，需控制 batch_size |
| 内存 | 15GB DDR | 充足 |
| CPU | 24 线程 | 充足 |
| 磁盘 | — | 需约 5GB（图片 + checkpoints） |

### 2.2 软件依赖

```bash
# 1. 克隆 CUT 仓库
cd /home/lhy/Desktop/transform_picture
git clone https://github.com/taesungp/contrastive-unpaired-translation.git
cd contrastive-unpaired-translation

# 2. 安装依赖
pip install torch torchvision dominate
pip install opencv-python pillow numpy tqdm

# 3. 可选: Visdom (训练监控)
pip install visdom
```

### 2.3 显存估算

| 配置 | batch_size | 预估显存 | 适用 |
|------|-----------|---------|------|
| 保守 | 4 | ~4GB | 首次测试 |
| **推荐** | **8** | **~6GB** | **平衡速度与安全** |
| 极限 | 16 | ~8GB | 可能 OOM |

128×128 小尺寸 patch 使得显存压力远小于全图训练（320×240），batch_size=8 完全安全。

---

## 3. 训练方案

### 3.1 总体策略

```
阶段 1: 训练 Obj Model (CUT, 400 epochs)  ← 结构保持优先, 耗时长
阶段 2: 训练 Bg Model  (FastCUT, 200 epochs) ← 速度优先, 纹理迁移
阶段 3: 推理验证
```

Obj Model 和 Bg Model **可以串行训练**（显存限制），先训练较慢的 Obj Model，期间观察效果，再训练 Bg Model。

### 3.2 Obj Model 训练命令

```bash
cd /home/lhy/Desktop/transform_picture/contrastive-unpaired-translation

python train.py \
    --dataroot /home/lhy/Desktop/transform_picture/output_plan_a/cut_dataset/obj \
    --name sim2real_obj \
    --CUT_mode CUT \
    --batch_size 8 \
    --gpu_ids 0 \
    --load_size 128 \
    --crop_size 128 \
    --input_nc 3 \
    --output_nc 3 \
    --n_epochs 200 \
    --n_epochs_decay 200 \
    --lr 0.0002 \
    --netG resnet_9blocks \
    --netD basic \
    --lambda_NCE 2.0 \
    --lambda_GAN 0.5 \
    --no_flip \
    --preprocess none
```

**关键参数说明：**

| 参数 | 值 | 原因 |
|------|---|------|
| `--CUT_mode CUT` | CUT | 物体翻译需要精确结构保持，CUT 比 FastCUT 质量更好 |
| `--lambda_NCE 2.0` | 2.0 | **提高结构保持权重** — 物体形状必须严格保持，颜色/纹理可以变化 |
| `--lambda_GAN 0.5` | 0.5 | **降低 GAN 权重** — 让判别器压力减小，生成器更关注内容保持 |
| `--netG resnet_9blocks` | 9 blocks | 更深网络 → 更大感受野 → 更好的纹理生成 |
| `--n_epochs 200 --n_epochs_decay 200` | 400 total | 物体翻译需要更多迭代收敛 |
| `--no_flip` | 关闭 | 物体有方向性（夹爪抓取方向），水平翻转会引入歧义 |
| `--preprocess none` | 无预处理 | 数据已手动 resize 到 128×128 |

### 3.3 Bg Model 训练命令

```bash
cd /home/lhy/Desktop/transform_picture/contrastive-unpaired-translation

python train.py \
    --dataroot /home/lhy/Desktop/transform_picture/output_plan_a/cut_dataset/bg \
    --name sim2real_bg \
    --CUT_mode FastCUT \
    --batch_size 16 \
    --gpu_ids 0 \
    --load_size 128 \
    --crop_size 128 \
    --input_nc 3 \
    --output_nc 3 \
    --n_epochs 100 \
    --n_epochs_decay 100 \
    --lr 0.0002 \
    --netG resnet_6blocks \
    --netD basic \
    --lambda_NCE 1.0 \
    --lambda_GAN 1.0 \
    --no_flip \
    --preprocess none
```

**关键参数说明：**

| 参数 | 值 | 原因 |
|------|---|------|
| `--CUT_mode FastCUT` | FastCUT | 背景纹理迁移不需要精确一一对应，FastCUT 快 2-3 倍 |
| `--lambda_NCE 1.0` | 默认 | 背景结构不需要严格保持 |
| `--lambda_GAN 1.0` | 默认 | 背景纹理真实感更重要 |
| `--netG resnet_6blocks` | 6 blocks | 更轻量，背景纹理不需要太深网络 |
| `--batch_size 16` | 16 | FastCUT+6blocks 显存消耗小，可以用大 batch |
| `--n_epochs 100 --n_epochs_decay 100` | 200 total | 数据集大 (13k+ patches)，收敛较快 |

### 3.4 训练时间估算

| 模型 | batch | 每 epoch 时间 | 总 epoch | 预估总时间 |
|------|-------|-------------|---------|-----------|
| Obj (CUT) | 8 | ~90s | 400 | **~10 小时** |
| Bg (FastCUT) | 16 | ~60s | 200 | **~3.5 小时** |

> 基于 RTX 5060 8GB 估算。Bg 模型尽管数据量是 Obj 的 3 倍，但 FastCUT 单 epoch 更快且总 epoch 更少。

---

## 4. 训练监控

### 4.1 Visdom (推荐)

```bash
# 终端 1: 启动 Visdom 服务器
python -m visdom.server -port 8097

# 终端 2: 运行训练 (自动连接 Visdom)
python train.py ...
```

浏览器打开 `http://localhost:8097` 查看：
- **Loss 曲线**: GAN loss 和 NCE loss 应逐步下降并趋于稳定
- **生成样本**: `checkpoints/sim2real_obj/web/` 下每个 epoch 保存的生成图

### 4.2 关键观察指标

| 阶段 | 观察点 | 正常表现 | 异常表现 |
|------|--------|---------|---------|
| 前 50 epoch | 生成样本雏形 | 颜色开始偏红, 纹理模糊 | 完全不像、纯色块 |
| 50-200 epoch | 纹理细化 | 物体结构清晰, 颜色接近 real | 物体变形、伪影 |
| 200-400 epoch | 收敛 | 生成稳定, 细节丰富 | loss 震荡、模式崩溃 |

### 4.3 不启动 Visdom 时的检查

训练过程中 `checkpoints/sim2real_obj/web/` 会定期保存生成样本图。可以用文件浏览器直接查看，或：

```bash
# 查看最新生成的样本
ls -t checkpoints/sim2real_obj/web/images/ | head -20
```

---

## 5. 检查点 (Checkpoint) 策略

CUT 默认每 5 个 epoch 保存一次 checkpoint：

```
checkpoints/sim2real_obj/
├── latest_net_G.pth     # 最新生成器
├── latest_net_D.pth     # 最新判别器
├── 5_net_G.pth          # epoch 5
├── 10_net_G.pth         # epoch 10
├── ...
└── web/                 # 生成样本可视化
```

**最佳 checkpoint 选择**：
- 不一定是 `latest`（可能过拟合）
- 查看 `web/` 中的生成样本，选 **生成质量最好** 的 epoch
- 通常 300-400 epoch 之间效果最好

---

## 6. 推理方案

训练完成后，使用 `plan_a_inference.py` 批量推理：

```bash
python plan_a_inference.py \
    --obj-ckpt contrastive-unpaired-translation/checkpoints/sim2real_obj/latest_net_G.pth \
    --bg-ckpt contrastive-unpaired-translation/checkpoints/sim2real_bg/latest_net_G.pth \
    --gpu 0
```

推理流程：
1. 分割仿真图 → 物体 mask + 机械臂 mask
2. 物体 patch → Obj Model 翻译 (白→红, 仿真纹理→真实纹理)
3. 背景整图 → Bg Model 翻译 (分块 + Hanning 窗混合)
4. 机械臂原样保留 + LAB 色调匹配
5. 合成：背景译图 + 色调匹配的机械臂 + 翻译后物体

---

## 7. 预期效果与调优

### 7.1 预期改善

| 方面 | 预期效果 |
|------|---------|
| 物体颜色 | 白/灰 → 红色，且保持物体形状 |
| 物体纹理 | 仿真光滑纹理 → 真实材质纹理 |
| 背景色调 | 仿真冷色调 → 真实暖色调 |
| 背景细节 | 桌面/墙壁纹理更真实 |
| 机械臂 | 原样保留（不参与翻译），色调匹配背景 |

### 7.2 常见问题与解决

| 问题 | 症状 | 解决方法 |
|------|------|---------|
| 物体变形 | 生成物体形状扭曲 | 提高 `--lambda_NCE` 到 3.0，降低 `--lambda_GAN` 到 0.3 |
| 颜色不红 | 物体译后仍偏白 | 增加 `--n_epochs` 到 500，或降低 `--lambda_NCE` 到 1.5 |
| 伪影/色块 | 生成图有不自然色块 | 训练不充分，增加 epoch；或 batch_size 过小，增大 |
| 背景太像输入 | 背景几乎没有变化 | FastCUT 欠拟合，切换为 `--CUT_mode CUT` |
| 背景过拟合 | 背景全是相同纹理 | 增加数据增强：去掉 `--preprocess none`，开启随机裁剪 |
| OOM | CUDA out of memory | 降低 `--batch_size` 到 4 或 2 |

### 7.3 如果 Obj Model 效果不好

Obj Model 更难训练（数据量少 + 结构保持要求高），可以尝试：

1. **渐进式训练**: 先用 64×64 训练 100 epoch，再 128×128 微调 200 epoch
2. **降低 GAN 权重**: `--lambda_GAN 0.3`
3. **切换为 CycleGAN**: 双向翻译更稳定但更慢
4. **增加数据**: 用更多 epoch 或轻微的旋转增强

---

## 8. 训练执行清单

```bash
# ===== Step 1: 克隆 CUT =====
cd /home/lhy/Desktop/transform_picture
git clone https://github.com/taesungp/contrastive-unpaired-translation.git
cd contrastive-unpaired-translation
pip install torch torchvision dominate

# ===== Step 2 (可选): 启动 Visdom 监控 =====
python -m visdom.server -port 8097 &
# 浏览器打开 http://localhost:8097

# ===== Step 3: 训练 Obj Model (预计 10 小时) =====
python train.py \
    --dataroot /home/lhy/Desktop/transform_picture/output_plan_a/cut_dataset/obj \
    --name sim2real_obj \
    --CUT_mode CUT \
    --batch_size 8 \
    --gpu_ids 0 \
    --load_size 128 \
    --crop_size 128 \
    --input_nc 3 \
    --output_nc 3 \
    --n_epochs 200 \
    --n_epochs_decay 200 \
    --lr 0.0002 \
    --netG resnet_9blocks \
    --netD basic \
    --lambda_NCE 2.0 \
    --lambda_GAN 0.5 \
    --no_flip \
    --preprocess none

# ===== Step 4: 训练 Bg Model (预计 3.5 小时) =====
python train.py \
    --dataroot /home/lhy/Desktop/transform_picture/output_plan_a/cut_dataset/bg \
    --name sim2real_bg \
    --CUT_mode FastCUT \
    --batch_size 16 \
    --gpu_ids 0 \
    --load_size 128 \
    --crop_size 128 \
    --input_nc 3 \
    --output_nc 3 \
    --n_epochs 100 \
    --n_epochs_decay 100 \
    --lr 0.0002 \
    --netG resnet_6blocks \
    --netD basic \
    --lambda_NCE 1.0 \
    --lambda_GAN 1.0 \
    --no_flip \
    --preprocess none

# ===== Step 5: 推理 =====
cd /home/lhy/Desktop/transform_picture
python plan_a_inference.py \
    --obj-ckpt contrastive-unpaired-translation/checkpoints/sim2real_obj/latest_net_G.pth \
    --bg-ckpt contrastive-unpaired-translation/checkpoints/sim2real_bg/latest_net_G.pth \
    --gpu 0
```

---

## 9. 文件结构总览

```
transform_picture/
├── plan_a_pipeline.py              # 数据预处理 (分割 + patch 提取 + 数据集)
├── plan_a_inference.py             # 推理脚本 (加载模型 + 批量转换)
├── plan_a_cut_training.md          # 本文档
├── plan_d_cut.md                   # CUT 原理速查
├── contrastive-unpaired-translation/  # CUT 仓库 (需克隆)
│   ├── train.py                    # 训练入口
│   ├── checkpoints/                # 模型权重
│   └── ...
├── output_plan_a/
│   ├── cut_dataset/                # 训练数据 (已就绪)
│   │   ├── obj/
│   │   └── bg/
│   ├── segmentation/               # 分割可视化
│   ├── patches/                    # 提取的 patch 预览
│   └── final/                      # 推理输出
├── head_img_sim/                   # 原始仿真图 (5108 张)
└── head_img_real/                  # 原始真实图 (5108 张)
```
