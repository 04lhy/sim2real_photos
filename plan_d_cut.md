# 方案 D：CUT (Contrastive Unpaired Translation) 仿真→现实风格迁移

## 1. 背景与原理

### 为什么需要 CUT

方案 B（LAB 颜色迁移）和方案 C（FDA 频域适应）只能做**全局统计层面的迁移**（亮度、对比度、低频振幅），无法改变图像的中高频纹理和局部结构。如果仿真图和真实图在以下方面存在差异，传统方法就无能为力：

- 纹理细节（材质、颗粒感）
- 局部光照（阴影、高光分布）
- 边缘清晰度（仿真通常过于锐利）
- 传感器特性（坏点、渐晕、色差）

**CUT (Contrastive Unpaired Translation)** 是一种基于 GAN 的无配对图像翻译方法，通过对比学习（PatchNCE）在特征空间拉近输入和输出的对应块（patch），同时推远不相关块。它不需要成对数据，只需要两个域的大量样本即可。

### 核心思想

```
仿真图 ──[Generator]──→ 生成图（应像真实图）
                          │
                    [Discriminator]
                     判定真/伪
                          
同时：仿真图的每个 patch 和生成图对应位置的 patch 
在特征空间中应该相似（PatchNCE Loss）
```

- **GAN Loss**：判别器区分真实图 vs 生成图
- **PatchNCE Loss**：保证生成图不丢失仿真图的结构信息
- **Identity Loss**（可选）：保证输入真实图时输出不变

### 与 CycleGAN 的区别

| | CUT | CycleGAN |
|---|---|---|
| 生成器 | 1 个 (A→B) | 2 个 (A→B, B→A) |
| 训练时间 | 较快 (~半天) | 较慢 (~1-2天) |
| 显存需求 | 较低 | 较高 |
| 生成质量 | 相当或更好 | 稳定 |
| 循环一致性 | 不需要 | 需要 |

---

## 2. 环境搭建

### 2.1 硬件要求

- **GPU**：NVIDIA GPU，建议 8GB+ 显存（最低 4GB，batch_size=1）
- **内存**：16GB+
- **磁盘**：约 10GB（图片 + 模型权重）

### 2.2 软件依赖

```bash
# 克隆 CUT 仓库
git clone https://github.com/taesungp/contrastive-unpaired-translation.git
cd contrastive-unpaired-translation

# 安装依赖
pip install torch torchvision dominate visdom
pip install opencv-python pillow numpy tqdm

# 可选：安装 visdom 用于监控训练
pip install visdom
```

### 2.3 验证环境

```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

---

## 3. 数据准备

### 3.1 目录结构

CUT 要求如下目录结构：

```
datasets/sim2real/
├── trainA/          # 仿真图（训练集）
│   ├── 00001.png
│   ├── 00002.png
│   └── ...
├── trainB/          # 真实图（训练集）
│   ├── 00001.png
│   ├── 00002.png
│   └── ...
├── testA/           # 仿真图（测试集）
│   ├── 00001.png
│   └── ...
└── testB/           # 真实图（测试集）
    ├── 00001.png
    └── ...
```

- **A 域 = 仿真图**（我们要转换的源）
- **B 域 = 真实图**（转换目标风格）

### 3.2 数据转换脚本

将 `.npy` 文件转为训练所需的 PNG 格式，并按 90%/10% 划分训练/测试集：

```python
# prepare_data.py
import numpy as np
from PIL import Image
import os, glob, random

SIM_DIR = "head_img_sim/head_img_sim"
REAL_DIR = "head_img_real/head_img_real"
OUT_DIR = "datasets/sim2real"
SPLIT = 0.9

os.makedirs(f"{OUT_DIR}/trainA", exist_ok=True)
os.makedirs(f"{OUT_DIR}/trainB", exist_ok=True)
os.makedirs(f"{OUT_DIR}/testA", exist_ok=True)
os.makedirs(f"{OUT_DIR}/testB", exist_ok=True)

sim_files = sorted(glob.glob(f"{SIM_DIR}/*.npy"))
real_files = sorted(glob.glob(f"{REAL_DIR}/*.npy"))

random.seed(42)
random.shuffle(sim_files)
random.shuffle(real_files)

def convert(files, split, out_subdir):
    n_train = int(len(files) * split)
    for i, f in enumerate(files):
        img = np.load(f)                          # (3, 240, 320)
        img = np.transpose(img, (1, 2, 0))         # -> (240, 320, 3)
        img = np.clip(img, 0, 255).astype(np.uint8)
        sub = "train" if i < n_train else "test"
        fname = f"{i:05d}.png"
        Image.fromarray(img).save(f"{out_dir}/{sub}{out_subdir}/{fname}")
    print(f"{out_subdir}: train={n_train}, test={len(files)-n_train}")

convert(sim_files, SPLIT, "A")
convert(real_files, SPLIT, "B")
print("数据准备完成")
```

### 3.3 数据量建议

- 当前有 5108 张仿真 + 5108 张真实，对于 CUT 来说足够
- 训练集 ~4600 张/域，测试集 ~500 张/域
- 如果训练太慢，可以先用 1000-2000 张快速实验

---

## 4. 训练配置

### 4.1 基础训练命令

```bash
cd contrastive-unpaired-translation

python train.py \
    --dataroot ./datasets/sim2real \
    --name sim2real_cut \
    --CUT_mode CUT \
    --batch_size 8 \
    --gpu_ids 0 \
    --load_size 320 \
    --crop_size 256 \
    --input_nc 3 \
    --output_nc 3 \
    --n_epochs 200 \
    --n_epochs_decay 200 \
    --lr 0.0002 \
    --netG resnet_9blocks \
    --netD basic \
    --lambda_NCE 1.0 \
    --lambda_GAN 1.0 \
    --no_flip
```

### 4.2 关键参数说明

| 参数 | 说明 | 推荐值 |
|---|---|---|
| `--CUT_mode` | CUT 或 FastCUT | `CUT`（质量优先）/ `FastCUT`（速度优先）|
| `--batch_size` | 批大小 | 根据显存调整，8GB → 4-8 |
| `--load_size` | 加载后缩放到此尺寸 | 320（原始宽度）|
| `--crop_size` | 随机裁剪尺寸 | 256（比原图小以允许随机裁剪增强）|
| `--input_nc` / `--output_nc` | 输入/输出通道数 | 3（RGB 图片）|
| `--n_epochs` | 恒定学习率轮数 | 200 |
| `--n_epochs_decay` | 学习率线性衰减轮数 | 200 |
| `--lr` | 初始学习率 | 0.0002（Adam 默认）|
| `--netG` | 生成器架构 | `resnet_9blocks`（推荐）/ `resnet_6blocks`（更快）|
| `--lambda_NCE` | PatchNCE 损失权重 | 1.0（默认）|
| `--no_flip` | 禁用水平翻转 | 图像有方向性时使用 |

### 4.3 FastCUT（更快版本）

如果追求速度，使用 FastCUT：

```bash
python train.py \
    --dataroot ./datasets/sim2real \
    --name sim2real_fastcut \
    --CUT_mode FastCUT \
    --batch_size 16 \
    --gpu_ids 0 \
    --load_size 320 \
    --crop_size 256 \
    --n_epochs 100 \
    --n_epochs_decay 100 \
    --netG resnet_6blocks
```

FastCUT 只有单向 GAN loss + PatchNCE，没有 identity loss，训练速度快约 2-3 倍。

### 4.4 训练监控

```bash
# 启动 visdom 服务器（另开终端）
python -m visdom.server -port 8097

# 浏览器打开 http://localhost:8097 查看训练曲线和生成样本
```

训练过程中 `checkpoints/sim2real_cut/web/` 会定期保存生成样本。

---

## 5. 推理与批量转换

### 5.1 单张测试

```bash
python test.py \
    --dataroot ./datasets/sim2real \
    --name sim2real_cut \
    --CUT_mode CUT \
    --phase test \
    --epoch latest \
    --gpu_ids 0
```

结果保存在 `results/sim2real_cut/test_latest/images/`。

### 5.2 批量转换脚本

训练完成后，将所有仿真图转为真实风格：

```python
# batch_inference.py
import torch
import numpy as np
from PIL import Image
import os, glob
from torchvision import transforms
from models.networks import define_G
from options.test_options import TestOptions

# 加载模型
opt = TestOptions().parse()
opt.name = "sim2real_cut"
opt.CUT_mode = "CUT"
opt.gpu_ids = [0]
opt.epoch = "latest"

model = define_G(3, 3, opt.netG, opt.norm, opt.use_dropout,
                 opt.init_type, opt.init_gain, opt.gpu_ids)
model.load_state_dict(torch.load(
    f"checkpoints/{opt.name}/latest_net_G.pth"))
model.eval()

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

# 批量处理
sim_files = sorted(glob.glob("head_img_sim/head_img_sim/*.npy"))
os.makedirs("output_cut", exist_ok=True)

with torch.no_grad():
    for f in sim_files:
        img = np.load(f)
        img = np.transpose(img, (1, 2, 0)).astype(np.uint8)
        img_pil = Image.fromarray(img)
        tensor = transform(img_pil).unsqueeze(0).cuda()
        fake = model(tensor)
        fake = (fake.squeeze().cpu().numpy() * 0.5 + 0.5) * 255
        fake = np.clip(fake, 0, 255).transpose(1, 2, 0).astype(np.uint8)

        fname = os.path.splitext(os.path.basename(f))[0] + ".npy"
        out = np.transpose(fake, (2, 0, 1)).astype(np.float32)
        np.save(f"output_cut/{fname}", out)

print("批量推理完成")
```

---

## 6. 预期效果与调优

### 6.1 预期改善

相比方案 B/C，CUT 能够：
- 生成逼真的纹理和材质
- 模拟真实相机的局部光照特性
- 自动学习仿真→真实的映射（包括噪声、模糊、色彩等）

### 6.2 常见问题与解决

| 问题 | 可能原因 | 解决方法 |
|---|---|---|
| 生成图模糊 | PatchNCE 权重过高 | 降低 `--lambda_NCE` 到 0.5 |
| 生成图有色块/伪影 | 训练不充分 | 增加 `--n_epochs` |
| 结构变形 | GAN loss 权重过高 | 降低 `--lambda_GAN` 到 0.5 |
| 生成图太像输入 | 模型欠拟合 | 增加训练轮数或增大模型 |
| 显存不足 | batch_size 太大 | 降低 `--batch_size` 到 1-2 |
| 训练不稳定 | 学习率太高 | 降低 `--lr` 到 0.0001 |

### 6.3 进阶技巧

1. **渐进式训练**：先用 128x128 训练 100 epoch，再用 256x256 微调 100 epoch
2. **数据增强**：CUT 默认包含随机裁剪和翻转，可根据需要调整
3. **集成 Noise**：在 CUT 输出上再叠加轻微相机噪声作为后处理
4. **Warmup**：前几个 epoch 只训练 PatchNCE，之后加入 GAN loss

---

## 7. 替代方案

如果 CUT 效果不理想，可尝试：

| 方法 | 特点 | 链接 |
|---|---|---|
| **CycleGAN** | 经典方案，双向翻译，更稳定 | [github.com/junyanz/pytorch-CycleGAN-and-pix2pix](https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix) |
| **MUNIT** | 支持多模态输出 | [github.com/NVlabs/MUNIT](https://github.com/NVlabs/MUNIT) |
| **UNIT** | 基于共享隐空间 | [github.com/mingyuliutw/UNIT](https://github.com/mingyuliutw/UNIT) |
| **AttentionGAN** | 加入注意力机制 | 基于 CycleGAN 改进 |

---

## 8. 参考资源

- CUT 论文：[Contrastive Learning for Unpaired Image-to-Image Translation (ECCV 2020)](https://arxiv.org/abs/2007.15651)
- 官方代码：[github.com/taesungp/contrastive-unpaired-translation](https://github.com/taesungp/contrastive-unpaired-translation)
- FastCUT 说明：见官方 README 的 FastCUT 部分
- 速查手册：见 [CUT_cheatsheet.md](https://github.com/taesungp/contrastive-unpaired-translation/blob/master/docs/tips.md)
