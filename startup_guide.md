# CUT 训练环境部署与启动指南

## 环境信息

- GPU: RTX 5060 8GB / 其他 Blackwell 架构 GPU (sm_120)
- CUDA: 12.8
- Python: 3.13
- PyTorch: 2.12.0.dev+cu128 (nightly)

> **为什么用 nightly**: Blackwell (sm_120) 架构的 GPU 截至 2026-05 在所有 PyTorch 稳定版中均无预编译内核支持，必须用 nightly cu128。

---

## 1. 安装 Miniconda

```bash
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash Miniconda3-latest-Linux-x86_64.sh -b -p $HOME/miniconda3
~/miniconda3/bin/conda init bash
exec bash
```

## 2. 克隆项目

```bash
git clone <repo-url> transform_picture
cd transform_picture
```

## 3. 克隆 CUT 仓库

```bash
git clone https://github.com/taesungp/contrastive-unpaired-translation.git
```

## 4. 创建环境并安装依赖

```bash
conda create -n cut2 python=3.13 -y
conda activate cut2

# PyTorch nightly (唯一支持 sm_120 的版本)
pip install --pre torch torchvision --index-url https://download.pytorch.org/whl/nightly/cu128

# 其他依赖
pip install dominate opencv-python pillow numpy tqdm packaging
```

## 5. 修复 CUT 源码 Bug

`contrastive-unpaired-translation/models/cut_model.py` 第 22 行，将 choices 参数从字符串改为列表：

```python
# 修改前
parser.add_argument('--CUT_mode', type=str, default="CUT", choices='(CUT, cut, FastCUT, fastcut)')

# 修改后
parser.add_argument('--CUT_mode', type=str, default="CUT", choices=['CUT', 'cut', 'FastCUT', 'fastcut'])
```

## 6. 训练

每次新开终端先激活环境：

```bash
conda activate cut2
cd transform_picture
```

### Obj Model（预计 ~10h）

```bash
python contrastive-unpaired-translation/train.py \
    --dataroot output_plan_a/cut_dataset/obj \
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
    --preprocess none \
    --display_id -1
```

### Bg Model（预计 ~3.5h）

```bash
python contrastive-unpaired-translation/train.py \
    --dataroot output_plan_a/cut_dataset/bg \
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
    --preprocess none \
    --display_id -1
```

## 7. 监控训练

训练过程中 `checkpoints/<name>/web/` 会定期保存生成样本图：

```bash
ls -t checkpoints/sim2real_obj/web/images/ | head -20
```

## 8. 推理

```bash
python plan_a_inference.py \
    --obj-ckpt contrastive-unpaired-translation/checkpoints/sim2real_obj/latest_net_G.pth \
    --bg-ckpt contrastive-unpaired-translation/checkpoints/sim2real_bg/latest_net_G.pth \
    --gpu 0
```

## 9. 常见问题

| 问题 | 原因 | 解决 |
|------|------|------|
| `no kernel image is available` | PyTorch 不含 sm_120 内核 | 确认用 nightly cu128，不能用 stable |
| `--CUT_mode: invalid choice` | CUT 源码 bug | 按第 5 步修复 |
| OOM | 显存不足 | 降低 `--batch_size` 到 4 |
| 物体变形 | NCE loss 不够 | 提高 `--lambda_NCE` 到 3.0 |

## 附: 项目文件说明

| 文件/目录 | 用途 |
|-----------|------|
| `output_plan_a/cut_dataset/` | 预处理好的训练数据 (128x128 patches) |
| `plan_a_pipeline.py` | 数据预处理脚本 (分割 + patch提取 + 数据集生成) |
| `plan_a_inference.py` | 推理脚本 (加载模型 + 批量转换) |
| `plan_a_cut_training.md` | 方案详细文档 |
| `plan_d_cut.md` | CUT 原理速查 |
| `head_img_*/` | 原始图像 (gitignored, 9G, 仅本地) |
