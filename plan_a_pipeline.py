#!/usr/bin/env python3
"""
方案 A: 两阶段 Pipeline — 分割 + Patch 级 CUT 风格迁移

核心思路:
  Sim 物体(白色,中间) vs Real 物体(红色,右上) — 位置分布不同
  如果把整图喂给 GAN，判别器会学到位置偏置（"红色在右上=真"）

  解法: 先把物体分割出来，裁剪成 patch，再训练 CUT
  → 判别器只看到 patch 内的纹理/颜色，看不到位置信息

场景理解:
  - 物体: 桌面上被夹爪抓取的白色(Sim)/红色(Real)目标
  - 桌面/墙壁: 需要风格迁移的背景
  - 机械臂/夹爪: 不需要翻译，mask 掉不参与训练，推理时保持原样

Pipeline:
  1. 分割: Sim(Canny边缘) / Real(HSV红色) → 物体 mask
           Sim/Real(暗色区域) → 机械臂 mask
  2. 提取: 物体 patches + 背景 patches (排除机械臂区域)
  3. 训练: CUT(sim_obj_patches → real_obj_patches) 物体风格迁移
          CUT(sim_bg_patches → real_bg_patches) 背景风格迁移
  4. 推理: 物体patch翻译 + 背景翻译 + 机械臂原样保留 → 合成

依赖: pip install opencv-python numpy tqdm
CUT 仓库: git clone https://github.com/taesungp/contrastive-unpaired-translation.git
"""

import numpy as np
import cv2
import os
import glob
import argparse
import random
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed


# ============================================================
# 配置
# ============================================================
SIM_DIR = "head_img_sim/head_img_sim"
REAL_DIR = "head_img_real/head_img_real"

# 输出目录
SEG_OUT_DIR = "output_plan_a/segmentation"       # 分割可视化
PATCH_DIR = "output_plan_a/patches"              # 提取的 patches
CUT_DATA_DIR = "output_plan_a/cut_dataset"       # CUT 训练数据集
FINAL_OUT_DIR = "output_plan_a/final"            # 最终输出

# 分割参数
SIM_OBJ_THRESH = 200      # Sim: 亮度 > 此值为物体 (白色)
REAL_RED_THRESH = 15      # Real: R-G > 此值 且 R-B > 此值 为红色物体
REAL_RED_MIN_R = 80       # Real: R 通道最小值

# Patch 参数
OBJ_PATCH_SIZE = 128      # 物体 patch 统一缩放到此尺寸
BG_PATCH_SIZE = 96        # 背景 patch 尺寸 (比 obj 小, 更容易找到纯 bg 区域)
BG_PURITY_MIN = 0.85      # bg patch 内排除区域占比必须 < 15%
PATCH_PAD_RATIO = 0.25    # patch 在 bbox 外额外扩展 25%

# CUT 训练参数
CUT_BATCH_SIZE = 16
CUT_N_EPOCHS = 200
CUT_N_EPOCHS_DECAY = 200
CUT_LR = 0.0002
CUT_NETG = "resnet_9blocks"
CUT_LOAD_SIZE = 128
CUT_CROP_SIZE = 128

NUM_WORKERS = 8


# ============================================================
# 阶段 1: 分割
# ============================================================

def segment_sim(img_rgb, obj_thresh=SIM_OBJ_THRESH):
    """
    分割仿真图中的白色物体。

    场景结构 (240x320):
      - rows 0-45:   深色墙壁 (亮度 ~74)
      - rows 45-200: 亮色桌面 (亮度 ~250-255)
      - rows 180-240: 黑色机械臂 (亮度 ~70-200, 有金属高光)
      - 目标物体: 在桌面上 (row ~100-180), 比桌面稍暗 (RGB ~200-230)

    策略:
      1. Canny(3,8) 低阈值边缘检测 (敏感度够高, 能检测低对比度物体)
      2. 轮廓过滤: 排除机械臂区域的轮廓 (基于位置 + 外围亮度)

    返回: mask (H, W) bool, bboxes [(y1,x1,y2,x2), ...]
    """
    h, w = img_rgb.shape[:2]
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)

    # 1. 低阈值 Canny 边缘检测
    edges = cv2.Canny(gray, 3, 8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

    # 2. 找轮廓
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    mask = np.zeros((h, w), dtype=bool)
    candidate_bboxes = []

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 100 or area > 50000:
            continue

        x, y, cw, ch = cv2.boundingRect(cnt)
        cy, cx = y + ch // 2, x + cw // 2

        # 轮廓内部平均亮度
        cnt_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.drawContours(cnt_mask, [cnt], -1, 255, -1)
        inside_brightness = gray[cnt_mask > 0].mean()

        # 轮廓外围一圈的亮度 (判断在桌面上还是机械臂上)
        border_pixels = []
        y1b, y2b = max(0, y - 3), min(h, y + ch + 3)
        x1b, x2b = max(0, x - 3), min(w, x + cw + 3)
        if x1b < x2b:
            if y1b >= 0:
                border_pixels.append(gray[y1b:min(y1b+3, h), x1b:x2b])
            if y2b <= h:
                border_pixels.append(gray[max(0, y2b-3):y2b, x1b:x2b])
        if y1b < y2b:
            if x1b >= 0:
                border_pixels.append(gray[y1b:y2b, x1b:min(x1b+3, w)])
            if x2b <= w:
                border_pixels.append(gray[y1b:y2b, max(0, x2b-3):x2b])

        surround_brightness = np.concatenate([bp.flatten() for bp in border_pixels]).mean() if border_pixels else 0

        # === 过滤规则 ===

        # 规则A: 排除墙壁区域 (顶部 dark region)
        if cy < 50:
            continue

        # 规则B: 排除机械臂区域
        # 机械臂在 image 下方 (row > 180), 且周围或内部较暗
        is_arm_zone = cy > h * 0.75  # row > 180
        is_dark_context = (surround_brightness < 160 or inside_brightness < 140)
        if is_arm_zone and is_dark_context:
            continue

        # 规则C: 排除极暗的内部 (机械臂部件, 非物体)
        if inside_brightness < 100:
            continue

        # 规则D: 排除桌子边缘杂散 (太靠边)
        if cx < 20 or cx > w - 20:
            continue
        if y + ch > h * 0.92:  # 极下方
            continue

        candidate_bboxes.append({
            'y1': y, 'x1': x, 'y2': y + ch, 'x2': x + cw,
            'cy': cy, 'cx': cx,
            'inside': inside_brightness,
            'surround': surround_brightness,
            'area': area,
            'mask': cnt_mask
        })

    # 3. 从候选中选择最佳物体 (在桌面中央, 亮度适中, 面积最大)
    # 优先选择: 周围亮 + 内部偏亮 + 面积大
    if candidate_bboxes:
        def score(c):
            # 高分: 在桌面中央区域, 周围亮, 内部亮, 面积适中
            pos_score = 1.0 - abs(c['cy'] - h*0.62) / (h*0.3)  # 靠近 row ~150
            pos_score += 1.0 - abs(c['cx'] - w*0.42) / (w*0.3)  # 靠近 col ~130
            surround_score = min(1.0, c['surround'] / 200.0)
            inside_score = min(1.0, c['inside'] / 180.0)
            area_score = min(1.0, c['area'] / 500.0)
            # 机械臂高光惩罚 (内部很亮但周围很暗)
            arm_penalty = 1.0 if (c['inside'] > 200 and c['surround'] < 150) else 0.0
            return pos_score + surround_score + inside_score + area_score - arm_penalty * 10

        candidate_bboxes.sort(key=score, reverse=True)

        # 取 top-1 (物体只有一个)
        best = candidate_bboxes[0]
        y1, x1, y2, x2 = best['y1'], best['x1'], best['y2'], best['x2']
        pad_x = max(int((x2 - x1) * PATCH_PAD_RATIO), 8)
        pad_y = max(int((y2 - y1) * PATCH_PAD_RATIO), 8)
        y1 = max(0, y1 - pad_y)
        y2 = min(h, y2 + pad_y)
        x1 = max(0, x1 - pad_x)
        x2 = min(w, x2 + pad_x)
        bboxes = [(y1, x1, y2, x2)]
        mask[y1:y2, x1:x2] = True
    else:
        bboxes = []

    # 4. Fallback: 没找到物体时, 用桌面中央默认区域
    if len(bboxes) == 0:
        cy, cx = h // 2 + 35, w // 2 - 30
        dh, dw = 60, 50
        y1, y2 = max(0, cy - dh//2), min(h, cy + dh//2)
        x1, x2 = max(0, cx - dw//2), min(w, cx + dw//2)
        bboxes.append((y1, x1, y2, x2))
        mask[y1:y2, x1:x2] = True

    return mask, bboxes


def segment_real(img_rgb, red_thresh=REAL_RED_THRESH, min_r=REAL_RED_MIN_R):
    """
    分割真实图中的红色物体。

    策略: HSV 颜色空间红色阈值。真实图中物体是红色。

    返回: mask (H, W) bool, bboxes [(y1,x1,y2,x2), ...]
    """
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    r, g, b = img_rgb[:, :, 0], img_rgb[:, :, 1], img_rgb[:, :, 2]

    # 红色在 HSV 中跨越 0 度，需要两个范围
    # 低红色范围 (0-10)
    lower_red1 = np.array([0, 30, 30])
    upper_red1 = np.array([10, 255, 255])
    # 高红色范围 (170-180)
    lower_red2 = np.array([170, 30, 30])
    upper_red2 = np.array([180, 255, 255])

    mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
    mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
    red_hsv_mask = (mask1 | mask2) > 0

    # 同时用 RGB 差值辅助 (R 明显高于 G 和 B)
    rgb_red_mask = (r.astype(np.int16) - g.astype(np.int16) > red_thresh) & \
                   (r.astype(np.int16) - b.astype(np.int16) > red_thresh) & \
                   (r > min_r)

    # 合并两个 mask (HSV 或 RGB 任一判定为红)
    combined = red_hsv_mask | rgb_red_mask

    # 形态学清理
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    combined = combined.astype(np.uint8) * 255
    combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel)

    # 找轮廓
    contours, _ = cv2.findContours(combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    mask = np.zeros(img_rgb.shape[:2], dtype=bool)
    bboxes = []

    for cnt in contours:
        area = cv2.contourArea(cnt)
        # 真实物体有一定大小 (过滤 < 100px 的噪点)
        if area < 100:
            continue
        x, y, cw, ch = cv2.boundingRect(cnt)
        # 过滤太扁/太窄的 (可能是边缘噪点，非物体)
        if cw < 10 or ch < 10:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        # 给极小物体留足够的 padding
        pad_x = max(int(w * PATCH_PAD_RATIO), 10)
        pad_y = max(int(h * PATCH_PAD_RATIO), 10)
        y1 = max(0, y - pad_y)
        y2 = min(img_rgb.shape[0], y + h + pad_y)
        x1 = max(0, x - pad_x)
        x2 = min(img_rgb.shape[1], x + w + pad_x)
        bboxes.append((y1, x1, y2, x2))
        mask[y:y+h, x:x+w] = True

    return mask, bboxes


def segment_arm(img_rgb):
    """
    分割机械臂/夹爪区域 (Sim 和 Real 通用)。

    机械臂特征: 深色, 位于图像下半部。
    使用自适应阈值 (底部 2/3 区域的 10th 百分位), clamp [65, 100]:
      - Sim: 整体偏亮, p10~176, 阈值 clamp 到 100
      - Real: 整体偏暗, p10~92, 自动降低阈值
    顶部 h/3 行置零, 避免 Sim 墙壁和 Real 顶部暗角被误检为机械臂。

    返回: arm_mask (H, W) bool
    """
    h, w = img_rgb.shape[:2]
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)

    # 自适应阈值: 底部 2/3 区域的 10th 百分位
    bottom_region = gray[h // 3:, :]
    p10 = np.percentile(bottom_region, 10)
    arm_threshold = max(65, min(100, int(p10)))

    _, dark_mask = cv2.threshold(gray, arm_threshold, 255, cv2.THRESH_BINARY_INV)

    # 顶部 h/3 排除 (Sim 墙壁 / Real 顶部暗角)
    dark_mask[:h // 3, :] = 0

    # 形态学膨胀 + 闭合，连接夹爪的分离部件
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    dark_mask = cv2.morphologyEx(dark_mask, cv2.MORPH_CLOSE, kernel)
    dark_mask = cv2.morphologyEx(dark_mask, cv2.MORPH_DILATE, kernel, iterations=2)

    return dark_mask > 0


def visualize_segmentation_full(img_rgb, obj_mask, arm_mask, obj_bboxes, out_path):
    """保存完整分割可视化 (物体=绿, 机械臂=蓝, bbox=红)"""
    vis = img_rgb.copy()
    overlay = np.zeros_like(vis)
    overlay[obj_mask] = [0, 255, 0]    # 绿色 = 物体
    overlay[arm_mask] = [255, 0, 0]    # 蓝色 = 机械臂
    vis = cv2.addWeighted(vis, 0.6, overlay, 0.4, 0)
    for y1, x1, y2, x2 in obj_bboxes:
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255), 1)  # 红框
    vis_bgr = cv2.cvtColor(vis, cv2.COLOR_RGB2BGR)
    cv2.imwrite(out_path, vis_bgr)


# ============================================================
# 阶段 2: Patch 提取
# ============================================================

def extract_patches_from_image(img_rgb, bboxes, arm_mask=None, patch_size=OBJ_PATCH_SIZE):
    """
    从一张图中提取物体 patches 和背景 patches (排除物体和机械臂区域)。

    参数:
        img_rgb: (H, W, 3) uint8
        bboxes: [(y1,x1,y2,x2), ...] 物体 bbox
        arm_mask: (H, W) bool 机械臂/夹爪 mask (排除)
        patch_size: 输出 patch 尺寸

    返回:
        obj_patches: [patch_rgb, ...]
        bg_patches: [patch_rgb, ...]
    """
    h, w = img_rgb.shape[:2]
    obj_patches = []
    bg_patches = []

    # 合并排除 mask: 物体 + 机械臂 (arm 不覆盖 obj)
    exclude_mask = np.zeros((h, w), dtype=bool)
    if bboxes:
        for y1, x1, y2, x2 in bboxes:
            exclude_mask[y1:y2, x1:x2] = True
    if arm_mask is not None:
        # 机械臂区域排除物体区域 (避免膨胀后的 arm mask 侵蚀 obj)
        arm_only = arm_mask & ~exclude_mask
        exclude_mask |= arm_only

    # 排除顶部 h/3 行 (Sim 墙壁 / Real 顶部暗角, 非桌面背景)
    exclude_mask[:h // 3, :] = True

    if bboxes:
        # 物体 patches
        for y1, x1, y2, x2 in bboxes:
            crop = img_rgb[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            crop_resized = cv2.resize(crop, (patch_size, patch_size), interpolation=cv2.INTER_LINEAR)
            obj_patches.append(crop_resized)

    # 背景 patches: 在非排除区域随机裁剪
    bg_mask = ~exclude_mask
    bg_rows, bg_cols = np.where(bg_mask)
    min_bg_size = patch_size // 2

    # 背景 patches: 用小窗口采样 (更容易找到纯 bg 区域), 然后 resize 到 patch_size
    bg_sample_size = BG_PATCH_SIZE
    bg_min_size = bg_sample_size // 2

    if len(bg_rows) > 0:
        n_attempts = 0
        while len(bg_patches) < max(3, len(bboxes)) and n_attempts < 200:
            idx = random.randint(0, len(bg_rows) - 1)
            cy, cx = bg_rows[idx], bg_cols[idx]
            y1 = max(0, cy - bg_sample_size // 2)
            y2 = min(h, y1 + bg_sample_size)
            x1 = max(0, cx - bg_sample_size // 2)
            x2 = min(w, x1 + bg_sample_size)
            crop_h, crop_w = y2 - y1, x2 - x1
            if crop_h < bg_min_size or crop_w < bg_min_size:
                n_attempts += 1
                continue
            # 纯度检查: bg patch 内 exclude_mask 占比必须 < 10%
            crop_exclude = exclude_mask[y1:y2, x1:x2]
            if crop_exclude.mean() > (1.0 - BG_PURITY_MIN):
                n_attempts += 1
                continue
            crop = img_rgb[y1:y2, x1:x2]
            crop_resized = cv2.resize(crop, (patch_size, patch_size))
            bg_patches.append(crop_resized)
            n_attempts += 1

    if len(bg_patches) == 0:
        # fallback: 整图随机裁剪
        for _ in range(3):
            y1 = random.randint(0, max(1, h - patch_size))
            x1 = random.randint(0, max(1, w - patch_size))
            y2 = min(h, y1 + patch_size)
            x2 = min(w, x1 + patch_size)
            if y2 - y1 >= min_bg_size and x2 - x1 >= min_bg_size:
                crop = cv2.resize(img_rgb[y1:y2, x1:x2], (patch_size, patch_size))
                bg_patches.append(crop)

    return obj_patches, bg_patches


# ============================================================
# 阶段 2.5: CUT 数据集准备
# ============================================================

def prepare_cut_dataset(all_sim_obj_patches, all_real_obj_patches,
                         all_sim_bg_patches, all_real_bg_patches):
    """
    组织成 CUT 格式的目录结构:

    cut_dataset/
    ├── obj/
    │   ├── trainA/    # sim 物体 patches
    │   ├── trainB/    # real 物体 patches
    │   ├── testA/
    │   └── testB/
    └── bg/
        ├── trainA/    # sim 背景 patches
        ├── trainB/    # real 背景 patches
        ├── testA/
        └── testB/
    """
    def write_split(patches, train_dir, test_dir, split=0.9):
        os.makedirs(train_dir, exist_ok=True)
        os.makedirs(test_dir, exist_ok=True)
        n_train = int(len(patches) * split)
        for i, patch in enumerate(patches):
            subdir = train_dir if i < n_train else test_dir
            fname = "%05d.png" % i
            # CUT 要求 0-255 uint8 RGB PNG
            patch_uint8 = np.clip(patch, 0, 255).astype(np.uint8)
            cv2.imwrite(os.path.join(subdir, fname), cv2.cvtColor(patch_uint8, cv2.COLOR_RGB2BGR))
        return n_train, len(patches) - n_train

    # 物体 patches
    obj_base = os.path.join(CUT_DATA_DIR, "obj")
    for d in ["trainA", "trainB", "testA", "testB"]:
        os.makedirs(os.path.join(obj_base, d), exist_ok=True)

    nt_obj_a, nv_obj_a = write_split(all_sim_obj_patches,
                                      os.path.join(obj_base, "trainA"),
                                      os.path.join(obj_base, "testA"))
    nt_obj_b, nv_obj_b = write_split(all_real_obj_patches,
                                      os.path.join(obj_base, "trainB"),
                                      os.path.join(obj_base, "testB"))

    print(f"物体 patches: trainA={nt_obj_a} testA={nv_obj_a}  trainB={nt_obj_b} testB={nv_obj_b}")

    # 背景 patches
    bg_base = os.path.join(CUT_DATA_DIR, "bg")
    for d in ["trainA", "trainB", "testA", "testB"]:
        os.makedirs(os.path.join(bg_base, d), exist_ok=True)

    nt_bg_a, nv_bg_a = write_split(all_sim_bg_patches,
                                    os.path.join(bg_base, "trainA"),
                                    os.path.join(bg_base, "testA"))
    nt_bg_b, nv_bg_b = write_split(all_real_bg_patches,
                                    os.path.join(bg_base, "trainB"),
                                    os.path.join(bg_base, "testB"))

    print(f"背景 patches: trainA={nt_bg_a} testA={nv_bg_a}  trainB={nt_bg_b} testB={nv_bg_b}")


# ============================================================
# 阶段 3: CUT 训练 (生成训练命令)
# ============================================================

def print_cut_train_commands(cut_repo_path="contrastive-unpaired-translation"):
    """打印 CUT 训练命令，用户手动运行"""
    obj_dataroot = os.path.abspath(os.path.join(CUT_DATA_DIR, "obj"))
    bg_dataroot = os.path.abspath(os.path.join(CUT_DATA_DIR, "bg"))

    print("=" * 70)
    print("CUT 训练命令 (在 contrastive-unpaired-translation 目录下运行)")
    print("=" * 70)

    print("""
# ===== 1. 训练物体翻译模型 (白→红, 仿真纹理→真实纹理) =====
python train.py \\
    --dataroot %s \\
    --name sim2real_obj \\
    --CUT_mode CUT \\
    --batch_size %d \\
    --gpu_ids 0 \\
    --load_size %d \\
    --crop_size %d \\
    --input_nc 3 \\
    --output_nc 3 \\
    --n_epochs %d \\
    --n_epochs_decay %d \\
    --lr %g \\
    --netG %s \\
    --netD basic \\
    --lambda_NCE 2.0 \\
    --lambda_GAN 0.5 \\
    --no_flip \\
    --preprocess none
""" % (obj_dataroot, CUT_BATCH_SIZE, CUT_LOAD_SIZE, CUT_CROP_SIZE,
       CUT_N_EPOCHS, CUT_N_EPOCHS_DECAY, CUT_LR, CUT_NETG))

    print("""
# ===== 2. 训练背景翻译模型 =====
python train.py \\
    --dataroot %s \\
    --name sim2real_bg \\
    --CUT_mode FastCUT \\
    --batch_size %d \\
    --gpu_ids 0 \\
    --load_size %d \\
    --crop_size %d \\
    --input_nc 3 \\
    --output_nc 3 \\
    --n_epochs 100 \\
    --n_epochs_decay 100 \\
    --lr %g \\
    --netG resnet_6blocks \\
    --netD basic \\
    --lambda_NCE 1.0 \\
    --lambda_GAN 1.0 \\
    --no_flip \\
    --preprocess none
""" % (bg_dataroot, CUT_BATCH_SIZE, CUT_LOAD_SIZE, CUT_CROP_SIZE, CUT_LR))

    print("=" * 70)
    print("注意:")
    print("  1. 物体模型用 CUT (lambda_NCE=2, lambda_GAN=0.5) — 结构保持优先")
    print("  2. 背景模型用 FastCUT — 背景纹理变化不需要太精确的结构对应")
    print("  3. --preprocess none 因为我们已手动 resize 到 %dx%d" % (CUT_LOAD_SIZE, CUT_CROP_SIZE))
    print("=" * 70)


# ============================================================
# 阶段 4: 推理 (完整 pipeline)
# ============================================================

def inference_pipeline(sim_rgb, obj_model, bg_model, device='cuda'):
    """
    完整的推理 pipeline:
    1. 分割 sim 图 → 物体 + 机械臂 mask
    2. 物体 patch → obj_model 翻译 (白→红, 仿真纹理→真实纹理)
    3. 背景 → bg_model 翻译 (桌面/墙壁风格迁移)
    4. 机械臂区域保持原样
    5. 合成: 翻译后背景 + 翻译后物体 + 原始机械臂
    """
    h, w = sim_rgb.shape[:2]

    # 1. 分割
    obj_mask, obj_bboxes = segment_sim(sim_rgb)
    arm_mask = segment_arm(sim_rgb)

    # 2-4 实际推理在 plan_a_inference.py 中实现
    #    此处为接口说明

    return None  # placeholder


# ============================================================
# 主流程: 分割 + 提取 patches
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="方案 A: 分割 + Patch级CUT")
    parser.add_argument("--dry-run", type=int, default=0, help="只处理前 N 张")
    parser.add_argument("--skip-seg", action="store_true", help="跳过分割，直接提取 patches")
    parser.add_argument("--seg-only", action="store_true", help="只做分割可视化，不提取 patches")
    parser.add_argument("--workers", type=int, default=NUM_WORKERS)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    # ---- 阶段 1: 分割 ----
    print("=" * 70)
    print("阶段 1: 分割 (物体 + 机械臂)")
    print("=" * 70)

    sim_files = sorted(glob.glob(os.path.join(SIM_DIR, "*.npy")))
    real_files = sorted(glob.glob(os.path.join(REAL_DIR, "*.npy")))

    if args.dry_run > 0:
        sim_files = sim_files[:args.dry_run]
        real_files = real_files[:args.dry_run]

    print("Sim: %d 张, Real: %d 张" % (len(sim_files), len(real_files)))

    os.makedirs(os.path.join(SEG_OUT_DIR, "sim"), exist_ok=True)
    os.makedirs(os.path.join(SEG_OUT_DIR, "real"), exist_ok=True)

    # 处理 sim
    print("\n--- 分割 Sim 图像 (物体 + 夹爪) ---")
    all_sim_bboxes = {}
    all_sim_arm_masks = {}
    sim_obj_failed = 0
    for fpath in tqdm(sim_files, desc="Sim 分割"):
        img = np.load(fpath)
        img_rgb = np.transpose(img, (1, 2, 0)).astype(np.uint8)

        # 物体分割
        obj_mask, bboxes = segment_sim(img_rgb)
        # 机械臂/夹爪分割
        arm_mask = segment_arm(img_rgb)

        if len(bboxes) == 0:
            sim_obj_failed += 1
            h, w = img_rgb.shape[:2]
            cy, cx = h // 2 + 35, w // 2 - 30
            dh, dw = 60, 50
            bboxes = [(cy - dh//2, cx - dw//2, cy + dh//2, cx + dw//2)]

        fname = os.path.basename(fpath)
        all_sim_bboxes[fname] = bboxes
        all_sim_arm_masks[fname] = arm_mask

        # 保存分割可视化
        if args.dry_run > 0:
            out = os.path.join(SEG_OUT_DIR, "sim", fname.replace(".npy", ".png"))
            visualize_segmentation_full(img_rgb, obj_mask, arm_mask, bboxes, out)

    print("Sim 分割完成. 物体未检出: %d/%d" % (sim_obj_failed, len(sim_files)))

    # 处理 real
    print("\n--- 分割 Real 图像 (物体 + 机械臂) ---")
    all_real_bboxes = {}
    all_real_arm_masks = {}
    real_obj_failed = 0
    for fpath in tqdm(real_files, desc="Real 分割"):
        img = np.load(fpath)
        img_rgb = np.transpose(img, (1, 2, 0)).astype(np.uint8)

        # 物体分割
        obj_mask, bboxes = segment_real(img_rgb)
        # 机械臂分割
        arm_mask = segment_arm(img_rgb)

        if len(bboxes) == 0:
            real_obj_failed += 1

        fname = os.path.basename(fpath)
        all_real_bboxes[fname] = bboxes
        all_real_arm_masks[fname] = arm_mask

        if args.dry_run > 0:
            out = os.path.join(SEG_OUT_DIR, "real", fname.replace(".npy", ".png"))
            visualize_segmentation_full(img_rgb, obj_mask, arm_mask, bboxes, out)

    print("Real 分割完成. 物体未检出: %d/%d" % (real_obj_failed, len(real_files)))

    if args.seg_only:
        print("\n分割可视化已保存到 %s/" % SEG_OUT_DIR)
        return

    # ---- 阶段 2: 提取 patches ----
    print("\n" + "=" * 70)
    print("阶段 2: 提取 Patches (背景排除机械臂区域)")
    print("=" * 70)

    all_sim_obj_patches = []
    all_real_obj_patches = []
    all_sim_bg_patches = []
    all_real_bg_patches = []

    # Sim patches
    print("\n--- 提取 Sim patches ---")
    for fpath in tqdm(sim_files, desc="Sim patches"):
        img = np.load(fpath)
        img_rgb = np.transpose(img, (1, 2, 0)).astype(np.uint8)
        fname = os.path.basename(fpath)
        bboxes = all_sim_bboxes.get(fname, [])
        arm_mask = all_sim_arm_masks.get(fname, None)
        objs, bgs = extract_patches_from_image(img_rgb, bboxes, arm_mask, OBJ_PATCH_SIZE)
        all_sim_obj_patches.extend(objs)
        all_sim_bg_patches.extend(bgs)

    print("Sim: %d object patches, %d background patches (arm excluded)" %
          (len(all_sim_obj_patches), len(all_sim_bg_patches)))

    # Real patches
    print("\n--- 提取 Real patches ---")
    for fpath in tqdm(real_files, desc="Real patches"):
        img = np.load(fpath)
        img_rgb = np.transpose(img, (1, 2, 0)).astype(np.uint8)
        fname = os.path.basename(fpath)
        bboxes = all_real_bboxes.get(fname, [])
        arm_mask = all_real_arm_masks.get(fname, None)
        objs, bgs = extract_patches_from_image(img_rgb, bboxes, arm_mask, OBJ_PATCH_SIZE)
        all_real_obj_patches.extend(objs)
        all_real_bg_patches.extend(bgs)

    print("Real: %d object patches, %d background patches (arm excluded)" %
          (len(all_real_obj_patches), len(all_real_bg_patches)))

    # 保存 patches 预览
    os.makedirs(PATCH_DIR, exist_ok=True)
    for i, p in enumerate(all_sim_obj_patches[:10]):
        cv2.imwrite(os.path.join(PATCH_DIR, "sim_obj_%03d.png" % i),
                    cv2.cvtColor(p.astype(np.uint8), cv2.COLOR_RGB2BGR))
    for i, p in enumerate(all_real_obj_patches[:10]):
        cv2.imwrite(os.path.join(PATCH_DIR, "real_obj_%03d.png" % i),
                    cv2.cvtColor(p.astype(np.uint8), cv2.COLOR_RGB2BGR))
    for i, p in enumerate(all_sim_bg_patches[:10]):
        cv2.imwrite(os.path.join(PATCH_DIR, "sim_bg_%03d.png" % i),
                    cv2.cvtColor(p.astype(np.uint8), cv2.COLOR_RGB2BGR))
    print("\nPatch 预览已保存到 %s/" % PATCH_DIR)

    # ---- 阶段 2.5: 准备 CUT 数据集 ----
    print("\n" + "=" * 70)
    print("阶段 2.5: 准备 CUT 数据集")
    print("=" * 70)

    if len(all_sim_obj_patches) > 0 and len(all_real_obj_patches) > 0:
        prepare_cut_dataset(all_sim_obj_patches, all_real_obj_patches,
                           all_sim_bg_patches, all_real_bg_patches)
        print()
        print_cut_train_commands()
    else:
        print("警告: patches 数量不足")
        print("  sim obj: %d, real obj: %d" % (len(all_sim_obj_patches), len(all_real_obj_patches)))

    print("\n完成!")


if __name__ == "__main__":
    main()
