#!/usr/bin/env python3
"""
方案 A 推理脚本: 加载训练好的 CUT 模型，批量转换仿真图到真实风格

使用方法:
  1. 先运行 plan_a_pipeline.py 完成分割+patch提取+数据集准备
  2. 按打印的命令训练 CUT 模型 (物体模型 + 背景模型)
  3. 运行本脚本做批量推理

推理流程:
  1. 分割 sim 图 → 物体 + 机械臂 mask
  2. 物体 patch → CUT obj model (白→红, 仿真纹理→真实纹理)
  3. 背景 → CUT bg model (桌面/墙壁风格迁移)
  4. 机械臂 → 原样保留 (不参与翻译)
  5. 合成: bg_translated + obj_translated + arm_original
"""

import numpy as np
import cv2
import os
import sys
import glob
import argparse
from tqdm import tqdm

# 添加 CUT 路径
CUT_PATH = "contrastive-unpaired-translation"
sys.path.insert(0, CUT_PATH)

import torch
from torchvision import transforms

# ============================================================
# 配置
# ============================================================
SIM_DIR = "head_img_sim/head_img_sim"
OUTPUT_DIR = "output_plan_a/final"
OBJ_PATCH_SIZE = 128

# 从 plan_a_pipeline 导入分割函数
from plan_a_pipeline import segment_sim, segment_arm

NUM_WORKERS = 8


# ============================================================
# CUT 模型加载
# ============================================================

def load_cut_generator(checkpoint_path, netG="resnet_9blocks", gpu_id=0):
    """加载 CUT 生成器权重"""
    from models.networks import define_G

    device = torch.device("cuda:%d" % gpu_id if torch.cuda.is_available() else "cpu")

    model = define_G(3, 3, netG, norm="instance", use_dropout=False,
                     init_type="normal", init_gain=0.02, gpu_ids=[gpu_id])
    state_dict = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model, device


def load_cut_models(obj_ckpt, bg_ckpt, gpu_id=0):
    """加载物体翻译模型和背景翻译模型"""
    print("加载 CUT 模型...")
    obj_model, device = load_cut_generator(obj_ckpt, "resnet_9blocks", gpu_id)
    print("  物体模型: %s" % obj_ckpt)

    bg_model = None
    if bg_ckpt and os.path.exists(bg_ckpt):
        bg_model, _ = load_cut_generator(bg_ckpt, "resnet_6blocks", gpu_id)
        print("  背景模型: %s" % bg_ckpt)
    else:
        print("  背景模型未加载 (将保留原始背景)")

    return obj_model, bg_model, device


# ============================================================
# Patch 翻译
# ============================================================

def translate_patch(model, patch_rgb, device, patch_size=128):
    """用 CUT 模型翻译一个 RGB patch"""
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])

    if patch_rgb.shape[0] != patch_size or patch_rgb.shape[1] != patch_size:
        patch_rgb = cv2.resize(patch_rgb, (patch_size, patch_size))

    tensor = transform(patch_rgb).unsqueeze(0).to(device)

    with torch.no_grad():
        fake = model(tensor)
        fake = fake.squeeze(0).cpu().numpy()
        fake = (fake * 0.5 + 0.5) * 255
        fake = np.clip(fake, 0, 255).transpose(1, 2, 0).astype(np.uint8)

    return fake


def translate_full_image(model, img_rgb, device):
    """用 CUT 模型翻译整张图 (分块 + 重叠混合)"""
    h, w = img_rgb.shape[:2]
    patch_size = 128

    pad_h = (patch_size - h % patch_size) % patch_size
    pad_w = (patch_size - w % patch_size) % patch_size
    padded = np.pad(img_rgb, ((0, pad_h), (0, pad_w), (0, 0)), mode='reflect')

    result = np.zeros_like(padded, dtype=np.float32)
    weight = np.zeros((padded.shape[0], padded.shape[1]), dtype=np.float32)

    stride = patch_size // 2

    for y in range(0, padded.shape[0] - patch_size + 1, stride):
        for x in range(0, padded.shape[1] - patch_size + 1, stride):
            patch = padded[y:y+patch_size, x:x+patch_size]
            translated = translate_patch(model, patch, device, patch_size)

            wy = np.hanning(patch_size).reshape(-1, 1)
            wx = np.hanning(patch_size).reshape(1, -1)
            w = wy @ wx

            result[y:y+patch_size, x:x+patch_size] += translated.astype(np.float32) * w[:, :, np.newaxis]
            weight[y:y+patch_size, x:x+patch_size] += w

    weight = np.maximum(weight, 1e-8)
    result = result / weight[:, :, np.newaxis]
    return np.clip(result, 0, 255).astype(np.uint8)[:h, :w]


# ============================================================
# LAB 全局颜色校正 (轻量，用于让 arm 色调匹配 bg)
# ============================================================

def lab_color_match(src_rgb, ref_rgb):
    """
    将 src_rgb 的 LAB 均值/标准差匹配到 ref_rgb。
    用于让机械臂的色调与翻译后背景协调，同时保持结构不变。
    """
    src_lab = cv2.cvtColor(src_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    ref_lab = cv2.cvtColor(ref_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)

    for c in range(3):
        s_mean, s_std = src_lab[:, :, c].mean(), src_lab[:, :, c].std()
        r_mean, r_std = ref_lab[:, :, c].mean(), ref_lab[:, :, c].std()
        if s_std < 1e-6:
            s_std = 1.0
        src_lab[:, :, c] = (src_lab[:, :, c] - s_mean) * (r_std / s_std) + r_mean

    src_lab = np.clip(src_lab, 0, 255).astype(np.uint8)
    return cv2.cvtColor(src_lab, cv2.COLOR_LAB2RGB)


# ============================================================
# 单张推理
# ============================================================

def process_single_image(sim_path, obj_model, bg_model, device, output_dir):
    """
    处理单张仿真图:
      1. 分割 → obj + arm
      2. obj patch 翻译
      3. bg 翻译 (整图)
      4. arm 原样保留 (色调匹配 bg 后)
      5. 合成
    """
    sim_npy = np.load(sim_path)
    sim_rgb = np.transpose(sim_npy, (1, 2, 0)).astype(np.uint8)
    h, w = sim_rgb.shape[:2]

    # ---- 1. 分割 ----
    obj_mask, bboxes = segment_sim(sim_rgb)
    arm_mask = segment_arm(sim_rgb)
    # arm 不覆盖 obj
    arm_only = arm_mask & ~obj_mask

    # ---- 2. 翻译背景 ----
    if bg_model is not None:
        bg_translated = translate_full_image(bg_model, sim_rgb, device)
    else:
        bg_translated = sim_rgb.copy()

    # ---- 3. 翻译物体 patches ----
    obj_translated_full = np.zeros_like(sim_rgb)

    for y1, x1, y2, x2 in bboxes:
        obj_crop = sim_rgb[y1:y2, x1:x2]
        if obj_crop.size == 0:
            continue

        # CUT 翻译
        translated = translate_patch(obj_model, obj_crop, device, OBJ_PATCH_SIZE)
        obj_full_size = cv2.resize(translated, (x2 - x1, y2 - y1))

        # 边缘羽化 mask
        ph, pw = y2 - y1, x2 - x1
        feather = max(2, min(ph, pw) // 12)
        alpha = np.ones((ph, pw), dtype=np.float32)
        if feather > 1:
            lin_h = np.linspace(0, 1, feather)
            lin_w = np.linspace(0, 1, feather)
            alpha[:feather, :] *= lin_h[:, np.newaxis]
            alpha[-feather:, :] *= lin_h[::-1, np.newaxis]
            alpha[:, :feather] *= lin_w[np.newaxis, :]
            alpha[:, -feather:] *= lin_w[::-1, np.newaxis]

        for c in range(3):
            obj_translated_full[y1:y2, x1:x2, c] = (
                obj_translated_full[y1:y2, x1:x2, c] * (1 - alpha) +
                obj_full_size[:, :, c].astype(np.float32) * alpha
            )

    # ---- 4. 机械臂: 原样保留，色调匹配 bg ----
    arm_original = sim_rgb.copy()
    arm_color_matched = lab_color_match(arm_original, bg_translated)

    # 只在 arm 区域使用色调匹配后的像素
    arm_result = sim_rgb.copy()
    arm_result[arm_only] = arm_color_matched[arm_only]

    # ---- 5. 合成 ----
    # 底层: 翻译后的背景
    result = bg_translated.astype(np.float32).copy()
    # 中层: 机械臂 (原样 + 色调匹配)
    alpha_arm = np.zeros((h, w), dtype=np.float32)
    alpha_arm[arm_only] = 1.0
    # arm 边缘高斯模糊，让过渡自然
    alpha_arm = cv2.GaussianBlur(alpha_arm, (7, 7), 3)
    alpha_arm = alpha_arm[:, :, np.newaxis]
    result = result * (1 - alpha_arm) + arm_result.astype(np.float32) * alpha_arm
    # 顶层: 翻译后的物体
    result[obj_mask] = obj_translated_full[obj_mask]

    result = np.clip(result, 0, 255).astype(np.uint8)

    # ---- 保存 ----
    fname = os.path.splitext(os.path.basename(sim_path))[0] + ".npy"
    out_path = os.path.join(output_dir, fname)
    result_chw = np.transpose(result, (2, 0, 1)).astype(np.float32)
    np.save(out_path, result_chw)

    # 同时保存 PNG 预览
    png_path = os.path.join(output_dir, fname.replace(".npy", ".png"))
    cv2.imwrite(png_path, cv2.cvtColor(result, cv2.COLOR_RGB2BGR))

    return out_path


# ============================================================
# 主流程
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="方案 A 推理: Patch级CUT sim2real 转换")
    parser.add_argument("--obj-ckpt", type=str, required=True,
                        help="物体 CUT 模型 checkpoint (latest_net_G.pth)")
    parser.add_argument("--bg-ckpt", type=str, default=None,
                        help="背景 CUT 模型 checkpoint (可选, 不传则保留原始背景)")
    parser.add_argument("--gpu", type=int, default=0, help="GPU ID")
    parser.add_argument("--dry-run", type=int, default=0, help="只处理前 N 张")
    parser.add_argument("--no-arm-preserve", action="store_true",
                        help="不做机械臂保留 (fallback 模式, 全图翻译)")
    args = parser.parse_args()

    # 加载模型
    obj_model, bg_model, device = load_cut_models(args.obj_ckpt, args.bg_ckpt, args.gpu)

    # 加载文件列表
    sim_files = sorted(glob.glob(os.path.join(SIM_DIR, "*.npy")))
    if args.dry_run > 0:
        sim_files = sim_files[:args.dry_run]
    print("待处理: %d 张仿真图" % len(sim_files))

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    if args.no_arm_preserve:
        print("模式: 全图翻译 (无 arm 保留)")
        for fpath in tqdm(sim_files, desc="整图翻译"):
            sim_npy = np.load(fpath)
            sim_rgb = np.transpose(sim_npy, (1, 2, 0)).astype(np.uint8)
            result = translate_full_image(obj_model, sim_rgb, device)
            fname = os.path.splitext(os.path.basename(fpath))[0] + ".npy"
            np.save(os.path.join(OUTPUT_DIR, fname),
                    np.transpose(result, (2, 0, 1)).astype(np.float32))
    else:
        print("模式: 分割 + obj翻译 + bg翻译 + arm保留")
        for fpath in tqdm(sim_files, desc="推理"):
            try:
                process_single_image(fpath, obj_model, bg_model, device, OUTPUT_DIR)
            except Exception as e:
                print("失败: %s - %s" % (fpath, e))
                import traceback
                traceback.print_exc()

    print("\n完成! 输出: %s/" % OUTPUT_DIR)


if __name__ == "__main__":
    main()
