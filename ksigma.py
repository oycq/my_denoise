import os
import json
import numpy as np
import torch
import cv2
from torch.utils.data import Dataset
import sys
import glob
import rawpy
import concurrent.futures

# ==========================================
# [MACRO] CONFIGURATION MACROS
# ==========================================
# 图像相关
RAW_HEIGHT = 3000
RAW_WIDTH = 4000
CROP_SIZE = 512           # 随机裁剪大小

# 归一化参数
INP_SCALE = 2000.0       # 输入归一化除数

# 噪声模型路径
NOISE_MODEL_PATH = 'noise_model.json'

# 数据增强参数 (Augmentation)
AUG_BRIGHTNESS_MIN = 0.5  # 随机亮度下限
AUG_BRIGHTNESS_MAX = 2  # 随机亮度上限
AUG_GAIN_MIN = 1.0        # 随机 Gain 下限
AUG_GAIN_MAX = 16.0        # 随机 Gain 上限

# ==========================================
# Part 1: k-Sigma Math & Helpers
# ==========================================
_NOISE_MODEL = None
def _load_noise_model_once():
    global _NOISE_MODEL
    if _NOISE_MODEL is None:
        if not os.path.exists(NOISE_MODEL_PATH):
            print("未找到噪模文件")
            sys.exit(0)
        with open(NOISE_MODEL_PATH, 'r') as f:
            _NOISE_MODEL = json.load(f)
    return _NOISE_MODEL


def get_noise_parameters(gain):
    model = _load_noise_model_once()
    a_k = model['k_coefficients']['a']
    b_k = model['k_coefficients']['b']
    k = a_k * gain + b_k

    a_sigma2 = model['sigma2_coefficients']['a']
    b_sigma2 = model['sigma2_coefficients']['b']
    c_sigma2 = model['sigma2_coefficients']['c']
    sigma2 = a_sigma2 * (gain ** 2) + b_sigma2 * gain + c_sigma2
    return k, sigma2

def k_sigma_transform(x, k, sigma2, inverse=False):
    k_safe = k + 1e-8
    term_bias = sigma2 / (k_safe ** 2)
    if not inverse:
        return (x / k_safe) + term_bias
    else:
        return k_safe * (x - term_bias)

rng = np.random.default_rng()
def add_noise_transformed(transformed_clean):
    noise_variance = np.maximum(transformed_clean, 0)
    noise_std = np.sqrt(noise_variance)
    standard_noise = rng.standard_normal(transformed_clean.shape, dtype=np.float32)
    noise = standard_noise * noise_std
    return transformed_clean + noise

# ==========================================
# Part 2: Tensor Shape Utils (Pack/Pad)
# ==========================================

def pyrimd_bayer(bayer_img):
    # (H, W) -> (H/2, W/2)，各通道 2x2 块均值后再回到单通道
    H, W = bayer_img.shape
    r = bayer_img[0::2, 0::2]
    gr = bayer_img[0::2, 1::2]
    gb = bayer_img[1::2, 0::2]
    b = bayer_img[1::2, 1::2]

    r_ds = cv2.pyrDown(r)
    gr_ds = cv2.pyrDown(gr)
    gb_ds = cv2.pyrDown(gb)
    b_ds = cv2.pyrDown(b)

    h, w = H // 2, W // 2
    bayer = np.zeros((h, w), dtype=r_ds.dtype)
    bayer[0::2, 0::2] = r_ds
    bayer[0::2, 1::2] = gr_ds
    bayer[1::2, 0::2] = gb_ds
    bayer[1::2, 1::2] = b_ds
    return bayer

# ==========================================
# Part 3: The Dataset
# ==========================================
def process_single_raw(filename):
    print(filename)
    raw = rawpy.imread(filename)
    raw_image = raw.raw_image
    image_float = raw_image.astype(np.float32)
    image_float = (image_float - raw.black_level_per_channel[0]) / raw.white_level
    image_float = image_float[1:-15, 1:-15] #bayer rggb->bggr

    # 1. 原始尺度 (Level 0) -> (H, W)
    img = image_float

    # 2. 手写 Bayer 金字塔
    img_half = pyrimd_bayer(img)
    img_quarter = pyrimd_bayer(img_half)

    return [img, img_half, img_quarter]

class RawDenoisingDataset(Dataset):
    def __init__(self):
        self.raw_images = []
        raw_files = glob.glob("train_data/*.NEF")
        print(f"Loading {len(raw_files)} raw images and generating pyramid...")

        #多线程加载数据
        with concurrent.futures.ProcessPoolExecutor(max_workers=16) as executor:
            results = list(executor.map(process_single_raw, raw_files))
        for [img, img_half, img_quarter] in results:
            self.raw_images.append(img)
            self.raw_images.append(img_half)
            self.raw_images.append(img_quarter)

        print(f"Total images in pyramid dataset: {len(self.raw_images)}")

    def __len__(self):
        return len(self.raw_images) * 40

    def __getitem__(self, idx):
        # 1. Random img
        file_idx = np.random.randint(0, len(self.raw_images))
        patch_bayer = self.raw_images[file_idx]
        
        # 2. Random Crop to CROP_SIZE
        H, W = patch_bayer.shape
        # Bayer 采样需要 2 像素对齐，起点使用 2 的倍数
        max_h_start = H - CROP_SIZE
        max_w_start = W - CROP_SIZE
        h_start = np.random.randint(0, max_h_start // 2 + 1) * 2
        w_start = np.random.randint(0, max_w_start // 2 + 1) * 2
        patch_bayer = patch_bayer[h_start:h_start + CROP_SIZE, w_start:w_start + CROP_SIZE]

        # 3. Augmentation (使用宏定义的参数)
        brightness_scale = np.random.uniform(AUG_BRIGHTNESS_MIN, AUG_BRIGHTNESS_MAX)
        patch_bayer = patch_bayer * brightness_scale

        gain = np.random.uniform(AUG_GAIN_MIN, AUG_GAIN_MAX)

        # 4. Transform & Noise
        k, sigma2 = get_noise_parameters(gain)
        
        clean_transformed = k_sigma_transform(patch_bayer, k, sigma2, inverse=False)
        noisy_transformed = add_noise_transformed(clean_transformed)
        
        # 5. Normalize (使用宏定义的 INP_SCALE)
        input_tensor = noisy_transformed / INP_SCALE
        target_tensor = clean_transformed / INP_SCALE

        # 6. Return Data
        params = np.array([k, sigma2, gain], dtype=np.float32)
        return (torch.from_numpy(input_tensor[None, ...]).float(), 
                torch.from_numpy(target_tensor[None, ...]).float(),
                torch.from_numpy(params).float())

# ==========================================
# Part 4: Visualization Utility
# ==========================================

def save_visual_comparison(noisy_tensor, pred_tensor, clean_tensor, params_tensor, save_path):
    """
    可视化工具，自动使用宏定义参数进行逆变换
    """
    k = params_tensor[0].item()
    sigma2 = params_tensor[1].item()
    gain = params_tensor[2].item()

    # 1. Inverse Normalize
    noisy = noisy_tensor.numpy() * INP_SCALE
    pred = pred_tensor.numpy() * INP_SCALE
    clean = clean_tensor.numpy() * INP_SCALE

    # 2. Inverse k-Sigma
    noisy = k_sigma_transform(noisy, k, sigma2, inverse=True)
    pred = k_sigma_transform(pred, k, sigma2, inverse=True)
    clean = k_sigma_transform(clean, k, sigma2, inverse=True)

    # 3. Post Process (输入已是 Bayer 单通道)
    noisy_bayer = np.squeeze(noisy)
    pred_bayer = np.squeeze(pred)
    clean_bayer = np.squeeze(clean)

    def process_for_display(bayer_img):
        img = np.clip(bayer_img, 0, 1)
        img = np.power(img, 1.0/2.2) # Gamma
        img = (img * 255).astype(np.uint8)
        img_color = cv2.cvtColor(img, cv2.COLOR_BAYER_RG2BGR)
        return img_color

    vis_noisy = process_for_display(noisy_bayer)
    vis_pred = process_for_display(pred_bayer)
    vis_clean = process_for_display(clean_bayer)

    # Add Labels
    def add_label(img, text):
        cv2.putText(img, text, (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 3)
        return img

    vis_noisy = add_label(vis_noisy, f"Noisy (G:{gain:.1f})")
    vis_pred = add_label(vis_pred, "Denoised")
    vis_clean = add_label(vis_clean, "Clean GT")

    combined = np.hstack((vis_noisy, vis_pred, vis_clean))
    cv2.imwrite(save_path, combined)
