# utils.py
import numpy as np
import cv2
from skimage import util, img_as_float, img_as_ubyte
from skimage.metrics import peak_signal_noise_ratio as psnr, structural_similarity as ssim

def add_gaussian_noise(img, sigma=25):
    """Add Gaussian noise to an image."""
    imgf = img_as_float(img)
    noisy = util.random_noise(imgf, mode='gaussian', var=(sigma/255.0)**2)
    return img_as_ubyte(noisy)

def to_tensor(img):
    """Convert NumPy image to PyTorch tensor."""
    import torch
    arr = img.astype(np.float32) / 255.0
    if img.ndim == 2:
        arr = np.expand_dims(arr, 0)
    else:
        arr = arr.transpose(2, 0, 1)
    return torch.from_numpy(arr).unsqueeze(0)

def to_image(tensor):
    """Convert PyTorch tensor back to NumPy image."""
    arr = tensor.squeeze(0).cpu().numpy()
    if arr.shape[0] == 1:
        return (arr[0] * 255).clip(0, 255).astype(np.uint8)
    else:
        return (arr.transpose(1, 2, 0) * 255).clip(0, 255).astype(np.uint8)

def compute_metrics(original, noisy, denoised):
    """Compute PSNR and SSIM metrics."""
    metrics = {
        "PSNR_noisy": psnr(original, noisy),
        "PSNR_denoised": psnr(original, denoised),
        "SSIM_noisy": ssim(original, noisy, data_range=255),
        "SSIM_denoised": ssim(original, denoised, data_range=255)
    }
    return metrics
