# denoise_pipeline.py
import numpy as np
from skimage.restoration import denoise_nl_means
from utils import to_tensor, to_image, compute_metrics

def cnn_denoise(model, image, device):
    """Run CNN denoising (DnCNN)."""
    model.eval()
    import torch
    with torch.no_grad():
        input_t = to_tensor(image).to(device)
        output_t = model(input_t)
    return to_image(output_t)

def selective_nlm_refine(denoised, noisy, threshold=10):
    """Apply Non-Local Means selectively to residual regions."""
    residual = np.abs(noisy.astype(np.int16) - denoised.astype(np.int16)).astype(np.uint8)
    mask = residual > threshold
    nlm = denoise_nl_means(denoised, patch_size=5, patch_distance=6,
                           h=0.8*25/255.0, fast_mode=True, channel_axis=None)
    nlm_img = (nlm * 255).astype(np.uint8)
    refined = denoised.copy()
    refined[mask] = nlm_img[mask]
    return refined, mask
