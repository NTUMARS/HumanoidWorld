# Isolated RGB observation perturbations. Input and output: uint8 RGB H x W x 3.
import numpy as np
from PIL import Image, ImageFilter

def transform_rgb(image, *, exposure=1.0, noise_sigma=0.0, blur_kernel=1, rng=None):
    src = np.asarray(image)
    if src.dtype != np.uint8 or src.ndim != 3 or src.shape[2] != 3:
        raise ValueError('expected uint8 RGB, H x W x 3')
    if exposure <= 0 or noise_sigma < 0 or blur_kernel not in (1, 3, 5):
        raise ValueError('invalid perturbation settings')
    val = src.astype(np.float32) * float(exposure)
    if noise_sigma:
        if rng is None: raise ValueError('a seeded numpy Generator is required for noise')
        val += rng.normal(0, noise_sigma, size=val.shape)
    result = np.clip(np.rint(val), 0, 255).astype(np.uint8)
    if blur_kernel > 1:
        result = np.asarray(Image.fromarray(result).filter(ImageFilter.BoxBlur((blur_kernel-1)//2)))
    return result
