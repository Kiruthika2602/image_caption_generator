"""
Image Preprocessing Module
Enhances image quality before detection and OCR.
"""

import cv2
import numpy as np
from PIL import Image


def preprocess_image(image: Image.Image, max_size: int = 900) -> Image.Image:
    """
    Improve image quality before YOLO detection and OCR.
    Falls back to original image if any step fails.

    Args:
        image: PIL Image (any mode)
        max_size: Max dimension for resizing (default 900)

    Returns:
        Enhanced PIL Image in RGB mode
    """
    try:
        # Force RGB (handles RGBA, grayscale, palette modes)
        img = np.array(image.convert("RGB"))

        # ── Resize large images ──────────────────────────
        h, w = img.shape[:2]
        if max(h, w) > max_size:
            scale = max_size / max(h, w)
            img = cv2.resize(
                img,
                (int(w * scale), int(h * scale)),
                interpolation=cv2.INTER_AREA
            )

        # ── Contrast enhancement (LAB colorspace) ───────
        lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        l = clahe.apply(l)
        lab = cv2.merge((l, a, b))
        img = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)

        # ── Noise reduction (faster than fastNlMeans) ────
        img = cv2.bilateralFilter(img, d=9, sigmaColor=75, sigmaSpace=75)

        # ── Sharpening (after denoising) ─────────────────
        kernel = np.array([
            [0, -1,  0],
            [-1,  5, -1],
            [0, -1,  0]
        ])
        img = cv2.filter2D(img, -1, kernel)

        return Image.fromarray(img)

    except Exception as e:
        print(f"[image_preprocessor] Warning: preprocessing failed ({e}), using original.")
        return image.convert("RGB")