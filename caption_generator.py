"""
AI Caption Generator using BLIP-Large.
- Masks text overlays before captioning so BLIP sees the real scene
- Generates natural sentence captions WITHOUT keyword list prompting
- Uses neutral scene prompt only — never object label lists
- Higher beam search for better quality output
"""

import torch
import numpy as np
import cv2
from PIL import Image
from utils import clean_caption

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

_processor = None
_model = None


def _get_model():
    global _processor, _model
    if _processor is None or _model is None:
        from transformers import BlipProcessor, BlipForConditionalGeneration
        print("[caption_generator] Loading BLIP-Large model...")
        _processor = BlipProcessor.from_pretrained(
            "Salesforce/blip-image-captioning-large"
        )
        _model = BlipForConditionalGeneration.from_pretrained(
            "Salesforce/blip-image-captioning-large"
        ).to(DEVICE)
        _model.eval()
    return _processor, _model


# ─────────────────────────────────────────────
# Text overlay masking
# ─────────────────────────────────────────────
def _mask_text_regions(image: Image.Image) -> Image.Image:
    """
    Detect and inpaint large text overlay regions so BLIP
    describes the actual scene, not the quote/watermark text.
    """
    try:
        img = np.array(image.convert("RGB"))
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

        _, thresh = cv2.threshold(
            gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (30, 8))
        dilated = cv2.dilate(thresh, kernel, iterations=2)
        contours, _ = cv2.findContours(
            dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        mask = np.zeros(gray.shape, dtype=np.uint8)
        img_area = img.shape[0] * img.shape[1]

        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            area = w * h
            aspect = w / max(h, 1)
            if 0.001 < (area / img_area) < 0.25 and aspect > 1.5:
                cv2.rectangle(mask, (x, y), (x + w, y + h), 255, -1)

        if mask.sum() == 0:
            return image

        inpainted = cv2.inpaint(img, mask, inpaintRadius=7, flags=cv2.INPAINT_TELEA)
        return Image.fromarray(inpainted)

    except Exception:
        return image


# ─────────────────────────────────────────────
# Generate Caption
# ─────────────────────────────────────────────
def generate_caption(
    image: Image.Image,
    detected_labels: list = None
) -> str:
    """
    Generate a natural language caption using BLIP-Large.

    KEY FIX: Do NOT pass detected object labels as a text prompt prefix.
    Previous version passed "a photo of person, cup, knife," which caused
    BLIP to echo labels back as a keyword list instead of a sentence.

    Now uses neutral prompts:
      "a photograph of" → for images with YOLO detections (real photos)
      "a picture of"    → for landscapes, illustrations, no detections

    BLIP-Large generates a full natural sentence from these neutral prompts.

    Args:
        image:           PIL Image
        detected_labels: YOLO detected labels (kept for API compatibility)

    Returns:
        Natural language caption string
    """
    try:
        processor, model = _get_model()

        # Remove text overlays so BLIP sees the real scene
        clean_image = _mask_text_regions(image.convert("RGB"))

        # Neutral prompt — does NOT include object label names
        # "a photograph of" → tells BLIP this is a real photo scene
        # "a picture of"    → for illustrations / no-detection images
        if detected_labels and len(detected_labels) > 0:
            prompt = "a photograph of"
        else:
            prompt = "a picture of"

        inputs = processor(
            clean_image,
            text=prompt,
            return_tensors="pt"
        ).to(DEVICE)

        with torch.no_grad():
            output = model.generate(
                **inputs,
                max_length=80,
                min_length=10,
                num_beams=6,
                repetition_penalty=1.5,
                length_penalty=1.0,
                early_stopping=True,
                no_repeat_ngram_size=3,
            )

        raw = processor.decode(output[0], skip_special_tokens=True)

        # Strip prompt echo if model repeats it back
        for prefix in ["a photograph of", "a picture of", "a photo of"]:
            if raw.lower().startswith(prefix):
                raw = raw[len(prefix):].strip().lstrip(",").strip()
                if raw:
                    raw = raw[0].upper() + raw[1:]
                break

        return clean_caption(raw)

    except Exception as e:
        print(f"[caption_generator] Warning: {e}")
        return "Unable to generate caption."


# ─────────────────────────────────────────────
# Detection Summary
# ─────────────────────────────────────────────
def summarise_detections(detections: list) -> str:
    if not detections:
        return "No objects detected."
    parts = [f"{d['label']} ({d['confidence']}%)" for d in detections]
    return "Detected: " + ", ".join(parts)