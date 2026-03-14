"""
High Accuracy OCR Module
- Y-midpoint line clustering for correct reading order
- Word-gap aware line assembly (fixes "withother" merge bug)
- Filters garbage: short strings, pure numbers, single isolated words
- Fixes broken contractions, stray underscores, semicolons
- Fallback: retries on original image if preprocessed yields nothing
- Mixed-case normalization for stylized fonts (iS → is)
"""

import re
import numpy as np
import cv2
from PIL import Image

_reader = None

# Common single words that appear alone and are meaningless as OCR output
# e.g. "THE" from a book spine, "D" from a tote bag
_SINGLE_WORD_NOISE = {
    "the", "a", "an", "of", "in", "on", "at", "to", "is", "it",
    "or", "by", "as", "up", "do", "so", "if", "be", "us", "we",
    "he", "she", "me", "my", "no", "go", "hi", "ok"
}


def _get_reader():
    global _reader
    if _reader is None:
        import torch
        import easyocr
        use_gpu = torch.cuda.is_available()
        print(f"[ocr_reader] Loading EasyOCR (gpu={use_gpu})...")
        _reader = easyocr.Reader(['en'], gpu=use_gpu)
    return _reader


# ─────────────────────────────────────────────
# Preprocessing
# ─────────────────────────────────────────────
def preprocess_for_ocr(img: np.ndarray) -> np.ndarray:
    """
    Gentle preprocessing: upscale → CLAHE → light blur.
    Avoids aggressive thresholding that merges words.
    """
    if img.ndim == 2:
        gray = img
    elif img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_RGBA2RGB)
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    else:
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    h, w = gray.shape
    if max(h, w) < 1200:
        scale = 1200 / max(h, w)
        gray = cv2.resize(
            gray, (int(w * scale), int(h * scale)),
            interpolation=cv2.INTER_CUBIC
        )

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    return gray


# ─────────────────────────────────────────────
# Garbage Filter
# ─────────────────────────────────────────────
def _is_garbage(text: str) -> bool:
    """
    Returns True if the OCR result is noise:
    - Less than 2 real alphabetic characters
    - Purely numeric / symbol strings
    - Single isolated common words (THE, A, IN etc.) with no sentence context
    """
    t = text.strip()

    # Too short
    if len(t) < 2:
        return True

    # Only digits and symbols
    alpha_only = re.sub(r'[^a-zA-Z]', '', t)
    if len(alpha_only) < 2:
        return True

    # Single word that is a noise word
    words = t.split()
    if len(words) == 1 and t.lower() in _SINGLE_WORD_NOISE:
        return True

    return False


# ─────────────────────────────────────────────
# Reading Order Sort with Gap-Aware Assembly
# ─────────────────────────────────────────────
def _sort_reading_order(results):
    """
    Sort OCR results into reading order using Y-midpoint clustering.

    KEY FIX for "withother" word merge bug:
    When assembling words within a line, check the horizontal pixel gap
    between adjacent bounding boxes. If the gap is larger than the average
    character width, insert a space. This prevents words that happen to be
    close from being merged without a space.
    """
    if not results:
        return []

    def mid_y(r):
        return (min(p[1] for p in r[0]) + max(p[1] for p in r[0])) / 2

    def height(r):
        return max(p[1] for p in r[0]) - min(p[1] for p in r[0])

    def left_x(r):
        return min(p[0] for p in r[0])

    def right_x(r):
        return max(p[0] for p in r[0])

    def char_width(r):
        """Estimate average character width from bbox width and text length."""
        w = right_x(r) - left_x(r)
        text_len = max(len(r[1].strip()), 1)
        return w / text_len

    sorted_r = sorted(results, key=mid_y)
    used = [False] * len(sorted_r)
    lines = []

    for i, r in enumerate(sorted_r):
        if used[i]:
            continue
        line = [r]
        used[i] = True
        my = mid_y(r)
        ht = max(height(r), 10)

        for j, other in enumerate(sorted_r):
            if used[j]:
                continue
            if abs(mid_y(other) - my) <= ht * 0.55:
                line.append(other)
                used[j] = True

        lines.append(sorted(line, key=left_x))

    # Re-sort lines top to bottom
    lines = sorted(lines, key=lambda ln: mid_y(ln[0]))

    line_strings = []
    for line in lines:
        if not line:
            continue

        # Gap-aware word assembly
        # Instead of just joining with " ".join(words),
        # check pixel gap between each adjacent pair of words.
        # If gap > 0.5 * avg_char_width → definitely separate words → add space
        # If gap <= 0 (overlapping) → possibly same word fragment → join directly
        assembled = line[0][1].strip()

        for idx in range(1, len(line)):
            prev = line[idx - 1]
            curr = line[idx]

            word = curr[1].strip()
            if not word:
                continue

            gap = left_x(curr) - right_x(prev)
            avg_cw = (char_width(prev) + char_width(curr)) / 2

            # If gap is larger than half a character width → separate words
            # If gap is tiny or negative → treat as continuation (rare OCR fragment)
            if gap > avg_cw * 0.4:
                assembled += " " + word
            elif gap > -avg_cw:
                # Small gap — still add a space to be safe
                assembled += " " + word
            else:
                # Heavily overlapping boxes → same word detected twice, skip
                pass

        assembled = assembled.strip()
        if assembled:
            line_strings.append(assembled)

    return line_strings


# ─────────────────────────────────────────────
# Post-processing
# ─────────────────────────────────────────────
def _clean_ocr_text(lines: list) -> str:
    """
    Join lines and fix common OCR errors:
    - Mixed case from stylized fonts: iS → is, wItH → with
    - Broken contractions: isn t → isn't
    - Stray underscores → comma
    - Semicolon at sentence end → period
    - Punctuation spacing
    """
    if not lines:
        return ""

    text = " ".join(lines)

    # Fix mixed case words from stylized fonts (e.g. "iS", "wItH")
    # Only fix words that are clearly wrong: mixed upper/lower in middle
    def fix_mixed_case(word):
        # If word has uppercase letters NOT at the start only → normalize to lowercase
        if len(word) > 1 and word[1:] != word[1:].lower():
            # Has mid-word capitals → likely stylized font noise
            return word.lower()
        return word

    words = text.split()
    words = [fix_mixed_case(w) if not w[0].isupper() or len(w) == 1 else w for w in words]
    text = " ".join(words)

    # Fix broken contractions
    contraction_fixes = [
        (r"\bisn t\b", "isn't"),
        (r"\bdon t\b", "don't"),
        (r"\bwon t\b", "won't"),
        (r"\bcan t\b", "can't"),
        (r"\bdoesn t\b", "doesn't"),
        (r"\bdidn t\b", "didn't"),
        (r"\bwouldn t\b", "wouldn't"),
        (r"\bcouldn t\b", "couldn't"),
        (r"\bshouldn t\b", "shouldn't"),
        (r"\bit s\b", "it's"),
        (r"\bthat s\b", "that's"),
        (r"\bwhat s\b", "what's"),
        (r"\bthere s\b", "there's"),
        (r"\bhe s\b", "he's"),
        (r"\bshe s\b", "she's"),
        (r"\bi m\b", "I'm"),
        (r"\bi ve\b", "I've"),
        (r"\bi ll\b", "I'll"),
        (r"\bi d\b", "I'd"),
        (r"\byou re\b", "you're"),
        (r"\bwe re\b", "we're"),
        (r"\bthey re\b", "they're"),
    ]

    for pattern, replacement in contraction_fixes:
        text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)

    # Fix stray underscores
    text = re.sub(r'\s_\s', ', ', text)
    text = re.sub(r'\s_$', '.', text)
    text = re.sub(r'^_\s', '', text)

    # Fix semicolon at sentence end → period
    text = re.sub(r';\s*$', '.', text)
    text = re.sub(r';(\s+[A-Z])', r'.\1', text)

    # Punctuation spacing
    text = text.replace(" ,", ",")
    text = text.replace(" .", ".")
    text = text.replace(" !", "!")
    text = text.replace(" ?", "?")
    text = text.replace(" '", "'")
    text = text.replace("' s", "'s")

    # Normalize whitespace
    text = " ".join(text.split())

    # Capitalize first letter
    if text:
        text = text[0].upper() + text[1:]

    return text.strip()


# ─────────────────────────────────────────────
# Core OCR Runner
# ─────────────────────────────────────────────
def _run_ocr(img_array: np.ndarray, confidence_threshold: float) -> list:
    """Run EasyOCR and return filtered word-level detections."""
    reader = _get_reader()
    results = reader.readtext(
        img_array,
        paragraph=False,
        detail=1,
        width_ths=0.7,
        text_threshold=0.5,
        low_text=0.3,
    )
    if not results:
        return []
    return [
        r for r in results
        if r[2] >= confidence_threshold
        and r[1].strip()
        and not _is_garbage(r[1])
    ]


# ─────────────────────────────────────────────
# Main Extract Function
# ─────────────────────────────────────────────
def extract_text(image: Image.Image, confidence_threshold: float = 0.15) -> str:
    """
    Extract text from image using EasyOCR.

    Strategy:
    1. Try preprocessed (CLAHE + upscale) image
    2. Fallback to original grayscale if preprocessed yields nothing
    3. Sort into reading order with gap-aware word assembly
    4. Filter garbage (short strings, pure numbers, isolated noise words)
    5. Fix contractions, mixed case, underscores, semicolons

    Args:
        image: PIL Image
        confidence_threshold: Min EasyOCR confidence (0.15 works well for stylized fonts)

    Returns:
        Clean, properly ordered text string
    """
    try:
        rgb = image.convert("RGB")
        img_array = np.array(rgb)

        # Attempt 1: preprocessed
        processed = preprocess_for_ocr(img_array)
        filtered = _run_ocr(processed, confidence_threshold)

        # Fallback: original grayscale
        if not filtered:
            print("[ocr_reader] Preprocessed OCR empty, trying original image...")
            orig_gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
            h, w = orig_gray.shape
            if max(h, w) < 1200:
                scale = 1200 / max(h, w)
                orig_gray = cv2.resize(
                    orig_gray,
                    (int(w * scale), int(h * scale)),
                    interpolation=cv2.INTER_CUBIC
                )
            filtered = _run_ocr(orig_gray, confidence_threshold)

        if not filtered:
            return ""

        lines = _sort_reading_order(filtered)
        return _clean_ocr_text(lines)

    except Exception as e:
        print(f"[ocr_reader] Warning: OCR failed ({e})")
        return ""