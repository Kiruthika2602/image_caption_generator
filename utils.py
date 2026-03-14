"""
Utility functions for caption cleanup and NLP-based object extraction.
"""

import spacy

# ── Safe spaCy model loading ───────────────────────────────
try:
    nlp = spacy.load("en_core_web_sm")
except OSError:
    raise RuntimeError(
        "spaCy model 'en_core_web_sm' not found.\n"
        "Run: python -m spacy download en_core_web_sm"
    )

# Faster lookup with frozenset
IGNORE_WORDS = frozenset({
    "image", "picture", "photo", "scene",
    "background", "view", "thing", "something"
})


# ─────────────────────────────────────────────
# Merge OCR lines
# ─────────────────────────────────────────────
def merge_ocr_lines(texts):
    """
    Merge OCR lines into a readable sentence.
    Handles None, string, or list inputs.
    """
    if not texts:
        return ""

    if isinstance(texts, str):
        sentence = texts
    else:
        sentence = " ".join(str(t) for t in texts if t)

    sentence = sentence.replace(" ,", ",")
    sentence = sentence.replace(" .", ".")
    sentence = sentence.replace(" :", ":")
    sentence = " ".join(sentence.split())

    return sentence.strip()


# ─────────────────────────────────────────────
# Clean caption formatting
# ─────────────────────────────────────────────
def clean_caption(caption):
    """
    Clean caption formatting and punctuation.
    """
    if not caption:
        return ""

    caption = caption.strip()
    caption = caption.replace(" ' s", "'s")
    caption = caption.replace(" ,", ",")
    caption = caption.replace(" .", ".")
    caption = " ".join(caption.split())

    if caption:
        caption = caption[0].upper() + caption[1:]

    if not caption.endswith("."):
        caption += "."

    return caption


# ─────────────────────────────────────────────
# Extract objects from caption using NLP
# ─────────────────────────────────────────────
def extract_objects_from_caption(caption):
    """
    Extract object nouns from caption using spaCy.
    Includes compound noun support.
    """
    if not caption:
        return []

    try:
        doc = nlp(caption.lower())
    except Exception:
        return []

    objects = []

    for token in doc:
        if token.pos_ in ["NOUN", "PROPN"]:
            # Try to grab compound nouns (e.g., "traffic light")
            compound = " ".join(
                t.text for t in token.subtree
                if t.dep_ in ("compound", "ROOT") or t == token
            ).strip()

            word = token.lemma_

            if word not in IGNORE_WORDS and len(word) > 2:
                if word not in objects:
                    objects.append(word)

    return objects


# ─────────────────────────────────────────────
# Merge YOLO + Caption objects
# ─────────────────────────────────────────────
def merge_detected_objects(yolo_objects, caption):
    """
    Combine YOLO detected objects with caption-extracted objects.
    """
    caption_objects = extract_objects_from_caption(caption)
    yolo_objects = [obj.lower() for obj in yolo_objects]

    final_objects = set(yolo_objects)
    for obj in caption_objects:
        final_objects.add(obj.lower())

    return sorted(list(final_objects))