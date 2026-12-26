# src/ai-service/app/utils/text_preprocessing.py
"""OCR cleanup helpers.

The previous version downloaded NLTK corpora over the network at import
time for a preprocessing function nothing called. That network egress and
the nltk dependency are removed; embeddings intentionally use raw text
(see app/routes/similarity.py).
"""
import re


def clean_ocr_output(raw: str) -> str:
    """Strip vision-model conversational preambles and markdown fences."""
    raw = re.sub(
        r"^.*?(?:structure|follows|text)[^:]*:\s*\n+",
        "",
        raw,
        flags=re.IGNORECASE | re.DOTALL,
    )
    raw = re.sub(r"```[a-z]*\n?", "", raw)
    return raw.strip()


def extract_student_id(text: str) -> str:
    """Extract a matric number, normalised to DEPT/YY/NNNN, or "UNKNOWN"."""
    from app.utils.matric import extract_matric

    return extract_matric(text) or "UNKNOWN"
