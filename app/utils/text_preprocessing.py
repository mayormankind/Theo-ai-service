# src/ai-service/app/utils/text_preprocessing.py
"""OCR cleanup helpers.

The previous version downloaded NLTK corpora over the network at import
time for a preprocessing function nothing called. That network egress and
the nltk dependency are removed; embeddings intentionally use raw text
(see app/routes/similarity.py).
"""
import re

# Hard input bound: callers already cap OCR/extracted text at 200k chars;
# this function must stay linear even if a future caller forgets.
MAX_CLEAN_INPUT_CHARS = 250_000
# A conversational preamble ("Here is the extracted text:") lives in the
# first few short lines. Only that bounded head is ever examined for it,
# so adversarial text (e.g. 200k chars of "text text text ..." with no
# colon/newline) cannot drive quadratic regex backtracking.
_PREAMBLE_MAX_LINES = 5
_PREAMBLE_MAX_LINE_CHARS = 300
_PREAMBLE_MAX_HEAD_CHARS = 2_000
_PREAMBLE_KEYWORDS = ("structure", "follows", "text")
_FENCE_RE = re.compile(r"(?m)^```[A-Za-z0-9_-]{0,32}[ \t]{0,32}\n?")


def _strip_preamble(raw: str) -> str:
    """Remove a leading conversational preamble line, if present.

    Linear scan of at most the first few short lines; the rest of the
    document is never scanned for a preamble."""
    pos = 0
    for _ in range(_PREAMBLE_MAX_LINES):
        if pos > _PREAMBLE_MAX_HEAD_CHARS:
            break
        newline = raw.find("\n", pos, pos + _PREAMBLE_MAX_LINE_CHARS + 1)
        if newline == -1:
            break  # line too long or no newline: not a preamble line
        line = raw[pos:newline].strip()
        lowered = line.lower()
        if (line.endswith(":")
                and any(word in lowered for word in _PREAMBLE_KEYWORDS)):
            rest = raw[newline + 1:]
            return rest.lstrip("\n")
        if line:
            # First non-blank line is real content; a preamble would
            # have come before it.
            break
        pos = newline + 1
    return raw


def clean_ocr_output(raw: str) -> str:
    """Strip vision-model conversational preambles and markdown fences.

    Bounded and linear in the input size; safe on adversarial text."""
    if not raw:
        return ""
    if len(raw) > MAX_CLEAN_INPUT_CHARS:
        raw = raw[:MAX_CLEAN_INPUT_CHARS]
    raw = _strip_preamble(raw.lstrip("\n"))
    raw = _FENCE_RE.sub("", raw)
    return raw.strip()


def extract_student_id(text: str) -> str:
    """Extract a matric number, normalised to DEPT/YY/NNNN, or "UNKNOWN"."""
    from app.utils.matric import extract_matric

    return extract_matric(text) or "UNKNOWN"
