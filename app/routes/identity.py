from fastapi import APIRouter
from pydantic import BaseModel
import httpx
from app.services.ocr_service import (
  extract_page_text, 
  process_file_to_images
)

router = APIRouter()

class IdentityRequest(BaseModel):
    url: str


# ---------------------------------------------------------------------------
# Matric parsing — canonical normaliser (app/utils/matric.py)
# ---------------------------------------------------------------------------
# Canonical form: DEPT/YY/NNNN  (dept letters / 2-digit year / 3-5 digit serial)
# The shared normaliser handles: spaces inside components, missing slashes,
# I/1 and S/5 confusion in the department code, lowercase, and a dash in the
# serial. It returns None when the text does not support a clean matric —
# it never invents one. Note what it does NOT do: a "J" stays a "J", so
# "JF5/24/9315" normalises to "JFS/24/9315", not "IFS/24/9315" (an earlier
# comment here overclaimed that J -> I; that never happened).
# extract_matric() below keeps the old raw-candidate fallback (returning the
# unparsed text so the lecturer can edit it) but at a lower confidence, so
# an unparsed value is never presented as a confident extraction.
from app.utils.matric import (
    normalize_matric as _canonical_normalize,
    extract_matric as _canonical_extract,
    is_valid_matric,
)
import re as _re


def normalize_matric(raw: str) -> str | None:
    """Normalise one matric candidate to DEPT/YY/NNNN, or None."""
    return _canonical_normalize(raw)


def extract_matric(text: str) -> str | None:
    """Extract a matric from OCR text; fall back to the raw candidate text
    near the label (for the lecturer to edit) when it cannot be normalised."""
    matric = _canonical_extract(text)
    if matric:
        return matric
    m = _re.search(
        r"(?:candidate'?s?\s+number|matric(?:ulation)?(?:\s+(?:no\.?|number))?"
        r"|id|no\.?)\s*[:\-]?\s*([^\n]+)",
        text or "",
        _re.IGNORECASE,
    )
    if m:
        return m.group(1).strip() or None
    return None


@router.post("/extract-identity")
async def extract_identity(payload: IdentityRequest):
    try:
        # Download file
        async with httpx.AsyncClient(timeout=30.0) as c:
            resp = await c.get(payload.url)
            resp.raise_for_status()
            file_bytes = resp.content

        # Strip query string from url
        url_no_query = payload.url.split('?')[0]
        filename = url_no_query.split('/')[-1] or 'file'
        
        # Get first page only
        pages = process_file_to_images(
          file_bytes, filename
        )
        if not pages:
            return { "matric": None, "confidence": 0 }

        # OCR first page only
        page_text = extract_page_text(pages[0])
        matric = extract_matric(page_text)

        # Confidence reflects how clean the extraction is: 85 for a
        # canonical DEPT/YY/NNNN matric, 50 for a raw unparsed candidate
        # the lecturer still needs to check, 0 for nothing found.
        confidence = 85 if is_valid_matric(matric) else (50 if matric else 0)

        return {
            "matric": matric,
            "confidence": confidence,
            "raw_text": page_text[:300]
        }
    except Exception as e:
        print(f"[Identity] extraction failed: {e}")
        return { "matric": None, "confidence": 0 }
