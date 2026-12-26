"""Matric-number extraction from the first page of an uploaded script.

Contract change (security): this endpoint previously accepted JSON
``{url}`` and downloaded the file, which made the service fetch arbitrary
caller-supplied URLs (SSRF). It now accepts the file itself as multipart
form data (field ``file``), like /ocr. The response no longer includes a
``raw_text`` excerpt of the student's first page.
"""
import logging
import re as _re

from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool

from app.services.ocr_service import extract_page_text, process_file_to_images
from app.services.provider import ProviderUnavailable
from app.utils.matric import (
    extract_matric as _canonical_extract,
    is_valid_matric,
    normalize_matric as _canonical_normalize,
)
from app.utils.uploads import InvalidUpload, read_upload_capped, safe_filename, validate_document

logger = logging.getLogger("theograder.ai_service")
router = APIRouter()


# ---------------------------------------------------------------------------
# Matric parsing — canonical normaliser (app/utils/matric.py)
# ---------------------------------------------------------------------------
# Canonical form: DEPT/YY/NNNN  (dept letters / 2-digit year / 3-5 digit serial)
# The shared normaliser handles: spaces inside components, missing slashes,
# I/1 and S/5 confusion in the department code, lowercase, and a dash in the
# serial. It returns None when the text does not support a clean matric —
# it never invents one. Note what it does NOT do: a "J" stays a "J", so
# "JF5/24/9315" normalises to "JFS/24/9315", not "IFS/24/9315".
# extract_matric() below keeps the old raw-candidate fallback (returning the
# unparsed text so the lecturer can edit it) but at a lower confidence, so
# an unparsed value is never presented as a confident extraction. The raw
# candidate is capped and single-line so it cannot smuggle page text out.
def normalize_matric(raw: str) -> str | None:
    """Normalise one matric candidate to DEPT/YY/NNNN, or None."""
    return _canonical_normalize(raw)


def extract_matric(text: str) -> str | None:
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
        candidate = m.group(1).strip()[:64]
        return candidate or None
    return None


def _extract_identity_sync(file_bytes: bytes, filename: str) -> dict:
    pages = process_file_to_images(file_bytes, filename, max_pages=1)
    if not pages:
        return {"matric": None, "confidence": 0}
    page_text = extract_page_text(pages[0])
    matric = extract_matric(page_text)
    # 85 for a canonical DEPT/YY/NNNN matric, 50 for a raw unparsed
    # candidate the lecturer still needs to check, 0 for nothing found.
    confidence = 85 if is_valid_matric(matric) else (50 if matric else 0)
    return {"matric": matric, "confidence": confidence}


@router.post("/extract-identity")
async def extract_identity(file: UploadFile = File(...)):
    contents = await read_upload_capped(file)
    try:
        kind = await run_in_threadpool(validate_document, contents)
    except InvalidUpload as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    try:
        return await run_in_threadpool(
            _extract_identity_sync, contents, safe_filename(kind)
        )
    except ProviderUnavailable:
        raise HTTPException(status_code=503, detail="OCR provider unavailable")
    except InvalidUpload as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        logger.error("identity_extraction_failed type=%s", type(exc).__name__)
        return {"matric": None, "confidence": 0}
