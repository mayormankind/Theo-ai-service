"""Matric-number extraction from the first page of an uploaded script.

Contract change (security): this endpoint previously accepted JSON
``{url}`` and downloaded the file, which made the service fetch arbitrary
caller-supplied URLs (SSRF). It now accepts the file itself as multipart
form data (field ``file``), like /ocr. The response no longer includes a
``raw_text`` excerpt of the student's first page.
"""
import logging

from fastapi import APIRouter, File, HTTPException, UploadFile

from app.services.ocr_service import (
    extract_page_text_with_status,
    process_file_to_images,
)
from app.utils.concurrency import run_heavy_sync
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
# Canonical form: DEPT/YY/NNNN  (dept letters / 2-digit year / 3-5 digit
# serial). Only a canonical matric is ever returned. There is deliberately
# no raw-candidate fallback: returning an unparsed line fragment would
# leak arbitrary first-page student text through this endpoint, so when
# no canonical matric is found the answer is simply None at confidence 0
# and the lecturer enters it manually.
def normalize_matric(raw: str) -> str | None:
    """Normalise one matric candidate to DEPT/YY/NNNN, or None."""
    return _canonical_normalize(raw)


def extract_matric(text: str) -> str | None:
    return _canonical_extract(text)


def _extract_identity_sync(file_bytes: bytes, filename: str) -> dict:
    pages = process_file_to_images(file_bytes, filename, max_pages=1)
    if not pages:
        return {"matric": None, "confidence": 0, "needs_review": True}
    page_text, status = extract_page_text_with_status(pages[0])
    # A non-"stop" finish_reason (or any OCR failure/truncation) means
    # the page text is partial: never trust a matric read from it.
    if status["failed"] or status["truncated"]:
        return {"matric": None, "confidence": 0, "needs_review": True}
    matric = extract_matric(page_text)
    confidence = 85 if is_valid_matric(matric) else 0
    return {"matric": matric, "confidence": confidence,
            "needs_review": not is_valid_matric(matric)}


@router.post("/extract-identity")
async def extract_identity(file: UploadFile = File(...)):
    contents = await read_upload_capped(file)
    try:
        kind = await run_heavy_sync(validate_document, contents)
    except InvalidUpload as exc:
        raise HTTPException(
            status_code=getattr(exc, "status_code", 400), detail=str(exc))
    try:
        return await run_heavy_sync(
            _extract_identity_sync, contents, safe_filename(kind)
        )
    except ProviderUnavailable:
        raise HTTPException(status_code=503, detail="OCR provider unavailable")
    except InvalidUpload as exc:
        raise HTTPException(
            status_code=getattr(exc, "status_code", 400), detail=str(exc))
    except Exception as exc:
        # Retryable server failure, not a 200 the caller could persist
        # as "no matric on this script".
        logger.error("identity_extraction_failed type=%s", type(exc).__name__)
        raise HTTPException(
            status_code=503, detail="Identity extraction unavailable")
