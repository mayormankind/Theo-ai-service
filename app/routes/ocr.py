# src/ai-service/app/routes/ocr.py
"""OCR upload endpoint.

The former POST /ocr-from-url endpoint was removed: accepting a caller-
supplied URL made this service an SSRF oracle (private/loopback/metadata
addresses, redirects, unbounded downloads). Callers send the file bytes
they already hold as multipart form data instead. No endpoint in this
service fetches a caller-supplied URL.
"""
import logging

from fastapi import APIRouter, File, HTTPException, UploadFile

from app.services.ocr_service import extract_text_hybrid
from app.utils.concurrency import run_heavy_sync
from app.services.provider import ProviderUnavailable
from app.utils.uploads import InvalidUpload, read_upload_capped, safe_filename, validate_document

logger = logging.getLogger("theograder.ai_service")
router = APIRouter()


@router.post("/ocr")
async def ocr_endpoint(file: UploadFile = File(...)):
    """Accepts an image or PDF upload and returns extracted raw text."""
    contents = await read_upload_capped(file)
    try:
        kind = await run_heavy_sync(validate_document, contents)
    except InvalidUpload as exc:
        raise HTTPException(
            status_code=getattr(exc, "status_code", 400), detail=str(exc))
    try:
        return await run_heavy_sync(
            extract_text_hybrid, contents, safe_filename(kind)
        )
    except ProviderUnavailable:
        raise HTTPException(status_code=503, detail="OCR provider unavailable")
    except InvalidUpload as exc:
        raise HTTPException(
            status_code=getattr(exc, "status_code", 400), detail=str(exc))
    except Exception as exc:
        logger.error("ocr_failed type=%s", type(exc).__name__)
        raise HTTPException(status_code=500, detail="OCR processing failed")
