"""Bounded upload reading and content sniffing.

Filenames and Content-Type headers are caller-controlled and are never
trusted: the file kind is decided from magic bytes, images are decoded far
enough to enforce dimension/pixel caps, and PDFs are page-counted before
any rendering happens.
"""
from __future__ import annotations

import io
import logging
import os

from fastapi import HTTPException, UploadFile

from app.security import max_file_bytes

logger = logging.getLogger("theograder.ai_service")

MAX_PDF_PAGES = 30
MAX_IMAGE_DIMENSION = 10000
MAX_IMAGE_PIXELS = 40_000_000

_KIND_BY_MAGIC = (
    (b"%PDF-", "pdf"),
    (b"\xff\xd8\xff", "jpeg"),
    (b"\x89PNG\r\n\x1a\n", "png"),
)


class InvalidUpload(ValueError):
    """Caller supplied a file we will not process. Message is safe to show."""


def sniff_kind(data: bytes) -> str | None:
    for magic, kind in _KIND_BY_MAGIC:
        if data.startswith(magic):
            return kind
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "webp"
    return None


async def read_upload_capped(file: UploadFile) -> bytes:
    """Stream the upload in chunks and stop at the byte cap instead of
    reading an unbounded body into memory first."""
    cap = max_file_bytes()
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await file.read(1024 * 1024)
        if not chunk:
            break
        total += len(chunk)
        if total > cap:
            raise HTTPException(status_code=413, detail="File too large")
        chunks.append(chunk)
    data = b"".join(chunks)
    if not data:
        raise HTTPException(status_code=400, detail="Empty file")
    return data


def validate_document(data: bytes, *, allowed: tuple[str, ...] = ("pdf", "jpeg", "png", "webp")) -> str:
    """Return the sniffed kind or raise InvalidUpload. Enforces image
    dimension/pixel caps and the PDF page cap."""
    kind = sniff_kind(data)
    if kind is None or kind not in allowed:
        raise InvalidUpload("Unsupported file type. Upload a PDF, JPG, PNG or WebP file.")
    if kind == "pdf":
        pages = pdf_page_count(data)
        if pages > MAX_PDF_PAGES:
            raise InvalidUpload(f"PDF has too many pages (maximum {MAX_PDF_PAGES}).")
    else:
        validate_image(data)
    return kind


def pdf_page_count(data: bytes) -> int:
    import PyPDF2

    try:
        reader = PyPDF2.PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            raise InvalidUpload("Encrypted PDFs are not supported.")
        return len(reader.pages)
    except InvalidUpload:
        raise
    except Exception:
        raise InvalidUpload("Could not read the PDF file.") from None


def validate_image(data: bytes) -> tuple[int, int]:
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS
    try:
        with Image.open(io.BytesIO(data)) as img:
            width, height = img.size
            if width > MAX_IMAGE_DIMENSION or height > MAX_IMAGE_DIMENSION:
                raise InvalidUpload("Image dimensions are too large.")
            if width * height > MAX_IMAGE_PIXELS:
                raise InvalidUpload("Image has too many pixels.")
            img.verify()
        return width, height
    except InvalidUpload:
        raise
    except Exception:
        raise InvalidUpload("Could not read the image file.") from None


def safe_filename(kind: str) -> str:
    """Internal filename derived from the sniffed kind only; the caller's
    filename is never used for type decisions or logged."""
    return f"upload.{'jpg' if kind == 'jpeg' else kind}"
