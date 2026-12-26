"""Bounded upload reading and content sniffing.

Filenames and Content-Type headers are caller-controlled and are never
trusted: the file kind is decided from magic bytes, and all parsing of
the untrusted bytes (PDF structure/text, image decode) happens in a
rlimited subprocess without secrets in its environment (see
app/utils/parser_sandbox.py). Images are re-encoded from decoded pixels
before they reach the provider, so EXIF/GPS metadata and appended
payloads never leave this service.
"""
from __future__ import annotations

import base64
import logging
import math

from fastapi import HTTPException, UploadFile

from app.security import max_file_bytes
from app.utils.parser_sandbox import ParserError, run_parser

logger = logging.getLogger("theograder.ai_service")

MAX_PDF_PAGES = 30
MAX_IMAGE_DIMENSION = 10000
# Joint memory budget: see README "Instance sizing" and
# app/utils/parser_worker.py (same cap enforced in the sandbox).
MAX_IMAGE_PIXELS = 12_000_000

_KIND_BY_MAGIC = (
    (b"%PDF-", "pdf"),
    (b"\xff\xd8\xff", "jpeg"),
    (b"\x89PNG\r\n\x1a\n", "png"),
)


class InvalidUpload(ValueError):
    """Caller supplied a file we will not process. Message is safe to show.

    ``status_code`` is 503 for retryable parser timeouts/resource
    failures and 400 for a genuinely unreadable upload."""

    def __init__(self, message: str, *, status_code: int = 400):
        super().__init__(message)
        self.status_code = status_code


def _from_parser_error(exc: ParserError) -> InvalidUpload:
    return InvalidUpload(
        str(exc), status_code=503 if getattr(exc, "retryable", False)
        else 400)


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
    dimension/pixel caps and the PDF page cap, in the parser sandbox."""
    kind = sniff_kind(data)
    if kind is None or kind not in allowed:
        raise InvalidUpload("Unsupported file type. Upload a PDF, JPG, PNG or WebP file.")
    if kind == "pdf":
        pages = pdf_page_count(data)
        if pages > MAX_PDF_PAGES:
            raise InvalidUpload(f"PDF has too many pages (maximum {MAX_PDF_PAGES}).")
    else:
        validate_image(data, expected_kind=kind)
    return kind


def pdf_page_count(data: bytes) -> int:
    try:
        result = run_parser("pdf_page_count", data)
        pages = result["pages"]
        if not isinstance(pages, int) or isinstance(pages, bool) or pages < 0:
            raise InvalidUpload("Could not read the PDF file.")
        return pages
    except ParserError as exc:
        raise _from_parser_error(exc) from None
    except InvalidUpload:
        raise
    except MemoryError:
        # Resource failure, not a verdict on the upload: retryable.
        raise InvalidUpload("Could not read the file.",
                            status_code=503) from None
    except Exception:
        raise InvalidUpload("Could not read the PDF file.") from None


def pdf_geometry(data: bytes, last_page: int) -> list:
    """[(width_in, height_in), ...] for the first ``last_page`` pages."""
    try:
        result = run_parser("pdf_geometry", data, {"last_page": last_page})
        geometry = []
        if not isinstance(result["geometry"], list) \
                or len(result["geometry"]) > MAX_PDF_PAGES:
            raise InvalidUpload("Could not read the PDF file.")
        for pair in result["geometry"]:
            width_in, height_in = float(pair[0]), float(pair[1])
            # NaN fails every <= comparison and previously reached the
            # dpi maths as a 500; reject non-finite/absurd geometry here
            # as well as in the sandbox worker.
            if not (math.isfinite(width_in) and math.isfinite(height_in)):
                raise InvalidUpload("Could not read the PDF file.")
            if width_in <= 0 or height_in <= 0 \
                    or width_in > 50 or height_in > 50 \
                    or width_in * height_in > 2500:
                raise InvalidUpload("PDF page size is too large.")
            geometry.append((width_in, height_in))
        return geometry
    except ParserError as exc:
        raise _from_parser_error(exc) from None
    except InvalidUpload:
        raise
    except MemoryError:
        # Resource failure, not a verdict on the upload: retryable.
        raise InvalidUpload("Could not read the file.",
                            status_code=503) from None
    except Exception:
        raise InvalidUpload("Could not read the PDF file.") from None


def pdf_text(data: bytes, max_chars: int) -> str:
    """Extracted PDF text, capped. Content-stream expansion is checked
    in the sandbox before extraction and contained by its rlimits."""
    try:
        result = run_parser("pdf_text", data, {"max_chars": max_chars})
        text = result["text"]
        if not isinstance(text, str):
            raise InvalidUpload("Could not read the PDF file.")
        if result.get("truncated") or len(text) > max_chars:
            # A truncated marking scheme would extract a partial
            # rubric silently; refuse instead.
            raise InvalidUpload(
                "The document text is too long to extract a rubric "
                "from; please split it or paste the text.")
        return text
    except ParserError as exc:
        raise _from_parser_error(exc) from None
    except InvalidUpload:
        raise
    except MemoryError:
        # Resource failure, not a verdict on the upload: retryable.
        raise InvalidUpload("Could not read the file.",
                            status_code=503) from None
    except Exception:
        raise InvalidUpload("Could not read the PDF file.") from None


def validate_image(data: bytes, expected_kind: str | None = None) -> tuple[int, int]:
    try:
        result = run_parser("validate_image", data)
        width, height = int(result["width"]), int(result["height"])
        fmt = result.get("format")
        # Magic bytes and the decoder must agree on the kind.
        if expected_kind is not None and fmt != expected_kind:
            raise InvalidUpload("Could not read the image file.")
        if width > MAX_IMAGE_DIMENSION or height > MAX_IMAGE_DIMENSION:
            raise InvalidUpload("Image dimensions are too large.")
        if width * height > MAX_IMAGE_PIXELS:
            raise InvalidUpload("Image has too many pixels.")
        return width, height
    except ParserError as exc:
        raise _from_parser_error(exc) from None
    except InvalidUpload:
        raise
    except MemoryError:
        # Resource failure, not a verdict on the upload: retryable.
        raise InvalidUpload("Could not read the file.",
                            status_code=503) from None
    except Exception:
        raise InvalidUpload("Could not read the image file.") from None


def sanitize_image(data: bytes, kind: str) -> bytes:
    """Re-encoded image bytes with EXIF/metadata stripped (sandbox)."""
    try:
        result = run_parser("sanitize_image", data)
        if result.get("format") != kind:
            raise InvalidUpload("Could not read the image file.")
        encoded = base64.b64decode(result["image_b64"], validate=True)
        if not encoded or sniff_kind(encoded) != kind:
            raise InvalidUpload("Could not read the image file.")
        return encoded
    except ParserError as exc:
        raise _from_parser_error(exc) from None
    except InvalidUpload:
        raise
    except MemoryError:
        # Resource failure, not a verdict on the upload: retryable.
        raise InvalidUpload("Could not read the file.",
                            status_code=503) from None
    except Exception:
        raise InvalidUpload("Could not read the image file.") from None


def safe_filename(kind: str) -> str:
    """Internal filename derived from the sniffed kind only; the caller's
    filename is never used for type decisions or logged."""
    return f"upload.{'jpg' if kind == 'jpeg' else kind}"
