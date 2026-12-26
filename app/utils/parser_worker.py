"""Subprocess worker for untrusted document parsing.

Run as ``python -m app.utils.parser_worker`` by app/utils/parser_sandbox.
Resource limits are applied before any parser library is imported, the
environment carries no secrets (the parent builds a minimal one), and
the protocol is one JSON header line + raw payload on stdin, one JSON
object on stdout. Nothing here logs document content.
"""
from __future__ import annotations

import base64
import io
import json
import os
import sys

MAX_PDF_PAGES = 30
MAX_IMAGE_DIMENSION = 10000
MAX_IMAGE_PIXELS = 40_000_000
MAX_PDF_OBJECTS = 20_000
# Compressed content-stream budget: checked from stream dictionaries
# before any text extraction expands them.
MAX_PDF_CONTENT_STREAM_BYTES = 10 * 1024 * 1024
MAX_SANITIZED_IMAGE_BYTES = 25 * 1024 * 1024


def _apply_rlimits() -> None:
    try:
        import resource
    except ImportError:
        return
    cpu = int(os.getenv("PARSER_CPU_SECONDS", "25"))
    mem_mb = int(os.getenv("PARSER_MEMORY_MB", "1024"))
    limits = [
        (resource.RLIMIT_CPU, (cpu, cpu + 5)),
        (resource.RLIMIT_AS, (mem_mb * 1024 * 1024, mem_mb * 1024 * 1024)),
        (resource.RLIMIT_FSIZE, (0, 0)),
        (resource.RLIMIT_NOFILE, (64, 64)),
    ]
    for which, value in limits:
        try:
            resource.setrlimit(which, value)
        except (ValueError, OSError):
            pass


class WorkerError(Exception):
    pass


def _pdf_reader(data: bytes):
    import pypdf

    try:
        reader = pypdf.PdfReader(io.BytesIO(data))
    except Exception:
        raise WorkerError("Could not read the PDF file.") from None
    if reader.is_encrypted:
        raise WorkerError("Encrypted PDFs are not supported.")
    # Object-count cap: a tiny file can declare a huge xref/object graph
    # that page-tree walking would expand in memory.
    try:
        objects = sum(len(section) for section in reader.xref.values())
    except Exception:
        objects = 0
    if objects > MAX_PDF_OBJECTS:
        raise WorkerError("Could not read the PDF file.")
    return reader


def _check_content_streams(reader, pages) -> None:
    """Bound total compressed content-stream size from the stream
    dictionaries before extract_text() decompresses anything."""
    total = 0
    for page in pages:
        try:
            contents = page.get("/Contents")
            if contents is None:
                continue
            obj = contents.get_object()
            streams = obj if isinstance(obj, list) else [obj]
            for stream in streams:
                stream = stream.get_object()
                length = stream.get("/Length")
                if isinstance(length, int) and length > 0:
                    total += length
                    if total > MAX_PDF_CONTENT_STREAM_BYTES:
                        raise WorkerError("Could not read the PDF file.")
        except WorkerError:
            raise
        except Exception:
            continue  # extraction itself will fail safely if unreadable


def op_pdf_page_count(data: bytes, args: dict) -> dict:
    reader = _pdf_reader(data)
    try:
        pages = len(reader.pages)
    except Exception:
        raise WorkerError("Could not read the PDF file.") from None
    return {"pages": pages}


def op_pdf_geometry(data: bytes, args: dict) -> dict:
    reader = _pdf_reader(data)
    last_page = max(1, min(int(args.get("last_page", MAX_PDF_PAGES)),
                           MAX_PDF_PAGES))
    try:
        pages = reader.pages[:last_page]
        _check_content_streams(reader, pages)
        geometry = []
        for page in pages:
            width_in = float(page.mediabox.width) / 72.0
            height_in = float(page.mediabox.height) / 72.0
            if width_in <= 0 or height_in <= 0:
                raise WorkerError("Could not read the PDF file.")
            geometry.append([width_in, height_in])
    except WorkerError:
        raise
    except Exception:
        raise WorkerError("Could not read the PDF file.") from None
    return {"geometry": geometry}


def op_pdf_text(data: bytes, args: dict) -> dict:
    max_chars = max(1, min(int(args.get("max_chars", 50_000)), 200_000))
    reader = _pdf_reader(data)
    try:
        pages = reader.pages
        if len(pages) > MAX_PDF_PAGES:
            raise WorkerError(
                f"PDF has too many pages (maximum {MAX_PDF_PAGES}).")
        _check_content_streams(reader, pages)
        chunks = []
        total = 0
        for page in pages:
            text = page.extract_text() or ""
            # A single page's expansion is contained by this process's
            # rlimits; check its size immediately and never accumulate
            # past the cap.
            if len(text) > max_chars:
                text = text[:max_chars]
            chunks.append(text)
            total += len(text)
            if total >= max_chars:
                break
        return {"text": "\n".join(chunks)[:max_chars]}
    except WorkerError:
        raise
    except Exception:
        raise WorkerError("Could not read the PDF file.") from None


def _open_image(data: bytes):
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS
    try:
        img = Image.open(io.BytesIO(data))
        width, height = img.size
        if width > MAX_IMAGE_DIMENSION or height > MAX_IMAGE_DIMENSION:
            raise WorkerError("Image dimensions are too large.")
        if width * height > MAX_IMAGE_PIXELS:
            raise WorkerError("Image has too many pixels.")
        if getattr(img, "n_frames", 1) > 1:
            raise WorkerError("Animated images are not supported.")
        return img
    except WorkerError:
        raise
    except Exception:
        raise WorkerError("Could not read the image file.") from None


def op_validate_image(data: bytes, args: dict) -> dict:
    img = _open_image(data)
    try:
        width, height = img.size
        fmt = (img.format or "").lower()
        img.verify()
        return {"width": width, "height": height, "format": fmt}
    except WorkerError:
        raise
    except Exception:
        raise WorkerError("Could not read the image file.") from None
    finally:
        img.close()


def op_sanitize_image(data: bytes, args: dict) -> dict:
    """Re-encode an image from decoded pixels only: EXIF (including GPS),
    ICC profiles, text chunks and any appended/polyglot payload do not
    survive. Orientation is applied to the pixels before stripping."""
    from PIL import Image, ImageOps

    img = _open_image(data)
    try:
        fmt = (img.format or "").lower()
        if fmt not in {"jpeg", "png", "webp"}:
            raise WorkerError("Could not read the image file.")
        img.load()
        img = ImageOps.exif_transpose(img)
        if fmt == "jpeg":
            if img.mode not in {"RGB", "L"}:
                background = Image.new("RGB", img.size, "white")
                if img.mode in {"RGBA", "LA", "P"}:
                    rgba = img.convert("RGBA")
                    background.paste(rgba, mask=rgba.split()[-1])
                    img = background
                else:
                    img = img.convert("RGB")
            save_kwargs = {"quality": 90}
            out_format = "JPEG"
        elif fmt == "png":
            if img.mode not in {"RGB", "RGBA", "L", "LA"}:
                img = img.convert("RGBA")
            save_kwargs = {}
            out_format = "PNG"
        else:
            if img.mode not in {"RGB", "RGBA"}:
                img = img.convert("RGBA")
            save_kwargs = {"quality": 90}
            out_format = "WEBP"
        buf = io.BytesIO()
        img.save(buf, format=out_format, **save_kwargs)
        encoded = buf.getvalue()
        if len(encoded) > MAX_SANITIZED_IMAGE_BYTES:
            raise WorkerError("Could not read the image file.")
        return {
            "format": fmt,
            "image_b64": base64.b64encode(encoded).decode("ascii"),
        }
    except WorkerError:
        raise
    except Exception:
        raise WorkerError("Could not read the image file.") from None
    finally:
        img.close()


_OPS = {
    "pdf_page_count": op_pdf_page_count,
    "pdf_geometry": op_pdf_geometry,
    "pdf_text": op_pdf_text,
    "validate_image": op_validate_image,
    "sanitize_image": op_sanitize_image,
}


def main() -> int:
    _apply_rlimits()
    header_line = sys.stdin.buffer.readline(8192)
    try:
        header = json.loads(header_line.decode("utf-8"))
        op = _OPS[header["op"]]
        args = header.get("args") or {}
    except Exception:
        sys.stdout.write(json.dumps({"ok": False, "error": "invalid"}))
        return 0
    data = sys.stdin.buffer.read()
    try:
        result = op(data, args)
        sys.stdout.write(json.dumps({"ok": True, "result": result}))
    except WorkerError as exc:
        sys.stdout.write(json.dumps({"ok": False, "error": str(exc)}))
    except MemoryError:
        sys.stdout.write(json.dumps(
            {"ok": False, "error": "Could not read the file."}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
