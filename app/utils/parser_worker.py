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
import math
import os
import sys

MAX_PDF_PAGES = 30
MAX_IMAGE_DIMENSION = 10000
# Joint memory budget (README "Instance sizing"): 12MP covers a
# 4000x3000 phone photo; decoded RGBA is 48MiB and the pixel rebuild
# below transiently holds ~3 copies, inside the 512MiB child cap.
MAX_IMAGE_PIXELS = 12_000_000
MAX_PDF_OBJECTS = 20_000
# Compressed content-stream budget: checked from stream dictionaries
# before any text extraction expands them.
MAX_PDF_CONTENT_STREAM_BYTES = 10 * 1024 * 1024
MAX_SANITIZED_IMAGE_BYTES = 16 * 1024 * 1024
# PDF page geometry budget. pdftoppm renders the CropBox (falling back
# to MediaBox), so both boxes must be budgeted: a small MediaBox with a
# huge CropBox must not bypass the pixel cap. 50in/side matches the
# parent dimension cap (10000px at 200dpi); area is capped so even at
# the minimum render dpi the raster stays within the page pixel budget.
MAX_PAGE_DIMENSION_IN = 50.0
MAX_PAGE_AREA_SQIN = 2500.0
MAX_RENDER_PIXELS = 9_000_000
# A parser needs no children at all. RLIMIT_NPROC is per real UID, so
# this also fails fork() when the UID already runs many tasks; the
# parser itself never forks, so a low value is safe for it and stops a
# compromised parser from fork-bombing the instance.
MAX_CHILD_PROCESSES = 64


def _clamped_env_int(name: str, default: int, minimum: int, maximum: int) -> int:
    try:
        return max(minimum, min(int(os.getenv(name, "")), maximum))
    except ValueError:
        return default


def _apply_rlimits() -> None:
    try:
        os.umask(0o077)  # nothing this child creates is world-readable
    except Exception:
        pass
    # Non-dumpable + no-new-privs first: same-UID children must not be
    # able to ptrace each other/the parent or gain privileges via exec.
    try:
        import ctypes

        libc = ctypes.CDLL(None, use_errno=True)
        libc.prctl(4, 0, 0, 0, 0)    # PR_SET_DUMPABLE
        libc.prctl(38, 1, 0, 0, 0)   # PR_SET_NO_NEW_PRIVS
    except Exception:
        pass
    try:
        import resource
    except ImportError:
        return
    cpu = _clamped_env_int("PARSER_CPU_SECONDS", 25, 1, 180)
    mem_mb = _clamped_env_int("PARSER_MEMORY_MB", 512, 128, 512)
    limits = [
        (resource.RLIMIT_CPU, (cpu, cpu + 5)),
        (resource.RLIMIT_AS, (mem_mb * 1024 * 1024, mem_mb * 1024 * 1024)),
        (resource.RLIMIT_FSIZE, (0, 0)),
        (resource.RLIMIT_NOFILE, (64, 64)),
        (resource.RLIMIT_CORE, (0, 0)),
    ]
    if hasattr(resource, "RLIMIT_NPROC"):
        limits.append(
            (resource.RLIMIT_NPROC, (MAX_CHILD_PROCESSES, MAX_CHILD_PROCESSES)))
    for which, value in limits:
        try:
            resource.setrlimit(which, value)
        except (ValueError, OSError):
            pass


class WorkerError(Exception):
    """Caller-safe worker refusal. ``retryable`` marks resource
    failures (memory/CPU) the parent maps to 503; the message itself
    must stay on the parent's allowlist either way."""

    def __init__(self, message: str, *, retryable: bool = False):
        super().__init__(message)
        self.retryable = retryable


def _pdf_reader(data: bytes):
    import pypdf

    try:
        reader = pypdf.PdfReader(io.BytesIO(data))
    except MemoryError:
        raise
    except Exception:
        raise WorkerError("Could not read the PDF file.") from None
    if reader.is_encrypted:
        raise WorkerError("Encrypted PDFs are not supported.")
    # Object-count cap: a tiny file can declare a huge xref/object graph
    # that page-tree walking would expand in memory.
    try:
        objects = sum(len(section) for section in reader.xref.values())
    except MemoryError:
        raise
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
        except MemoryError:
            raise
        except Exception:
            continue  # extraction itself will fail safely if unreadable


def op_pdf_page_count(data: bytes, args: dict) -> dict:
    reader = _pdf_reader(data)
    try:
        pages = len(reader.pages)
    except MemoryError:
        raise
    except Exception:
        raise WorkerError("Could not read the PDF file.") from None
    return {"pages": pages}


def _inherited(page, key: str):
    """Raw value for an inheritable page attribute, walking /Parent.

    /MediaBox, /CropBox and /Rotate are inheritable in the PDF page
    tree: a valid file may declare them only on a Pages node, and
    reading page.get() alone rejected such files (or budgeted the
    wrong box). Bounded walk with a cycle guard; the raw value is
    returned uninterpreted so NaN/huge boxes stay visible."""
    node = page
    seen = set()
    for _ in range(16):
        if node is None or id(node) in seen:
            return None
        seen.add(id(node))
        try:
            value = node.get(key)
        except MemoryError:
            raise
        except Exception:
            return None
        if value is not None:
            return value
        try:
            parent = node.get("/Parent")
            node = parent.get_object() if parent is not None else None
        except MemoryError:
            raise
        except Exception:
            return None
    return None


def _box_dimensions_in(page, key: str, user_unit: float = 1.0):
    """(width_in, height_in) for a raw PDF box array, or None if absent.

    Reads the raw (inherited) /MediaBox//CropBox array instead of
    pypdf's mediabox/cropbox properties: those silently fall back
    (cropbox -> mediabox) when a value fails to parse, which would
    hide a declared NaN/huge CropBox from the pixel budget while the
    renderer still sees it. NaN comparisons are all False, so finite
    checks come first here and again in the parent (defence in
    depth); a NaN box previously reached the parent's dpi maths as a
    500. /UserUnit scales the default user space, so it scales the
    budgeted size too."""
    raw = _inherited(page, key)
    if raw is None:
        return None
    values = []
    for item in raw.get_object():
        if hasattr(item, "get_object"):
            item = item.get_object()
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            # pypdf NumberObject/FloatObject subclass int/float; a
            # string/name element is a malformed box, not a size.
            try:
                item = float(item)
            except MemoryError:
                raise
            except Exception:
                raise WorkerError("Could not read the PDF file.") from None
        values.append(float(item))
    if len(values) != 4 or not all(math.isfinite(v) for v in values):
        raise WorkerError("Could not read the PDF file.")
    width_in = abs(values[2] - values[0]) * user_unit / 72.0
    height_in = abs(values[3] - values[1]) * user_unit / 72.0
    if not (math.isfinite(width_in) and math.isfinite(height_in)):
        raise WorkerError("Could not read the PDF file.")
    if width_in <= 0 or height_in <= 0:
        raise WorkerError("Could not read the PDF file.")
    if width_in > MAX_PAGE_DIMENSION_IN or height_in > MAX_PAGE_DIMENSION_IN:
        raise WorkerError("PDF page size is too large.")
    return width_in, height_in


def _user_unit(page) -> float:
    raw = page.get("/UserUnit")
    if raw is None:
        return 1.0
    try:
        if hasattr(raw, "get_object"):
            raw = raw.get_object()
        value = float(raw)
    except MemoryError:
        raise
    except Exception:
        raise WorkerError("Could not read the PDF file.") from None
    if not math.isfinite(value) or value <= 0 or value > 1000:
        raise WorkerError("Could not read the PDF file.")
    return value


def op_pdf_geometry(data: bytes, args: dict) -> dict:
    reader = _pdf_reader(data)
    last_page = max(1, min(int(args.get("last_page", MAX_PDF_PAGES)),
                           MAX_PDF_PAGES))
    try:
        pages = reader.pages[:last_page]
        _check_content_streams(reader, pages)
        geometry = []
        for page in pages:
            # Budget BOTH boxes and take the larger dimension each way:
            # the renderer uses CropBox, other tools MediaBox, and a
            # mismatch must not smuggle an oversized raster past the cap.
            user_unit = _user_unit(page)
            media = _box_dimensions_in(page, "/MediaBox", user_unit)
            if media is None:
                raise WorkerError("Could not read the PDF file.")
            media_w, media_h = media
            crop = _box_dimensions_in(page, "/CropBox", user_unit)
            crop_w, crop_h = crop if crop is not None else media
            width_in = max(media_w, crop_w)
            height_in = max(media_h, crop_h)
            try:
                raw_rotation = _inherited(page, "/Rotate")
                if hasattr(raw_rotation, "get_object"):
                    raw_rotation = raw_rotation.get_object()
                rotation = float(raw_rotation or 0) % 360
                if not math.isfinite(rotation):
                    raise ValueError("rotation")
            except WorkerError:
                raise
            except MemoryError:
                raise
            except Exception:
                raise WorkerError("Could not read the PDF file.") from None
            if rotation in (90, 270):
                width_in, height_in = height_in, width_in
            elif rotation not in (0, 180):
                # Non-right-angle rotation: budget the axis-aligned
                # bounding box the renderer would produce.
                radians = math.radians(rotation)
                cos_r, sin_r = abs(math.cos(radians)), abs(math.sin(radians))
                width_in, height_in = (
                    width_in * cos_r + height_in * sin_r,
                    width_in * sin_r + height_in * cos_r,
                )
                if (width_in > MAX_PAGE_DIMENSION_IN
                        or height_in > MAX_PAGE_DIMENSION_IN):
                    raise WorkerError("PDF page size is too large.")
            if width_in * height_in > MAX_PAGE_AREA_SQIN:
                raise WorkerError("PDF page size is too large.")
            geometry.append([width_in, height_in])
    except WorkerError:
        raise
    except MemoryError:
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
        truncated = False
        for page in pages:
            text = page.extract_text() or ""
            # A single page's expansion is contained by this process's
            # rlimits; check its size immediately and never accumulate
            # past the cap. Truncation is reported, never silent.
            if total + len(text) > max_chars:
                truncated = True
                text = text[:max(0, max_chars - total)]
            chunks.append(text)
            total += len(text)
            if truncated:
                break
        return {"text": "\n".join(chunks)[:max_chars],
                "truncated": truncated}
    except WorkerError:
        raise
    except MemoryError:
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
    except MemoryError:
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
    except MemoryError:
        raise
    except Exception:
        raise WorkerError("Could not read the image file.") from None
    finally:
        img.close()


def _rebuild_from_pixels(img):
    """A brand-new image holding only decoded pixels.

    Saving the decoded image object directly is NOT metadata stripping:
    Pillow carries ``img.info`` into the encoder, so a JPEG comment and
    a PNG ICC profile survived re-encode (round-5 probe). ``frombytes``
    on the raw pixel buffer gives an image with empty info: no EXIF,
    GPS, ICC, comment, text chunks, XMP or appended payload can ride
    along, for any format. Callers convert to the target mode first
    and close the source promptly to bound the transient copies."""
    from PIL import Image

    rebuilt = Image.frombytes(img.mode, img.size, img.tobytes())
    rebuilt.info.clear()
    return rebuilt


def op_sanitize_image(data: bytes, args: dict) -> dict:
    """Re-encode an image rebuilt from decoded pixels only: EXIF
    (including GPS), ICC profiles, JPEG comments, PNG text chunks, XMP
    and any appended/polyglot payload do not survive. Orientation is
    applied to the pixels before the rebuild."""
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
        rebuilt = _rebuild_from_pixels(img)
        img.close()
        img = rebuilt
        buf = io.BytesIO()
        # Explicit empty metadata as defence in depth on top of the
        # pixel rebuild (encoder defaults must never resurrect info).
        if out_format == "JPEG":
            save_kwargs.update(exif=b"", icc_profile=None, comment=b"")
        elif out_format == "PNG":
            save_kwargs.update(icc_profile=None)
        else:
            save_kwargs.update(exif=b"", icc_profile=None, xmp=b"")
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
    except MemoryError:
        raise
    except Exception:
        raise WorkerError("Could not read the image file.") from None
    finally:
        img.close()


def op_png_to_jpeg(data: bytes, args: dict) -> dict:
    """Convert a poppler-rendered PNG page to JPEG inside the sandbox.

    The PNG bytes come from pdftoppm rendering an attacker PDF, so they
    are still untrusted parser input; Pillow must not decode them in the
    parent process holding the secrets."""
    from PIL import Image

    max_pixels = max(1, min(int(args.get("max_pixels", MAX_RENDER_PIXELS)),
                            MAX_RENDER_PIXELS))
    Image.MAX_IMAGE_PIXELS = max_pixels
    try:
        with Image.open(io.BytesIO(data)) as img:
            if (img.format or "").lower() != "png":
                raise WorkerError("Could not read the PDF file.")
            width, height = img.size
            if width <= 0 or height <= 0 or width * height > max_pixels:
                raise WorkerError("PDF page image is too large.")
            if getattr(img, "n_frames", 1) > 1:
                raise WorkerError("Could not read the PDF file.")
            img.load()
            rgb = img.convert("RGB")
            rebuilt = _rebuild_from_pixels(rgb)
            rgb.close()
            buf = io.BytesIO()
            rebuilt.save(buf, format="JPEG", quality=88,
                         exif=b"", icc_profile=None, comment=b"")
            rebuilt.close()
            encoded = buf.getvalue()
            if not encoded or len(encoded) > MAX_SANITIZED_IMAGE_BYTES:
                raise WorkerError("Could not read the PDF file.")
            return {
                "format": "jpeg",
                "width": width,
                "height": height,
                "image_b64": base64.b64encode(encoded).decode("ascii"),
            }
    except WorkerError:
        raise
    except MemoryError:
        raise
    except Exception:
        raise WorkerError("Could not read the PDF file.") from None


_OPS = {
    "pdf_page_count": op_pdf_page_count,
    "pdf_geometry": op_pdf_geometry,
    "pdf_text": op_pdf_text,
    "validate_image": op_validate_image,
    "sanitize_image": op_sanitize_image,
    "png_to_jpeg": op_png_to_jpeg,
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
        sys.stdout.write(json.dumps({
            "ok": False, "error": str(exc),
            "retryable": bool(getattr(exc, "retryable", False)),
        }))
    except MemoryError:
        # Resource failure under the rlimits: retryable 503 upstream,
        # never a 400 verdict on the upload.
        sys.stdout.write(json.dumps({
            "ok": False, "error": "Could not read the file.",
            "retryable": True,
        }))
    except Exception:
        # Unexpected worker bug: generic retryable reply with no raw
        # exception/document text, instead of a crash with no reply.
        sys.stdout.write(json.dumps({
            "ok": False, "error": "Could not read the file.",
            "retryable": True,
        }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
