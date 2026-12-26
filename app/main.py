# src/ai-service/app/main.py
"""TheoGrader AI service entry point.

Server-to-server only: the TheoGrader Next.js server is the sole caller and
authenticates with the ``x-theograder-ai-secret`` shared-secret header (see
app/security.py). There is no browser CORS by default; if FRONTEND_ORIGIN is
set to one exact HTTPS origin, CORS is enabled for that origin only, without
credentials. API docs/OpenAPI are disabled unless ENABLE_API_DOCS=1 outside
production.
"""
import logging

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

load_dotenv()

# Parent process must be non-dumpable before any parser/render child is
# spawned: children share this UID, and dumpable=1 would let a
# compromised parser ptrace this process or read /proc/self/environ
# equivalents for the parent and recover the secrets. See
# app/utils/parser_sandbox.py and the README residual note.
from app.utils.parser_sandbox import ensure_parent_non_dumpable

ensure_parent_non_dumpable()

from app.models.request_models import SegmentRequest
from app.models.response_models import SegmentResponse, SegmentationWarning
from app.utils.concurrency import run_heavy_sync
from app.routes import grading, ocr, rubric_extraction, similarity
from app.routes.identity import router as identity_router
from app.security import (
    SecurityMiddleware,
    docs_enabled,
    proxy_config_valid,
    safe_path_label,
)
from app.services.segmentation_service import (
    SegmentationError,
    segment_answers_with_warnings,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("theograder.ai_service")

_docs = docs_enabled()
app = FastAPI(
    title="Intelligent Assessment System API",
    description="Automated Grading of Theoretical Examination Scripts in Nigerian Universities. Uses GPT-4o-mini Vision for handwritten text extraction and OpenAI text-embedding-3-small for semantic similarity scoring.",
    version="1.0.0",
    docs_url="/docs" if _docs else None,
    redoc_url="/redoc" if _docs else None,
    openapi_url="/openapi.json" if _docs else None,
)


@app.exception_handler(RequestValidationError)
async def validation_handler(request: Request, exc: RequestValidationError):
    # FastAPI's default echoes submitted input, which here is student/rubric
    # text. Return a generic body instead.
    return JSONResponse(status_code=422, content={"detail": "Invalid request"})


@app.exception_handler(Exception)
async def unhandled_handler(request: Request, exc: Exception):
    # Never leak tracebacks, provider messages or submitted content.
    logger.error("unhandled_error type=%s path=%s", type(exc).__name__,
                 safe_path_label(request.url.path))
    return JSONResponse(status_code=500, content={"detail": "Internal server error"})


# Security is the outermost (only) middleware: it also answers CORS
# preflight for the one configured origin, inside the unauthenticated
# rate bucket, so preflight cannot bypass rate limiting. Actual
# requests still need the secret; CORS never authenticates.
app.add_middleware(SecurityMiddleware)

if not proxy_config_valid():
    logger.error(
        "proxy_config_invalid: TRUST_PROXY_HEADERS is set without valid "
        "TRUSTED_PROXY_CIDRS; forwarded headers will be ignored")

app.include_router(ocr.router, tags=["OCR"])
app.include_router(similarity.router, tags=["Similarity"])
app.include_router(grading.router, tags=["Grading Pipeline"])
app.include_router(rubric_extraction.router, tags=["Rubric Extraction"])
app.include_router(identity_router, tags=["Identity"])


@app.get("/", tags=["Health"])
def health_check():
    return {"ok": True}


@app.api_route("/health", methods=["GET", "HEAD"], tags=["Health"])
def health():
    # Minimal and unauthenticated for the platform health check. Reveals
    # nothing about configuration, providers or data.
    return {"ok": True}


@app.post("/segment", tags=["Segmentation"])
async def segment_endpoint(req: SegmentRequest):
    """
    Receives raw text and segments it into structured answers.

    Pass ``expected_labels`` (the rubric's question labels) to get rubric-aware
    segmentation, which is far more accurate and fully deterministic.

    Response contract: by default the bare ``{label: answer}`` dict
    existing consumers parse. With ``include_warnings: true`` the
    response is ``{segments, segmentation_warnings, needs_review}``
    (see SegmentResponse): every excess/unassigned unnumbered heading
    appears as its own warning and ``needs_review`` is True whenever
    any warning exists. Callers that persist results should request
    warnings (or use /grade, which always returns them) and must not
    treat a bare-dict response as proof the split was clean.
    """
    try:
        segments, warnings = await run_heavy_sync(
            segment_answers_with_warnings, req.raw_text,
            expected_labels=req.expected_labels,
        )
    except SegmentationError:
        # Never return an uncategorised blob as if it were answers, and never
        # echo internal/provider detail to the caller.
        raise HTTPException(status_code=503, detail="Segmentation unavailable")
    if not req.include_warnings:
        return segments
    return SegmentResponse(
        segments=segments,
        segmentation_warnings=[
            SegmentationWarning(**warning) for warning in warnings
        ],
        needs_review=bool(warnings),
    )
