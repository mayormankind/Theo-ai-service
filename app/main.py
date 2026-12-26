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
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

load_dotenv()

from app.models.request_models import SegmentRequest
from app.routes import grading, ocr, rubric_extraction, similarity
from app.routes.identity import router as identity_router
from app.security import (
    SECRET_HEADER,
    SecurityMiddleware,
    allowed_frontend_origin,
    docs_enabled,
)
from app.services.segmentation_service import SegmentationError, segment_answers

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
    logger.error("unhandled_error type=%s path=%s", type(exc).__name__, request.url.path)
    return JSONResponse(status_code=500, content={"detail": "Internal server error"})


# Added first = innermost. CORS (if configured) wraps it so preflight
# requests are answered before auth; actual requests still need the secret.
app.add_middleware(SecurityMiddleware)

_origin = allowed_frontend_origin()
if _origin:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[_origin],
        allow_credentials=False,
        allow_methods=["GET", "HEAD", "POST", "OPTIONS"],
        allow_headers=["Content-Type", SECRET_HEADER],
        max_age=600,
    )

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
    """
    try:
        segments = await run_in_threadpool(
            segment_answers, req.raw_text, expected_labels=req.expected_labels
        )
    except SegmentationError:
        # Never return an uncategorised blob as if it were answers, and never
        # echo internal/provider detail to the caller.
        raise HTTPException(status_code=503, detail="Segmentation unavailable")
    return segments
