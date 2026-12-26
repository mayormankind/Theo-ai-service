# src/ai-service/app/routes/similarity.py
from fastapi import APIRouter, HTTPException

from app.models.request_models import SimilarityRequest
from app.utils.concurrency import run_heavy_sync
from app.services.embedding_service import get_embeddings
from app.services.embeddings import MAX_EMBEDDING_CHARS, EmbeddingError
from app.services.scoring_service import calculate_similarity

router = APIRouter()


@router.post("/similarity")
async def similarity_endpoint(req: SimilarityRequest):
    """
    Calculates cosine similarity between a student's answer and rubric points.

    Embeddings are computed on the raw (only whitespace-trimmed) text,
    identically to the /grade pipeline, so the two endpoints always agree.
    Empty answer/rubric inputs are explicit needs-review zeros, never a
    provider call on "" and never a silent clean 0.0.
    """
    student_answer = (req.student_answer or "").strip()
    clean_rubrics = [rp.strip() for rp in req.rubric]
    truncated = sum(
        1 for text in [student_answer, *clean_rubrics]
        if len(text) > MAX_EMBEDDING_CHARS)
    empty_inputs = (
        (0 if student_answer else 1)
        + (1 if not clean_rubrics else 0)
        + sum(1 for rp in clean_rubrics if not rp))
    if not clean_rubrics or empty_inputs:
        return {
            "similarities": [0.0] * len(clean_rubrics),
            "truncated_inputs": truncated,
            "empty_inputs": empty_inputs,
            "needs_review": True,
        }
    try:
        # One combined batch, like /grade.
        combined = await run_heavy_sync(
            get_embeddings, [student_answer, *clean_rubrics])
        student_emb, rubric_embs = combined[0], combined[1:]
    except EmbeddingError:
        raise HTTPException(status_code=503, detail="Embedding provider unavailable")
    similarities = calculate_similarity(student_emb, rubric_embs)
    return {
        "similarities": similarities,
        # Explicit, never silent: inputs over the embedding cap were
        # scored on their prefix only.
        "truncated_inputs": truncated,
        "empty_inputs": 0,
        "needs_review": bool(truncated),
    }
