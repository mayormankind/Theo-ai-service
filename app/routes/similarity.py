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
    """
    student_answer = (req.student_answer or "").strip()
    clean_rubrics = [rp.strip() for rp in req.rubric]
    if not clean_rubrics:
        return {"similarities": []}
    try:
        student_emb = (await run_heavy_sync(get_embeddings, [student_answer]))[0]
        rubric_embs = await run_heavy_sync(get_embeddings, clean_rubrics)
    except EmbeddingError:
        raise HTTPException(status_code=503, detail="Embedding provider unavailable")
    similarities = calculate_similarity(student_emb, rubric_embs)
    truncated = sum(
        1 for text in [student_answer, *clean_rubrics]
        if len(text) > MAX_EMBEDDING_CHARS)
    return {
        "similarities": similarities,
        # Explicit, never silent: inputs over the embedding cap were
        # scored on their prefix only.
        "truncated_inputs": truncated,
        "needs_review": bool(truncated),
    }
