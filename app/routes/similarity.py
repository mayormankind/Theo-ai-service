# src/ai-service/app/routes/similarity.py
from fastapi import APIRouter, HTTPException
from fastapi.concurrency import run_in_threadpool

from app.models.request_models import SimilarityRequest
from app.services.embedding_service import get_embeddings
from app.services.embeddings import EmbeddingError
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
        student_emb = (await run_in_threadpool(get_embeddings, [student_answer]))[0]
        rubric_embs = await run_in_threadpool(get_embeddings, clean_rubrics)
    except EmbeddingError:
        raise HTTPException(status_code=503, detail="Embedding provider unavailable")
    similarities = calculate_similarity(student_emb, rubric_embs)
    return {"similarities": similarities}
