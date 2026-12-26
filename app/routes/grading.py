# src/ai-service/app/routes/grading.py
from fastapi import APIRouter, UploadFile, File, Form, HTTPException
from typing import Optional, List
import json
import math
import re

from app.models.response_models import (
    GradeResponse,
    OcrWarning,
    QuestionResult,
    SegmentationWarning,
)
from app.services.ocr_service import extract_text_hybrid
from app.services.segmentation_service import (
    segment_answers_with_warnings,
    extract_attempted_labels,
    SegmentationError,
)
from app.services.embedding_service import get_embeddings
from app.services.embeddings import MAX_EMBEDDING_CHARS, EmbeddingError
from app.services.scoring_service import calculate_similarity, calculate_final_score
from app.services.provider import ProviderUnavailable
from app.utils.text_preprocessing import extract_student_id, clean_ocr_output
from app.utils.concurrency import run_heavy_sync
from app.utils.uploads import InvalidUpload, read_upload_capped, safe_filename, validate_document

router = APIRouter()

MAX_RUBRIC_JSON_CHARS = 500_000
MAX_EXTRACTED_TEXT_CHARS = 200_000
MAX_QUESTIONS = 50
MAX_POINTS_PER_QUESTION = 50
MAX_TOTAL_POINTS = 500
MAX_QUESTION_KEY_CHARS = 64
MAX_POINT_CHARS = 2_000

_QUESTION_PREFIX_RE = re.compile(r'^(?:question[ \t]{0,8}|q)', re.IGNORECASE)

# OCR warning allowlist. Only codes this service itself emits (see
# ocr_service) may pass through /grade, and the reason is always the
# canonical server text for the code/page -- never caller-supplied or
# provider/child text echoed back. A caller with its own local OCR
# warnings merges them itself; this endpoint does not launder
# arbitrary warning text into a persisted grade response.
_OCR_WARNING_REASONS = {
    "ocr_page_failed": (
        "OCR failed for {where}; that page was not transcribed and "
        "any answer on it is ungraded."),
    "ocr_page_truncated": (
        "OCR output for {where} was truncated; part of the page may "
        "be missing from the transcript."),
    "ocr_page_incomplete": (
        "OCR output for {where} was incomplete; the provider did not "
        "finish the page and part of it may be missing or refused."),
    "ocr_low_quality": (
        "OCR quality was flagged for lecturer review ({where}); the "
        "transcript may not faithfully represent the script."),
    "ocr_text_truncated": (
        "The OCR transcript exceeded the processing limit and was "
        "truncated; later answers may be missing."),
}


def _canonical_ocr_warning(code, page):
    """Allowlisted {code, page, reason} or None for an unknown code."""
    template = _OCR_WARNING_REASONS.get(code)
    if template is None:
        return None
    clean_page = (
        page if isinstance(page, int) and not isinstance(page, bool)
        and 0 < page <= 1000 else None)
    where = f"page {clean_page}" if clean_page else "at least one page"
    return {"code": code, "page": clean_page,
            "reason": template.format(where=where)}

def normalize_question_label(s: str) -> str:
    """
    Normalise a question label to a bare digit string for matching.
    e.g. "Question 1" → "1", "Q2b" → "2b", "2(a)" → "2a", "2." → "2"
    Only the leading 'question' or 'q' prefix is stripped, not every 'q'
    in the string (which would corrupt words like 'equal').
    """
    s = s.lower().strip()
    s = _QUESTION_PREFIX_RE.sub('', s)
    s = re.sub(r'[\s\.\(\)]', '', s)
    return s


def _clean_and_identify(text: str):
    """OCR cleanup + matric extraction in a worker thread: both scan
    up to 200k chars and must never run on the event loop."""
    raw_text = clean_ocr_output(text)
    return raw_text, extract_student_id(raw_text)


@router.post("/grade", response_model=GradeResponse)
async def grade_endpoint(
    rubric_str: str = Form(...),
    file: Optional[UploadFile] = File(None),
    extracted_text: Optional[str] = Form(None),
    ocr_warnings_str: Optional[str] = Form(None, alias="ocr_warnings"),
):
    # ``ocr_warnings`` (optional form field, JSON list as returned by
    # /ocr) lets a caller that OCR'd earlier pass those warnings
    # through instead of losing them between /ocr and /grade. It is
    # sanitised and merged with any warnings detected here; malformed
    # JSON is a 422, never silently dropped. Single-script pipeline.
    if len(rubric_str) > MAX_RUBRIC_JSON_CHARS:
        raise HTTPException(status_code=413, detail="Rubric is too large")
    if extracted_text is not None and len(extracted_text) > MAX_EXTRACTED_TEXT_CHARS:
        raise HTTPException(status_code=413, detail="Extracted text is too large")
    try:
        rubric_data = json.loads(rubric_str)
    except Exception:
        raise HTTPException(
            status_code=400, 
            detail="Invalid rubric JSON format"
        )

    # Refuse an ungradeable rubric instead of emitting silent zeros:
    # a question with no points, a non-positive weight or no positive
    # maximum can only score 0, which the frontend would persist over
    # a real previous result.
    if not isinstance(rubric_data, dict) or not rubric_data:
        raise HTTPException(status_code=422, detail="Rubric is empty")
    if len(rubric_data) > MAX_QUESTIONS:
        raise HTTPException(status_code=422, detail="Rubric has too many questions")
    seen_labels = set()
    total_points = 0
    for question_key, points in rubric_data.items():
        if not isinstance(question_key, str) or len(question_key) > MAX_QUESTION_KEY_CHARS:
            raise HTTPException(status_code=422, detail="Rubric question label is unusable")
        label = normalize_question_label(question_key)
        if not label or label in seen_labels:
            raise HTTPException(
                status_code=422,
                detail="Rubric question label is unusable or duplicated",
            )
        seen_labels.add(label)
        if not isinstance(points, list) or not points:
            raise HTTPException(
                status_code=422,
                detail="Rubric question has no marking points",
            )
        if len(points) > MAX_POINTS_PER_QUESTION:
            raise HTTPException(
                status_code=422,
                detail="Rubric question has too many marking points",
            )
        total_points += len(points)
        if total_points > MAX_TOTAL_POINTS:
            raise HTTPException(status_code=422, detail="Rubric has too many marking points")
        for item in points:
            if not isinstance(item, dict):
                raise HTTPException(status_code=422, detail="Rubric marking point is invalid")
            point_text = item.get('point', '')
            if not isinstance(point_text, str) or not point_text.strip():
                raise HTTPException(
                    status_code=422,
                    detail="Rubric question has an empty marking point",
                )
            if len(point_text) > MAX_POINT_CHARS:
                raise HTTPException(
                    status_code=422,
                    detail="Rubric marking point is too long",
                )
            weight = item.get('weight', 1.0)
            if (isinstance(weight, bool) or not isinstance(weight, (int, float))
                    or not math.isfinite(weight) or weight <= 0 or weight > 1000):
                raise HTTPException(
                    status_code=422,
                    detail="Rubric question has an invalid weight",
                )
            max_score = item.get('maxScore', 0)
            if (isinstance(max_score, bool)
                    or not isinstance(max_score, (int, float))
                    or not math.isfinite(max_score) or max_score < 0 or max_score > 10000):
                raise HTTPException(
                    status_code=422,
                    detail="Rubric question has an invalid maximum mark",
                )
        question_max = points[0].get(
            'questionMaxScore',
            sum(item.get('maxScore', 0) for item in points),
        )
        if (isinstance(question_max, bool)
                or not isinstance(question_max, (int, float))
                or not math.isfinite(question_max)
                or question_max <= 0 or question_max > 10000):
            raise HTTPException(
                status_code=422,
                detail="Rubric question has no positive maximum mark",
            )

    ocr_warnings = []
    if ocr_warnings_str:
        if len(ocr_warnings_str) > 50_000:
            raise HTTPException(status_code=413,
                                detail="OCR warnings are too large")
        try:
            supplied = json.loads(ocr_warnings_str)
        except Exception:
            raise HTTPException(status_code=422,
                                detail="Invalid OCR warnings")
        if not isinstance(supplied, list) or len(supplied) > 100:
            raise HTTPException(status_code=422,
                                detail="Invalid OCR warnings")
        for warning in supplied:
            if not isinstance(warning, dict):
                raise HTTPException(status_code=422,
                                    detail="Invalid OCR warnings")
            # Allowlist only: an unknown code is malformed input
            # (422, never silently dropped), and the supplied reason
            # is discarded in favour of the canonical server text.
            canonical = _canonical_ocr_warning(
                warning.get("code"), warning.get("page"))
            if canonical is None:
                raise HTTPException(status_code=422,
                                    detail="Invalid OCR warnings")
            ocr_warnings.append(canonical)
    # Use pre-extracted text if provided,
    # otherwise run OCR on the file
    if extracted_text and extracted_text.strip():
        # Text the caller OCR'd earlier can still carry our failure /
        # illegible markers; propagate them instead of grading clean.
        if "EXTRACTION FAILED" in extracted_text:
            ocr_warnings.append({
                "code": "ocr_page_failed", "page": None,
                "reason": "OCR failed for at least one page; that page "
                          "was not transcribed and any answer on it is "
                          "ungraded."})
        illegible = extracted_text.lower().count("[illegible]")
        if illegible:
            ocr_warnings.append({
                "code": "ocr_low_quality", "page": None,
                "reason": f"OCR marked {illegible} passage(s) illegible; "
                          "the transcript may not faithfully represent "
                          "the script."})
        raw_text, student_id = await run_heavy_sync(
            _clean_and_identify, extracted_text.strip())
    elif file:
        image_bytes = await read_upload_capped(file)
        try:
            kind = await run_heavy_sync(validate_document, image_bytes)
            ocr_result = await run_heavy_sync(
                extract_text_hybrid, image_bytes, safe_filename(kind)
            )
        except InvalidUpload as exc:
            raise HTTPException(
                status_code=getattr(exc, "status_code", 400),
                detail=str(exc))
        except ProviderUnavailable:
            raise HTTPException(status_code=503, detail="OCR provider unavailable")
        for warning in ocr_result.get("warnings") or []:
            # Same allowlist as supplied warnings: internal OCR
            # warnings are re-canonicalised so no raw child/provider
            # text can ride into the grade response.
            if isinstance(warning, dict):
                canonical = _canonical_ocr_warning(
                    warning.get("code"), warning.get("page"))
                if canonical is not None:
                    ocr_warnings.append(canonical)
        if (ocr_result.get("needs_review") or ocr_result.get("truncated")
                or ocr_result.get("warnings")) and not ocr_warnings:
            ocr_warnings.append({
                "code": "ocr_low_quality", "page": None,
                "reason": "OCR quality was flagged for lecturer review."})
        raw_text, student_id = await run_heavy_sync(
            _clean_and_identify, ocr_result.get("extracted_text", ""))
    else:
        raise HTTPException(
            status_code=400,
            detail="Either file or extracted_text required"
        )

    if not raw_text:
        # No usable transcript is a retryable failure, never an empty
        # grade the frontend could persist as zero.
        raise HTTPException(
            status_code=503,
            detail="No usable script text — script not graded",
        )

    from app.config.constants import (
        SIMILARITY_FULL, SIMILARITY_PARTIAL
    )

    # Step 2: Rubric-aware segmentation.
    # Passing the rubric's canonical labels makes segmentation deterministic and
    # stops answers from merging/fragmenting on unusual labelling styles.
    from app.models.request_models import sanitise_labels

    expected_labels = sanitise_labels(
        [normalize_question_label(k) for k in rubric_data.keys()])
    try:
        segmented_answers, segmentation_warnings = await run_heavy_sync(
            segment_answers_with_warnings, raw_text, expected_labels=expected_labels
        )
    except SegmentationError:
        # Retryable, and crucially not an all-zero grade: the frontend
        # keeps any previous result when it sees this 503.
        raise HTTPException(
            status_code=503,
            detail="Segmentation unavailable — script not graded",
        )

    # De-duplicate (supplied + detected may describe the same page).
    _seen_warnings = set()
    _deduped = []
    for _w in ocr_warnings:
        _key = (_w["code"], _w["page"], _w["reason"])
        if _key not in _seen_warnings:
            _seen_warnings.add(_key)
            _deduped.append(_w)
    ocr_warnings = _deduped[:100]

    # OCR truncation/failure/low-quality is whole-script: the page to
    # question mapping is unknown, so every question is needs_review
    # (via the whole-script warning path in _review_for) and the
    # warnings are also returned explicitly as ocr_warnings.
    for warning in ocr_warnings:
        segmentation_warnings.append({
            "code": warning["code"],
            "question": None,
            "suspected_merged_into": None,
            "reason": warning["reason"],
        })
    embedding_warnings = []

    # Defence in depth: substantial text with no recognised answer
    # segment must never grade as all-zero, whatever the segmenter
    # returned (including an "Uncategorized" blob from an old build).
    recognised = {
        normalize_question_label(k): v
        for k, v in segmented_answers.items()
        if normalize_question_label(k) in expected_labels
        and isinstance(v, str) and v.strip()
    }
    if len(raw_text.strip()) >= 200 and not recognised:
        raise HTTPException(
            status_code=503,
            detail="No answers could be matched to the rubric — script not graded",
        )

    # Map canonical label -> (document_order, answer_text). Dict insertion order
    # from the segmenter is document order (top-to-bottom scan).
    seg_lookup = {}
    for i, (k, v) in enumerate(segmented_answers.items()):
        seg_lookup[normalize_question_label(k)] = (i, v)

    # Attempted signal: questions the student claimed in the FUTA
    # "NUMBERS OF THE ANSWERS" header block. Combined with segment presence
    # below, this distinguishes "did not attempt" from "attempted but the
    # answer could not be located".
    attempted_labels = set(await run_heavy_sync(
        extract_attempted_labels, raw_text))
    # Sub-part attempts ("1a") count for their parent question ("1").
    attempted_parents = {
        re.sub(r'[a-z]+$', '', label) for label in attempted_labels
    }

    def _review_for(target: str):
        """(needs_review, review_reason) from the segmentation warnings.

        A question needs review when a warning names it, names it as the
        answer another question may be merged into, or is a whole-script
        warning (LLM fallback split, question=None)."""
        reasons = []
        for warning in segmentation_warnings:
            q = warning.get("question")
            into = warning.get("suspected_merged_into")
            touches = (
                q is None
                or re.sub(r'[a-z]+$', '', q) == re.sub(r'[a-z]+$', '', target)
                or (into is not None and into == target)
            )
            if touches and warning["reason"] not in reasons:
                reasons.append(warning["reason"])
        return bool(reasons), (" ".join(reasons) if reasons else None)

    # Emit answered questions first (in document order) then unanswered ones, so
    # the array index still reflects document order for FIRST_N selection.
    rubric_keys = list(rubric_data.keys())

    def _order_key(rk: str):
        t = normalize_question_label(rk)
        if t in seg_lookup:
            return (0, seg_lookup[t][0])
        return (1, rubric_keys.index(rk))

    ordered_keys = sorted(rubric_keys, key=_order_key)

    results = []

    # Iterate over the RUBRIC, not the segments, so EVERY question always gets a
    # result with its correct max marks. A question the student didn't answer
    # (or that couldn't be located) scores 0 instead of silently vanishing —
    # which previously produced misleading "0/60, only 1 of 3 graded" reports.
    for question in ordered_keys:
        rubrics_for_q = rubric_data[question] or []
        target = normalize_question_label(question)
        answer_text = (seg_lookup.get(target, (0, ""))[1] or "").strip()

        # Per-question attempted signal: a segment was found for this
        # question, or the student listed it as attempted in the header.
        answer_found = bool(answer_text)
        attempted = (
            answer_found
            or target in attempted_labels
            or re.sub(r'[a-z]+$', '', target) in attempted_parents
        )
        needs_review, review_reason = _review_for(target)

        rubric_points_raw = [item['point'] for item in rubrics_for_q]
        rubric_texts = [p.strip() for p in rubric_points_raw]
        rubric_weights = [item.get('weight', 1.0) for item in rubrics_for_q]

        # Get max marks for this question. Prefer explicit questionMaxScore,
        # fallback to the sum of point maxScores. Guard against a question that
        # was defined with no rubric points.
        question_max = (
            rubrics_for_q[0].get(
                'questionMaxScore',
                sum(item.get('maxScore', 0) for item in rubrics_for_q)
            )
            if rubrics_for_q else 0
        )

        # No answer located, or no rubric points: emit an explicit zero so the
        # question is still accounted for in the total.
        if not answer_text or not rubric_texts:
            results.append(QuestionResult(
                question=question,
                answer=answer_text,
                score=0.0,
                confidence=0.0,
                breakdown=[],
                matched_concepts=[],
                partial_concepts=[],
                missing_concepts=rubric_points_raw,
                attempted=attempted,
                answer_found=answer_found,
                needs_review=needs_review,
                review_reason=review_reason,
            ))
            continue

        clean_student_answer = answer_text
        if len(clean_student_answer) > MAX_EMBEDDING_CHARS:
            # Only the prefix is embedded/scored; say so on the result
            # instead of silently grading a truncated answer as clean.
            reason = (
                "This answer exceeded the embedding length limit and "
                "only its first part was scored; check the full answer "
                "before finalising.")
            needs_review = True
            review_reason = (
                f"{review_reason} {reason}" if review_reason else reason)
            embedding_warnings.append({
                "code": "embedding_input_truncated",
                "question": target,
                "suspected_merged_into": None,
                "reason": reason,
            })

        # Get embeddings concurrently.
        # If the embedding provider fails, abort the whole request with 503
        # rather than letting a zero-vector silently score the student 0.
        try:
            # One combined batch per question (answer + points): halves
            # provider calls for a maximum 50-question rubric, which the
            # per-request call budget is sized for.
            combined = await run_heavy_sync(
                get_embeddings, [clean_student_answer, *rubric_texts])
            student_emb, rubric_embs = combined[0], combined[1:]
        except EmbeddingError:
            raise HTTPException(
                status_code=503,
                detail="Embedding provider unavailable — script not graded"
            )

        similarities = await run_heavy_sync(calculate_similarity, student_emb, rubric_embs)
        final_score, confidence = calculate_final_score(
            similarities,
            rubric_weights,
            question_max_score=question_max
        )


        # Determine matched, partial and missing concepts based on aligned thresholds
        matched = [rubric_points_raw[i] for i, s in
                   enumerate(similarities)
                   if s >= SIMILARITY_FULL]
        partial = [rubric_points_raw[i] for i, s in
                   enumerate(similarities)
                   if SIMILARITY_PARTIAL <= s < SIMILARITY_FULL]
        missing = [rubric_points_raw[i] for i, s in
                   enumerate(similarities)
                   if s < SIMILARITY_PARTIAL]

        results.append(QuestionResult(
            question=question,
            answer=answer_text,
            score=final_score,
            confidence=confidence,
            breakdown=similarities,
            matched_concepts=matched,
            partial_concepts=partial,
            missing_concepts=missing,
            attempted=attempted,
            answer_found=True,
            needs_review=needs_review,
            review_reason=review_reason,
        ))

    return GradeResponse(
        student_id=student_id,
        questions=results,
        segmentation_warnings=[
            SegmentationWarning(**warning)
            for warning in segmentation_warnings + embedding_warnings
        ],
        ocr_warnings=[OcrWarning(**warning) for warning in ocr_warnings],
        needs_review=bool(
            ocr_warnings or segmentation_warnings or embedding_warnings
            or any(q.needs_review for q in results)),
    )
