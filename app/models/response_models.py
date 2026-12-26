# src/ai-service/app/models/response_models.py
from pydantic import BaseModel
from typing import List, Optional

class SegmentationWarning(BaseModel):
    """A segmentation guardrail flag for lecturer review. Warnings never
    change a score; they say an answer may have been merged, missed, or
    discarded and the script should be checked before finalising."""
    code: str
    question: Optional[str] = None
    suspected_merged_into: Optional[str] = None
    reason: str

class QuestionResult(BaseModel):
    question: str
    score: float
    confidence: float
    breakdown: List[float]
    matched_concepts: List[str] = []
    partial_concepts: List[str] = []
    missing_concepts: List[str] = []
    answer: Optional[str] = ""
    # Attempted signal: attempted=True when the student claimed the question
    # in the "NUMBERS OF THE ANSWERS" header OR a segment was found for it;
    # answer_found=True only when a non-empty answer segment was located.
    # This distinguishes "did not attempt" from "attempted but OCR/segmentation
    # failed to find the answer" — both used to score 0 with no distinction.
    attempted: bool = False
    answer_found: bool = False
    # Segmentation guardrails: needs_review=True when a warning touches this
    # question (its answer may be merged into / contain another answer, was
    # discarded as too short, or came from the LLM fallback split).
    # review_reason is the plain-language explanation for the lecturer.
    needs_review: bool = False
    review_reason: Optional[str] = None

class OcrWarning(BaseModel):
    """OCR truncation/failure/low-quality flag. Any entry here means
    every question in the grade response is needs_review: the page to
    question mapping is unknown, so no question can be called clean."""
    code: str
    page: Optional[int] = None
    reason: str

class GradeResponse(BaseModel):
    student_id: Optional[str] = "UNKNOWN"
    questions: List[QuestionResult]
    segmentation_warnings: List[SegmentationWarning] = []
    ocr_warnings: List[OcrWarning] = []
    # Additive top-level signal (older frontends ignore it): True when
    # any question needs review or any warning list is non-empty, so a
    # caller that only checks one field cannot persist a clean grade
    # over an OCR/segmentation/embedding warning.
    needs_review: bool = False
