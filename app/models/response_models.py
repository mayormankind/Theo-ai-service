# src/ai-service/app/models/response_models.py
from pydantic import BaseModel
from typing import List, Optional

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

class GradeResponse(BaseModel):
    student_id: Optional[str] = "UNKNOWN"
    questions: List[QuestionResult]
