# src/ai-service/app/models/request_models.py
from typing import List, Optional

from pydantic import BaseModel, Field, field_validator

MAX_TEXT_CHARS = 200_000        # one script's OCR text
MAX_ANSWER_CHARS = 50_000       # one answer for /similarity
MAX_RUBRIC_POINTS = 100
MAX_RUBRIC_POINT_CHARS = 2_000
MAX_EXPECTED_LABELS = 100
MAX_LABEL_CHARS = 32


class SimilarityRequest(BaseModel):
    student_answer: str = Field(max_length=MAX_ANSWER_CHARS)
    rubric: List[str] = Field(max_length=MAX_RUBRIC_POINTS)

    @field_validator("rubric")
    @classmethod
    def _points_bounded(cls, value: List[str]) -> List[str]:
        if any(len(point) > MAX_RUBRIC_POINT_CHARS for point in value):
            raise ValueError("rubric point too long")
        return value


class SegmentRequest(BaseModel):
    raw_text: str = Field(max_length=MAX_TEXT_CHARS)
    # Optional canonical rubric labels (e.g. ["1", "2a", "3"]). When supplied,
    # segmentation is rubric-aware: only real questions are detected and answers
    # can no longer merge or fragment on unrecognised labelling styles.
    expected_labels: Optional[List[str]] = Field(
        default=None, max_length=MAX_EXPECTED_LABELS
    )

    @field_validator("expected_labels")
    @classmethod
    def _labels_bounded(cls, value: Optional[List[str]]) -> Optional[List[str]]:
        if value and any(len(label) > MAX_LABEL_CHARS for label in value):
            raise ValueError("expected label too long")
        return value
