# src/ai-service/app/models/request_models.py
import re
from typing import List, Optional

from pydantic import BaseModel, Field, field_validator

# Canonical question-label grammar: short alphanumeric groups joined by a
# single separator ("1", "2a", "10", "3.b", "Q1" is normalised to "1" by
# the caller). Anything else — whitespace, quotes, angle brackets, prompt
# text — is not a label and is rejected, so labels can never smuggle
# instructions into a model prompt.
MAX_TEXT_CHARS = 200_000        # one script's OCR text
MAX_ANSWER_CHARS = 50_000       # one answer for /similarity
MAX_RUBRIC_POINTS = 100
MAX_RUBRIC_POINT_CHARS = 2_000
MAX_EXPECTED_LABELS = 100
MAX_LABEL_CHARS = 32

LABEL_RE = re.compile(r"^[A-Za-z0-9]{1,8}(?:[._-][A-Za-z0-9]{1,8}){0,2}$")


def is_valid_label(label) -> bool:
    return isinstance(label, str) and bool(LABEL_RE.match(label))


def sanitise_labels(labels) -> list:
    """Keep only grammar-valid labels, de-duplicated, order preserved.
    Used on internal paths (grading) where rejecting the whole request
    for one odd rubric key would lose a student's grade; the public
    /segment model validator rejects instead."""
    seen = set()
    clean = []
    for label in labels or []:
        if is_valid_label(label) and label not in seen:
            seen.add(label)
            clean.append(label)
    return clean[:MAX_EXPECTED_LABELS]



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
    # Backward-compatible opt-in: False (default) keeps the bare
    # {label: answer} response existing consumers parse; True returns
    # {segments, segmentation_warnings, needs_review} so excess or
    # unassigned headings are visible instead of silently merged.
    include_warnings: bool = False

    @field_validator("expected_labels")
    @classmethod
    def _labels_bounded(cls, value: Optional[List[str]]) -> Optional[List[str]]:
        if value:
            if any(len(label) > MAX_LABEL_CHARS for label in value):
                raise ValueError("expected label too long")
            if any(not is_valid_label(label) for label in value):
                raise ValueError("expected label is not a valid question label")
            if len(set(value)) != len(value):
                raise ValueError("expected labels must be unique")
        return value
