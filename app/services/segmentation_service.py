# src/ai-service/app/services/segmentation_service.py
import re
import os
import json
from typing import List, Optional
from openai import OpenAI

client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY", "dummy-key"))

# Fixed seed so that if the LLM fallback is ever used, repeated runs of the
# SAME script produce the SAME segmentation. Combined with temperature=0 this
# removes the run-to-run drift that previously made batches non-deterministic.
_LLM_SEED = 42

# Phrases that are never part of a real student answer. If a segment starts
# with any of these, the leading boilerplate is stripped so the embedding
# model only sees the actual answer text.
_BOILERPLATE_PREFIXES = [
    'write legible',
    'begin each answer',
    'cross out rough work',
    'in your own interest',
    'supplementary books',
    'answer books used',
    'write on both sides',
    'for examiner',
    'question no.',
    'candidate',
    'examination (insert',
    'title of course',
    'signature',
    'semester',
    'date of exam',
    'do not write in either margin',
    'write on both sides of the paper',
    'write the number of the question',
    'both sides',
    'fresh page',
    'top of each page',
    'rough work',
    'examiner',
    'supplementary',
    'directions to candidates',
    'write on both side',
    'of the paper',
]

# ---------------------------------------------------------------------------
# Marker grammar
# ---------------------------------------------------------------------------
# A single line-leading matcher that recognises the many ways students label
# answers. We deliberately extract the numeric "core" (+ optional letter/roman
# sub-part) so every style collapses to one canonical label:
#
#   "Q1"  "Question 1"  "1."  "1)"  "(1)"  "[1]"  "No. 1"  "Answer 1"
#   "1(a)"  "1a."  "Q2b"  "(i)"  "ii)"
#
# The rubric-aware filter (see segment_answers) is the real safety net against
# false positives such as a "2000" year or a "1. 2. 3." list *inside* an answer
# body, so this pattern can afford to be generous.
_LEADING_MARKER = re.compile(
    r'^\s*(?:'
    # Q / Question / Qtn / Qn  + number + optional letter
    r'(?:questions?|qtn|qn|q)\s*[.:\-]?\s*(?P<qn>\d{1,2})\s*(?:\(\s*(?P<ql>[a-z])\s*\)|(?P<ql2>[a-z])(?=[\s.:)]|$))?'
    # No. / Number / Ans / Answer / Sol / Solution + number
    r'|(?:number|no|ans(?:wer)?|sol(?:ution)?)\s*[.:\-]?\s*(?P<nn>\d{1,2})\s*(?:\(\s*(?P<nl>[a-z])\s*\))?'
    # (1)  [1]  + optional (a)
    r'|[\(\[]\s*(?P<pn>\d{1,2})\s*[\)\]]\s*(?:\(\s*(?P<pl>[a-z])\s*\))?'
    # 1(a)
    r'|(?P<bn>\d{1,2})\s*\(\s*(?P<bl>[a-z])\s*\)'
    # 1.  1)  1a.  1a)   (number, optional single letter, required . or ) )
    r'|(?P<dn>\d{1,2})\s*(?P<dl>[a-z])?\s*[.)]'
    # roman sub-parts: (i) (ii) i) ii.
    r'|[\(]?\s*(?P<rom>x|ix|iv|v?i{1,3}|v)\s*[\).]'
    # bare QUESTION/Q followed by dots/dashes (no number — inferred later)
    r'|(?:questions?|q)\s*[.:\-]{3,}\s*'
    r')',
    re.IGNORECASE,
)

# Attempted-questions list extractor.
# FUTA exam scripts contain a header like:
#   NUMBERS OF THE ANSWERS in the order in which they have been written
#   2  4  5
def _strip_exam_header(raw_text: str) -> str:
    """
    Remove FUTA exam header boilerplate that appears before student answers.
    Uses a two-pass approach:
      1. Find the first line that looks like a real student-answer marker
         (QUESTION, Question, Q<n>, Answer <n>, etc.) and strip everything
         before it. This handles all marker styles including dots, colons, etc.
      2. Fallback: strip through 'For Examiner's use only' block or
         'NUMBERS OF THE ANSWERS' block.
    """
    if not raw_text:
        return raw_text

    # Pass 1: find first line that starts with a question-like marker.
    # We match: QUESTION, Question, Q<n>, Answer <n>, or bare numbers like
    # "1." "2)" "(1)" "[1]" etc. that appear at the start of a line.
    marker = re.search(
        r'(?:^|\n)(\s*)(?:'
        r'(?:questions?|qtn|qn|q)\s*[.:\-]{0,20}\s*(?:\d{1,2}(?:[a-z])?)?'
        r'|(?:number|no|ans(?:wer)?|sol(?:ution)?)\s*[.:\-]?\s*\d{1,2}'
        r'|[\(\[]\s*\d{1,2}\s*[\)\]]'
        r'|\d{1,2}\s*[.)]'
        r'|(?:questions?|q)\s*[.:\-]{3,}'
        r')',
        raw_text,
        re.IGNORECASE,
    )
    if marker:
        start = marker.start()
        if start > 0 and raw_text[start] == '\n':
            start += 1
        return raw_text[start:]

    # Pass 2: try "For Examiner's use only" through next blank line or until
    # a strong student-answer marker appears after it.
    m = re.search(
        r'For Examiner\'s use only(.*?)(?:\n\s*\n|\n(?=\s*(?:QUESTION|Q\s*\d|ANSWER))|\Z)',
        raw_text,
        re.IGNORECASE | re.DOTALL,
    )
    if m:
        return raw_text[m.end():]

    # Pass 3: try "NUMBERS OF THE ANSWERS" through attempted list
    m = re.search(
        r'NUMBERS OF THE ANSWERS[^\n]*\n(?:[^\n]*\n)?\s*[0-9]+(?:\s+[0-9]+)*\s*(?:\n|$)',
        raw_text,
        re.IGNORECASE,
    )
    if m:
        return raw_text[m.end():]

    return raw_text


def _scrub_boilerplate_lines(raw_text: str) -> str:
    """
    Remove individual lines that are clearly exam header/boilerplate.
    This runs AFTER _strip_exam_header() to catch any remaining direction
    lines, table rows, or header fragments that the block stripper missed.
    """
    if not raw_text:
        return raw_text

    # Patterns for lines that should be completely removed
    boilerplate_line_patterns = [
        r'^\s*DIRECTIONS TO CANDIDATES\s*$',
        r'^\s*NUMBERS OF THE ANSWERS.*$',
        r'^\s*For Examiner\'s use only.*$',
        r'^\s*Question No\.\s*Mark\s*$',
        r'^\s*\d+\s+\d+\s*$',  # attempted list like "2  4  5"
        r'^\s*Candidate.*Number.*$',
        r'^\s*EXAMINATION.*$',
        r'^\s*Title of Course.*$',
        r'^\s*Date of Exam.*$',
        r'^\s*Semester.*$',
        r'^\s*Signature.*$',
        r'^\s*FEDERAL UNIVERSITY.*$',
        r'^\s*Write legible.*$',
        r'^\s*Begin each answer.*$',
        r'^\s*Cross out rough work.*$',
        r'^\s*In your own interest.*$',
        r'^\s*If supplementary books.*$',
        r'^\s*In no circumstance.*$',
        r'^\s*Write the number of the question.*$',
        r'^\s*Do not write in either margin.*$',
        r'^\s*Write on both sides? of the paper.*$',
        r'^\s*Write on both side of the paper.*$',
        r'^\s*of the paper\.?\s*$',
        r'^\s*on both sides of the paper.*$',
        r'^\s*on a fresh page.*$',
        r'^\s*at the top of each page.*$',
    ]

    lines = raw_text.splitlines(keepends=True)
    cleaned = []
    for line in lines:
        stripped = line.strip()
        if not stripped:
            cleaned.append(line)
            continue
        is_boilerplate = False
        for pattern in boilerplate_line_patterns:
            if re.match(pattern, stripped, re.IGNORECASE):
                is_boilerplate = True
                break
        if not is_boilerplate:
            cleaned.append(line)

    return ''.join(cleaned)


def _strip_segment_boilerplate(text: str) -> str:
    """
    Strip leading exam boilerplate from a segment so only the actual student
    answer remains. Handles cases where the marker captured header text like
    'Write on both sides of the paper' or 'Do not write in either margin'
    before the real answer started.
    """
    if not text:
        return text

    lower = text.lower()

    # Find boilerplate phrases near the start of the segment and cut them out.
    # We look for phrases within the first 200 chars and cut from the start
    # of the first phrase to the end of the last phrase (in case multiple
    # boilerplate lines were captured).
    cut_start = None
    cut_end = 0
    for phrase in _BOILERPLATE_PREFIXES:
        idx = lower.find(phrase)
        if idx != -1 and idx < 200:
            if cut_start is None or idx < cut_start:
                cut_start = idx
            end_pos = idx + len(phrase)
            if end_pos > cut_end:
                cut_end = end_pos

    if cut_start is not None and cut_start < 200:
        text = text[cut_end:].strip()
        # Remove leading dashes, colons, newlines left after cutting
        text = re.sub(r'^[\s:\-]+', '', text)

    # Final guard: discard segments that are too short to be real answers
    # (a bare marker with no content). Kept deliberately low at 10 chars:
    # a genuine short answer must survive — the old 60-char floor silently
    # scored short answers 0.
    if len(text.strip()) < 10:
        return ""

    return text


def extract_attempted_labels(raw_text: str) -> List[str]:
    """Public wrapper for _extract_attempted_labels: canonical labels for the
    questions the student claims to have attempted (from the FUTA
    "NUMBERS OF THE ANSWERS" header block). Used by grading.py so the
    grading response can carry a per-question attempted signal."""
    return _extract_attempted_labels(raw_text)


_ATTEMPTED_LIST_RE = re.compile(
    r'NUMBERS OF THE ANSWERS[^\n]*\n(?:[^\n]*\n)?\s*([0-9]+(?:\s+[0-9]+)*)',
    re.IGNORECASE,
)


def _extract_attempted_labels(raw_text: str) -> List[str]:
    """Return canonical labels for the questions the student claims to have attempted."""
    m = _ATTEMPTED_LIST_RE.search(raw_text or "")
    if not m:
        return []
    numbers = m.group(1).strip().split()
    return [n.lstrip("0") or "0" for n in numbers]


def _norm(num: Optional[str], letter: Optional[str] = None, roman: Optional[str] = None) -> str:
    """Build a canonical label. Mirrors normalize_question_label in grading.py
    and normalizeQuestionLabel in TheoGrader/lib/utils/question-label.ts."""
    if roman:
        return roman.lower()
    label = (num or "").lstrip("0") or (num or "")
    if letter:
        label += letter.lower()
    return label


def _match_leading_marker(line: str):
    """Return (normalized_label, consumed_char_count) for a line that begins
    with a question marker, else None. Returns ("__UNLABELED__", n) for a bare
    QUESTION/Q header with no number, so the caller can infer the label later."""
    m = _LEADING_MARKER.match(line)
    if not m:
        return None
    if m.group("qn"):
        label = _norm(m.group("qn"), m.group("ql") or m.group("ql2"))
    elif m.group("nn"):
        label = _norm(m.group("nn"), m.group("nl"))
    elif m.group("pn"):
        label = _norm(m.group("pn"), m.group("pl"))
    elif m.group("bn"):
        label = _norm(m.group("bn"), m.group("bl"))
    elif m.group("dn"):
        label = _norm(m.group("dn"), m.group("dl"))
    elif m.group("rom"):
        label = _norm(None, roman=m.group("rom"))
    else:
        # bare QUESTION/Q with no number
        return "__UNLABELED__", m.end()
    return label, m.end()


def _tolerant_map_to_expected(label: str, expected_index: dict) -> Optional[str]:
    """Map a detected label to a known rubric label, with digit-prefix fallback."""
    if label in expected_index:
        return label
    parent = _parent(label)
    if parent and parent in expected_index:
        return parent
    m = re.match(r'^(\d+)([a-z]*)$', label, re.IGNORECASE)
    if m:
        digits, letters = m.group(1), m.group(2)
        for i in range(len(digits) - 1, 0, -1):
            candidate = digits[:i] + letters
            if candidate in expected_index:
                return candidate
    return None


def _detect_markers(raw_text: str):
    """Scan line-by-line, returning accepted markers as
    (line_start_char, answer_start_char, normalized_label)."""
    markers = []
    offset = 0
    for line in raw_text.splitlines(keepends=True):
        hit = _match_leading_marker(line)
        if hit:
            label, consumed = hit
            markers.append((offset, offset + consumed, label))
        offset += len(line)
    return markers


def _parent(label: str) -> str:
    """"2a" -> "2"; used to attach sub-parts to a parent question."""
    return re.sub(r'[a-z]+$', '', label)


def _map_to_expected(label: str, expected_index: dict) -> Optional[str]:
    """Map a detected label to a known rubric label (exact, then parent, then digit-prefix fallback)."""
    if label in expected_index:
        return label
    parent = _parent(label)
    if parent and parent in expected_index:
        return parent
    return _tolerant_map_to_expected(label, expected_index)


def _numeric_key(label: str) -> int:
    m = re.match(r'\d+', label)
    return int(m.group()) if m else 0


def segment_answers(raw_text: str, expected_labels: Optional[List[str]] = None) -> dict:
    """
    Segment raw OCR text into individual answers.

    When ``expected_labels`` (the rubric's canonical question labels) are
    supplied, segmentation becomes *rubric-aware*: only markers that correspond
    to a real question are accepted, markers are kept in monotonic order, and
    each question is taken once (its first occurrence). This is what prevents:
      * enumerated lists inside an answer from splitting it into fake questions,
      * stray numbers/years being treated as new questions,
      * answers merging because a marker style wasn't recognised.

    The attempted-questions list (if present in the exam header) is also used
    as an additional expected-label source so that answers with messy or missing
    markers can still be located.

    Sub-parts (e.g. "1a", "1b") that map to a parent rubric question ("1") are
    concatenated under that question, in document order.

    The function never guesses silently: if structure can't be found it uses a
    *deterministic* LLM fallback constrained to the expected labels.
    """
    raw_text = raw_text or ""
    raw_text = _strip_exam_header(raw_text)
    raw_text = _scrub_boilerplate_lines(raw_text)
    expected_index = None
    merged_labels = list(expected_labels or [])

    if merged_labels:
        # Add attempted-list labels as additional anchors so messy / unlabeled
        # answers can still be located even when the body markers are broken.
        attempted = _extract_attempted_labels(raw_text)
        for lbl in attempted:
            if lbl not in merged_labels:
                merged_labels.append(lbl)
        # preserve rubric order for monotonic validation
        expected_index = {lbl: i for i, lbl in enumerate(merged_labels)}

    markers = _detect_markers(raw_text)

    accepted = []          # (answer_start_char, line_start_char, canonical_label)
    unlabeled = []         # (answer_start_char, line_start_char) for bare QUESTION blocks
    used = set()

    for line_start, answer_start, label in markers:
        if label == "__UNLABELED__":
            unlabeled.append((line_start, answer_start))
            continue
        if expected_index is not None:
            mapped = _map_to_expected(label, expected_index)
            if mapped is None:
                continue                      # not a real question — ignore
        else:
            mapped = label

        # First occurrence only (guards against list items that
        # repeat an earlier number deeper inside an answer body).
        if mapped in used:
            continue
        used.add(mapped)
        accepted.append((line_start, answer_start, mapped))

    # Infer labels for unlabeled QUESTION blocks from document order.
    if unlabeled and expected_index is not None:
        unmatched = [lbl for lbl in merged_labels if lbl not in used]
        for idx, (line_start, answer_start) in enumerate(unlabeled):
            if idx >= len(unmatched):
                break
            mapped = unmatched[idx]
            if mapped in used:
                continue
            used.add(mapped)
            accepted.append((line_start, answer_start, mapped))

    # Build segments between consecutive accepted markers.
    if accepted:
        segments: dict = {}
        for i, (_, answer_start, label) in enumerate(accepted):
            end = accepted[i + 1][0] if i + 1 < len(accepted) else len(raw_text)
            text = raw_text[answer_start:end].strip()
            if not text:
                continue
            # Strip leading exam boilerplate that may have been captured
            # between the marker and the actual student answer.
            text = _strip_segment_boilerplate(text)
            if not text:
                continue
            if label in segments:
                segments[label] = f"{segments[label]}\n{text}".strip()
            else:
                segments[label] = text
        if segments:
            # Post-validation: if heuristic segmentation missed too many
            # expected labels, fall back to the LLM which is more reliable
            # for messy handwritten scripts.
            if expected_index is not None and len(expected_index) > 1:
                missing = [lbl for lbl in expected_index if lbl not in segments or not segments[lbl].strip()]
                if len(missing) > len(expected_index) / 2:
                    print(f"[SEGMENT] Heuristic missed {len(missing)}/{len(expected_index)} labels, falling back to LLM")
                    return intelligent_segmentation_fallback(raw_text, merged_labels if merged_labels else expected_labels)
            return segments

    # No usable markers found ------------------------------------------------
    stripped = raw_text.strip()
    # If the rubric has exactly one question, the whole script is that answer.
    if expected_index is not None and len(expected_index) == 1:
        return {next(iter(expected_index)): stripped}
    if len(stripped) > 20:
        return intelligent_segmentation_fallback(raw_text, merged_labels if merged_labels else expected_labels)
    return {"Uncategorized": stripped}


def intelligent_segmentation_fallback(
    raw_text: str,
    expected_labels: Optional[List[str]] = None,
) -> dict:
    """
    Deterministic gpt-4o-mini fallback used only when heuristics fail.

    Determinism: temperature=0 + fixed seed, so the same script always yields
    the same segmentation. When expected labels are known, the model is forced
    to return exactly those keys, so it can neither invent labels nor collapse
    everything into a single "Uncategorized" blob.
    """
    try:
        if expected_labels:
            system = (
                "You segment a university exam script into answers. "
                "Return ONLY a JSON object whose keys are EXACTLY drawn from this "
                f"list of question labels: {', '.join(expected_labels)}. "
                "Each value is that question's answer, copied verbatim from the "
                "script. If a listed question has no answer present, use an empty "
                "string. Do not invent keys or merge answers."
            )
        else:
            system = (
                "You segment a university exam script into answers. Return ONLY a "
                "valid JSON object where keys are question labels (e.g. '1', '2a') "
                "and values are the corresponding verbatim answer texts."
            )

        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": raw_text},
            ],
            response_format={"type": "json_object"},
            temperature=0.0,
            seed=_LLM_SEED,
        )
        data = json.loads(response.choices[0].message.content)
        # Keep only non-empty string answers.
        cleaned = {
            str(k): v.strip()
            for k, v in data.items()
            if isinstance(v, str) and v.strip()
        }
        return cleaned or {"Uncategorized": raw_text.strip()}
    except Exception as e:
        print(f"Intelligent segmentation fallback failed: {e}")
        return {"Uncategorized": raw_text.strip()}
