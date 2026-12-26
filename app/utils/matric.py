# app/utils/matric.py
"""
Canonical matric-number normalisation — the single source of truth.

TypeScript twin: TheoGrader/lib/utils/matric.ts — keep the two in sync;
both implement the same rule below, and both must change together.

Canonical form: DEPT/YY/NNNN
  (department letters / 2-digit year / 3-5 digit serial, slash-separated)
  e.g. IFS/24/9293

Rule:
  1. If the input carries a label (Matric / ID / No. / Candidate's Number),
     take the text after the label, up to the end of the line.
  2. Uppercase; collapse spaces around slashes; drop remaining spaces and
     dashes (a dash in the serial is just a separator, e.g. "92-93" -> "9293").
  3. Slash form: split on "/". The department part is letter-normalised
     (step 4); the year keeps its last 2 digits; the serial keeps its digits.
  4. Department letter normalisation — applied ONLY to the department part:
     "1" -> "I", "5" -> "S", "0" -> "O" (classic OCR confusions).
     Nothing else is guessed: a "J" stays a "J", so "JF5/24/9315"
     normalises to "JFS/24/9315", NOT to "IFS/24/9315" (an earlier comment
     overclaimed that J -> I; that never happened and is not attempted).
  5. Concatenated form (no slashes, e.g. "IFS12419279"): the leading run of
     letters/digit-confusions is the department; the remaining digits are
     year (first 2) + serial (rest, 3-5 digits). A leading "1" on an
     8-digit run is dropped first — OCR commonly misreads "/" as "1", so
     "IFS12419279" is "IFS" + "1" (slash) + "24" + "19279".
  6. Anything that does not parse cleanly returns None. The normaliser
     never invents a matric that the text does not support; callers decide
     what to do with None (leave blank, keep the raw text for a lecturer
     to edit, or flag for review).
"""
import re

# OCR digit confusions, applied to the department (letter) part only.
_LETTER_FIXES = str.maketrans({"1": "I", "5": "S", "0": "O"})

# Bounded horizontal whitespace and a bounded capture: this regex is
# searched over up to 200k chars of OCR text, and an unbounded \s run
# or rest-of-line capture is adversarial backtracking/copying surface.
_LABEL_RE = re.compile(
    r"(?:candidate'?s?[ \t]{1,8}number"
    r"|matric(?:ulation)?(?:[ \t]{1,8}(?:no\.?|number))?"
    r"|id|no\.?)[ \t]{0,8}[:\-]?[ \t]{0,8}([^\n]{1,256})",
    re.IGNORECASE,
)

_CANONICAL_RE = re.compile(r"^[A-Z]{2,5}/\d{2}/\d{3,5}$")

# A slash-form matric appearing anywhere in free text.
_SLASH_TOKEN_RE = re.compile(r"[A-Z0-9]{2,5}/\d{2,4}/[A-Z0-9]*\d{3,6}")
# A concatenated matric appearing anywhere in free text.
_CONCAT_TOKEN_RE = re.compile(r"\b[0-9]?[A-Z]{2,5}[0-9]{5,8}\b")


def is_valid_matric(value: str | None) -> bool:
    """True only for the canonical DEPT/YY/NNNN form."""
    return bool(value) and bool(_CANONICAL_RE.match(value.strip()))


def _normalise_dept(raw_dept: str) -> str:
    """Letter-normalise a department part: 1->I, 5->S, 0->O; drop the rest."""
    dept = re.sub(r"[^A-Z0-9]", "", raw_dept.upper())
    dept = dept.translate(_LETTER_FIXES)
    return re.sub(r"[^A-Z]", "", dept)


def _split_concatenated_digits(digits: str):
    """Split a concatenated digit run into (year, serial), or None."""
    if len(digits) == 8 and digits.startswith("1"):
        # OCR misread a "/" as "1" between dept and year.
        digits = digits[1:]
    if 5 <= len(digits) <= 7:
        return digits[:2], digits[2:]
    return None


def normalize_matric(raw: str) -> str | None:
    """
    Normalise one matric candidate (or labelled free text) to DEPT/YY/NNNN.
    Returns None when the text does not support a clean matric.
    """
    if not raw:
        return None

    # 1. Find the matric area near a label, else use the whole input.
    m = _LABEL_RE.search(raw)
    candidate = m.group(1).strip() if m else raw.strip()

    # 2. Collapse spaces around slashes; drop remaining spaces and dashes.
    cleaned = re.sub(r"[ \t]{0,8}/[ \t]{0,8}", "/", candidate)
    cleaned = re.sub(r"[\s\-]+", "", cleaned).upper()

    # 3. Slash-separated form.
    parts = cleaned.split("/")
    if len(parts) >= 3:
        dept = _normalise_dept(parts[0])
        year = re.sub(r"\D", "", parts[1])[-2:]
        serial = re.sub(r"\D", "", "".join(parts[2:]))
        if dept and 2 <= len(dept) <= 5 and len(year) == 2 and 3 <= len(serial) <= 5:
            return f"{dept}/{year}/{serial}"
        return None

    # 5. Concatenated form: leading letters/digit-confusions, then digits.
    m2 = re.match(r"^([A-Z105]{2,5})(\d{5,8})$", cleaned)
    if m2:
        dept_raw, digits = m2.group(1), m2.group(2)
        # A trailing "1" on the dept run is far more likely a "/" OCR
        # misread as "1" (the usual separator) than a dept ending in "I",
        # so try that split first: "IFS12419279" -> IFS + 1 + 24 + 19279.
        if dept_raw.endswith("1") and len(dept_raw) > 2:
            alt = _split_concatenated_digits("1" + digits)
            if alt:
                dept = _normalise_dept(dept_raw[:-1])
                if dept and 2 <= len(dept) <= 5:
                    year, serial = alt
                    return f"{dept}/{year}/{serial}"
        dept = _normalise_dept(dept_raw)
        split = _split_concatenated_digits(digits)
        if dept and 2 <= len(dept) <= 5 and split:
            year, serial = split
            return f"{dept}/{year}/{serial}"

    return None


def extract_matric(text: str) -> str | None:
    """
    Find and normalise a matric number anywhere in free (OCR) text.
    Returns None when no clean matric is present.
    """
    if not text:
        return None

    # Labelled form first ("Matric No: IFS/24/9293").
    found = normalize_matric(text)
    if found:
        return found

    upper = text.upper()
    # Slash-form token anywhere in the text.
    for token in _SLASH_TOKEN_RE.findall(upper):
        found = normalize_matric(token)
        if found:
            return found
    # Concatenated token anywhere in the text.
    for token in _CONCAT_TOKEN_RE.findall(upper):
        found = normalize_matric(token)
        if found:
            return found

    return None
