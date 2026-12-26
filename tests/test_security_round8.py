"""Round-8 (final code round) regression tests. Provider mocked.

Blocker: same-line bare ANSWER:/QTN: (and -/. forms, QN, markdown
**QTN**/**ANSWER**) headings merged silently into the previous
answer. They are now unnumbered headings like QUESTION: -- inferred
with a warning when a question remains, excess-warning otherwise.
Title/lowercase same-line forms are warning-only by decision (prose
guard). Feasible lows: in-op MemoryError retryable, rubric retryable
upload/provider errors as HTTP 503, rubric blank/zero-mark/total
validation. Extreme-aspect image cost under-reserve is documented
in provider.estimate_image_cost and README, not fixed here.
"""
import io
import json
import os
import sys
import unittest
from unittest import mock

os.environ.setdefault("ENVIRONMENT", "test")
os.environ.setdefault(
    "AI_SERVICE_SHARED_SECRET", "9f2c7a1e4b8d6053f7a2c9e1b4d60853f7a2c9e1b4d6053a7"
)

from fastapi.testclient import TestClient  # noqa: E402

from app import security  # noqa: E402
from app.main import app  # noqa: E402
from app.routes import rubric_extraction  # noqa: E402
from app.services import provider  # noqa: E402
from app.services.segmentation_service import (  # noqa: E402
    segment_answers_with_warnings,
)
from app.utils import parser_worker, uploads  # noqa: E402
from app.utils.uploads import InvalidUpload  # noqa: E402

AUTH = {"x-theograder-ai-secret": os.environ["AI_SERVICE_SHARED_SECRET"]}
LONG = "This is a substantial answer with enough content to grade. " * 3

CAPS_SAME_LINE = [
    "ANSWER: ", "QTN: ", "QN: ", "QUESTION: ", "Q: ",
    "ANSWER - ", "QTN - ", "ANSWER. ", "QTN. ",
    "**ANSWER:** ", "**ANSWER**: ", "**QTN:** ",
]
MARKDOWN_ALONE = ["**QTN**", "**ANSWER**", "**QUESTION**", "## ANSWER",
                  "## QTN"]
MIXED_CASE = ["Question: ", "Answer: ", "question: ", "answer: ",
              "Qtn: "]


def codes(warnings):
    return [(w["code"], w["question"], w.get("occurrence"))
            for w in warnings]


class SameLineBareHeadingTests(unittest.TestCase):
    def test_caps_same_line_excess_warns_not_merges_silently(self):
        for heading in CAPS_SAME_LINE:
            with self.subTest(heading=heading):
                text = "Question 1\n" + LONG + "\n" + heading + LONG
                segments, warnings = segment_answers_with_warnings(
                    text, ["1"])
                self.assertEqual(sorted(segments), ["1"])
                self.assertEqual(
                    codes(warnings),
                    [("unlabeled_heading_unassigned", None, 1)])

    def test_caps_same_line_assigned_by_order_with_warning(self):
        for heading in CAPS_SAME_LINE:
            with self.subTest(heading=heading):
                text = "Question 1\n" + LONG + "\n" + heading + LONG
                segments, warnings = segment_answers_with_warnings(
                    text, ["1", "2"])
                self.assertEqual(sorted(segments), ["1", "2"])
                self.assertEqual(
                    codes(warnings),
                    [("unlabeled_heading_inferred", "2", 1)])

    def test_markdown_alone_headings_warn_or_assign(self):
        for heading in MARKDOWN_ALONE:
            with self.subTest(heading=heading):
                text = ("Question 1\n" + LONG + "\n" + heading
                        + "\n" + LONG)
                segments, warnings = segment_answers_with_warnings(
                    text, ["1"])
                self.assertEqual(sorted(segments), ["1"])
                self.assertEqual(
                    codes(warnings),
                    [("unlabeled_heading_unassigned", None, 1)])
                segments, warnings = segment_answers_with_warnings(
                    text, ["1", "2"])
                self.assertEqual(sorted(segments), ["1", "2"])
                self.assertEqual(
                    codes(warnings),
                    [("unlabeled_heading_inferred", "2", 1)])

    def test_multiple_excess_same_line_each_warns(self):
        text = ("Question 1\n" + LONG + "\nANSWER: " + LONG
                + "\nQTN: " + LONG)
        _segments, warnings = segment_answers_with_warnings(text, ["1"])
        self.assertEqual(codes(warnings), [
            ("unlabeled_heading_unassigned", None, 1),
            ("unlabeled_heading_unassigned", None, 2),
        ])

    def test_valid_labelled_unchanged_no_warnings(self):
        text = ("Question 1\n" + LONG + "\nQuestion 2\n" + LONG
                + "\nQuestion 3\n" + LONG)
        segments, warnings = segment_answers_with_warnings(
            text, ["1", "2", "3"])
        self.assertEqual(sorted(segments), ["1", "2", "3"])
        self.assertEqual(warnings, [])


class MixedCaseHeadingDecisionTests(unittest.TestCase):
    """Title/lowercase same-line headings: warning-only, never split
    (prose guard), never silently merged after answer content."""

    def test_mixed_case_after_content_warns_without_splitting(self):
        for heading in MIXED_CASE:
            with self.subTest(heading=heading):
                text = "Question 1\n" + LONG + "\n" + heading + LONG
                segments, warnings = segment_answers_with_warnings(
                    text, ["1"])
                self.assertEqual(sorted(segments), ["1"])
                self.assertEqual(
                    codes(warnings),
                    [("unlabeled_heading_unassigned", None, 1)])

    def test_answer_intro_under_labelled_heading_no_warning(self):
        text = "Question 1\nAnswer: " + LONG
        segments, warnings = segment_answers_with_warnings(text, ["1"])
        self.assertEqual(sorted(segments), ["1"])
        self.assertEqual(warnings, [])

    def test_midline_prose_mention_no_warning(self):
        text = ("Question 1\n" + LONG
                + "\nThe question: what follows is derived in "
                "detail here. " + LONG)
        _segments, warnings = segment_answers_with_warnings(text, ["1"])
        self.assertEqual(warnings, [])


class MemoryErrorRetryableTests(unittest.TestCase):
    def test_in_op_memory_error_reply_retryable(self):
        # MemoryError raised *inside* an op (flattened to a
        # non-retryable WorkerError before round-8) must reach
        # main()'s retryable reply.
        header = json.dumps({"op": "pdf_page_count", "args": {}}).encode()
        stdin = io.BytesIO(header + b"\n%PDF-x")
        stdout = io.StringIO()
        with mock.patch.object(parser_worker, "_apply_rlimits"), \
                mock.patch.object(
                    parser_worker, "_pdf_reader",
                    side_effect=MemoryError()), \
                mock.patch.object(sys, "stdin",
                                  mock.Mock(buffer=stdin)), \
                mock.patch.object(sys, "stdout", stdout):
            self.assertEqual(parser_worker.main(), 0)
        reply = json.loads(stdout.getvalue())
        self.assertFalse(reply["ok"])
        self.assertTrue(reply["retryable"])

    def test_uploads_memory_error_is_503(self):
        with mock.patch.object(uploads, "run_parser",
                               side_effect=MemoryError()):
            with self.assertRaises(InvalidUpload) as ctx:
                uploads.pdf_page_count(b"%PDF-x")
        self.assertEqual(ctx.exception.status_code, 503)


class RubricRetryableHttpTests(unittest.TestCase):
    def setUp(self):
        security.reset_security_state_for_tests()
        self.client = TestClient(app, raise_server_exceptions=False)

    def tearDown(self):
        security.reset_security_state_for_tests()

    def test_retryable_upload_error_is_503_not_success_false_200(self):
        with mock.patch.object(
                rubric_extraction, "validate_document",
                side_effect=InvalidUpload("Could not read the file.",
                                          status_code=503)):
            resp = self.client.post(
                "/extract/from-document",
                files={"file": ("scheme.pdf", b"%PDF-x",
                                "application/pdf")},
                headers=AUTH)
        self.assertEqual(resp.status_code, 503, resp.text)

    def test_non_retryable_upload_error_stays_success_false(self):
        with mock.patch.object(
                rubric_extraction, "validate_document",
                side_effect=InvalidUpload("Unsupported file type.")):
            resp = self.client.post(
                "/extract/from-document",
                files={"file": ("scheme.pdf", b"%PDF-x",
                                "application/pdf")},
                headers=AUTH)
        self.assertEqual(resp.status_code, 200, resp.text)
        self.assertFalse(resp.json()["success"])

    def test_provider_unavailable_is_503(self):
        with mock.patch.object(
                rubric_extraction, "_extract_from_text_sync",
                side_effect=provider.ProviderUnavailable("down")):
            resp = self.client.post(
                "/extract/from-text", data={"text": "marking scheme"},
                headers=AUTH)
        self.assertEqual(resp.status_code, 503, resp.text)


class RubricValidationTests(unittest.TestCase):
    def _rubric(self, **overrides):
        data = {
            "title": "T", "totalMarks": 10,
            "questions": [{
                "questionNumber": "Q1", "questionText": "Define x",
                "maxScore": 10,
                "parts": [{"label": "a", "expectedAnswer": "x",
                           "keyPoints": ["x"], "marks": 10}]}],
        }
        data.update(overrides)
        return json.dumps(data)

    def _question(self, **overrides):
        question = {
            "questionNumber": "Q1", "questionText": "Define x",
            "maxScore": 10,
            "parts": [{"label": "a", "expectedAnswer": "x",
                       "keyPoints": ["x"], "marks": 10}]}
        question.update(overrides)
        return question

    def test_blank_title_and_question_rejected(self):
        for content in (
                self._rubric(title="   "),
                self._rubric(questions=[
                    self._question(questionText="  ")])):
            with self.assertRaises(Exception, msg=content):
                rubric_extraction._result_from_model_content(content)

    def test_zero_mark_content_part_rejected(self):
        content = self._rubric(questions=[self._question(parts=[
            {"label": "a", "expectedAnswer": "x",
             "keyPoints": ["x"], "marks": 0}])])
        with self.assertRaises(Exception):
            rubric_extraction._result_from_model_content(content)

    def test_total_must_equal_sum_of_maxima(self):
        for total in (9, 11, 100):
            with self.assertRaises(Exception, msg=str(total)):
                rubric_extraction._result_from_model_content(
                    self._rubric(totalMarks=total))
        # Fractional marks within tolerance still accepted.
        result = rubric_extraction._result_from_model_content(
            self._rubric(totalMarks=10.0))
        self.assertTrue(result.success)

    def test_valid_rubric_still_accepted(self):
        result = rubric_extraction._result_from_model_content(
            self._rubric())
        self.assertTrue(result.success)


if __name__ == "__main__":
    unittest.main()
