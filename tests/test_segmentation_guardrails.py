"""Segmentation guardrail tests (stdlib unittest, no network, no LLM).

The LLM fallback is always mocked: these tests check that warnings flag a
possible merged/missing answer for lecturer review, and that segmentation
itself (which answer text belongs to which question) is never silently
changed by a warning.
"""
import importlib.util
import unittest
from unittest import mock

import app.services.segmentation_service as seg
from app.services.segmentation_service import (
    SegmentationError,
    extract_attempted_labels,
    intelligent_segmentation_fallback,
    segment_answers,
    segment_answers_with_warnings,
)

LONG = (
    "This answer explains the concept in enough detail to count as a "
    "real examination answer with supporting points. "
) * 3


def codes(warnings):
    return [w["code"] for w in warnings]


def find(warnings, code, question=None):
    return [
        w for w in warnings
        if w["code"] == code and (question is None or w["question"] == question)
    ]


class AttemptedHeaderTests(unittest.TestCase):
    def test_comma_separated_on_next_line(self):
        text = (
            "NUMBERS OF THE ANSWERS in the order in which they have been written\n"
            "1, 3, 4\nQuestion 1\n" + LONG
        )
        self.assertEqual(extract_attempted_labels(text), ["1", "3", "4"])

    def test_numbers_on_heading_line(self):
        text = "NUMBERS OF THE ANSWERS: 1 3 4\nQuestion 1\n" + LONG
        self.assertEqual(extract_attempted_labels(text), ["1", "3", "4"])

    def test_subpart_tokens(self):
        text = "NUMBERS OF THE ANSWERS\n1a 2b 4\nQuestion 1\n" + LONG
        self.assertEqual(extract_attempted_labels(text), ["1a", "2b", "4"])

    def test_descriptive_line_then_space_list(self):
        text = (
            "NUMBERS OF THE ANSWERS\n"
            "in the order in which they have been written\n"
            "2 4 5\nQuestion 2\n" + LONG
        )
        self.assertEqual(extract_attempted_labels(text), ["2", "4", "5"])

    def test_attempted_heading_variant_with_and(self):
        text = "Questions attempted\n1, 3 and 4\nQuestion 1\n" + LONG
        self.assertEqual(extract_attempted_labels(text), ["1", "3", "4"])

    def test_no_header_no_labels(self):
        self.assertEqual(extract_attempted_labels("Question 1\n" + LONG), [])

    def test_attempted_list_is_not_mistaken_for_answer_markers(self):
        # "1a 2b" in the header must not become the Question 1/2 segments.
        text = (
            "NUMBERS OF THE ANSWERS\n1a 2b\n"
            "1a First real answer. " + LONG + "\n"
            "2b Second real answer. " + LONG
        )
        segments, warnings = segment_answers_with_warnings(text, ["1", "2"])
        self.assertIn("First real answer", segments["1"])
        self.assertIn("Second real answer", segments["2"])
        self.assertEqual(warnings, [])


class MergedAnswerTests(unittest.TestCase):
    def test_midline_question_heading_flags_merge_without_splitting(self):
        text = (
            "NUMBERS OF THE ANSWERS\n1, 2, 3\n"
            "Question 1\n" + LONG + "\n"
            "Question 3\n" + LONG + " Question 2 " + LONG
        )
        segments, warnings = segment_answers_with_warnings(text, ["1", "2", "3"])
        # No auto-split: Question 2 text stays inside Question 3.
        self.assertEqual(sorted(segments), ["1", "3"])
        self.assertIn("Question 2", segments["3"])
        merged = find(warnings, "possible_merged_answer", "2")
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0]["suspected_merged_into"], "3")
        attempted = find(warnings, "attempted_no_segment", "2")
        self.assertEqual(len(attempted), 1)
        self.assertEqual(
            attempted[0]["reason"],
            "Question 2 was listed as attempted, but no separate answer was "
            "found. It may have been merged into another answer. Please "
            "check the script before finalising.",
        )

    def test_flagship_choose_three_of_five_with_merge(self):
        # JF512419315 shape: attempted 1, 3, 4; Question 1 heading embedded
        # inside Question 3's paragraph. Deterministic embedded-heading
        # split recovers it; no LLM fallback, no needs-review flags.
        text = (
            "NUMBERS OF THE ANSWERS in the order in which they have been written\n"
            "1, 3, 4\n"
            "Question 3\n" + LONG + " QUESTION 1: " + LONG + "\n"
            "Question 4\n" + LONG
        )
        with mock.patch.object(
            seg, "intelligent_segmentation_fallback",
            side_effect=AssertionError("LLM must not run"),
        ):
            segments, warnings = segment_answers_with_warnings(
                text, ["1", "2", "3", "4", "5"]
            )
        self.assertEqual(sorted(segments), ["1", "3", "4"])
        self.assertEqual(warnings, [])

    def test_duplicate_strong_heading_is_continuation_fragment(self):
        for heading in ("Question 1", "Answer 1", "No. 1"):
            with self.subTest(heading=heading):
                text = (
                    "Question 1\n" + LONG + "\n"
                    "Question 2\n" + LONG + "\n"
                    + heading + "\nContinuation of the first answer. " + LONG + "\n"
                    "Question 3\n" + LONG
                )
                segments, warnings = segment_answers_with_warnings(
                    text, ["1", "2", "3"]
                )
                # Repeated strong heading is a continuation fragment: it
                # appends to its own question instead of merging into Q2.
                self.assertIn("Continuation of the first answer", segments["1"])
                self.assertNotIn("Continuation of the first answer", segments["2"])
                self.assertEqual(find(warnings, "possible_merged_answer", "1"), [])

    def test_midline_bare_number_only_when_expected_and_missing(self):
        text = (
            "NUMBERS OF THE ANSWERS\n1, 2, 3\n"
            "Question 2\n" + LONG + "\n"
            "Question 3\n" + LONG + " 1. The first point is explained here. " + LONG
        )
        segments, warnings = segment_answers_with_warnings(text, ["1", "2", "3"])
        merged = find(warnings, "possible_merged_answer", "1")
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0]["suspected_merged_into"], "3")

    def test_cross_reference_to_unattempted_question_not_flagged(self):
        text = (
            "NUMBERS OF THE ANSWERS\n1, 3, 4\n"
            "Question 1\n" + LONG + "\n"
            "Question 3\nAs Question 2 shows in the textbook, " + LONG + "\n"
            "Question 4\n" + LONG
        )
        segments, warnings = segment_answers_with_warnings(
            text, ["1", "2", "3", "4", "5"]
        )
        self.assertEqual(sorted(segments), ["1", "3", "4"])
        self.assertEqual(warnings, [])


class MarkerFormatTests(unittest.TestCase):
    def test_marker_formats(self):
        cases = {
            "bare subpart": "1a First answer. {long}\n2b Second answer. {long}",
            "colon": "1: First answer. {long}\n2: Second answer. {long}",
            "close bracket": "1] First answer. {long}\n2] Second answer. {long}",
            "circled digits": "① First answer. {long}\n② Second answer. {long}",
            "question word": "Question 1 First answer. {long}\nQuestion 2 Second answer. {long}",
        }
        for name, template in cases.items():
            with self.subTest(format=name):
                text = template.format(long=LONG)
                segments, warnings = segment_answers_with_warnings(text, ["1", "2"])
                self.assertIn("First answer", segments["1"])
                self.assertIn("Second answer", segments["2"])
                self.assertEqual(warnings, [])

    def test_script_starting_with_bare_subparts_is_not_stripped(self):
        text = (
            "1a First part answer. " + LONG + "\n"
            "1b Second part answer. " + LONG + "\n"
            "Question 2\n" + LONG
        )
        segments, warnings = segment_answers_with_warnings(text, ["1", "2"])
        self.assertIn("First part answer", segments["1"])
        self.assertIn("Second part answer", segments["1"])
        self.assertIn("2", segments)
        self.assertEqual(warnings, [])

    def test_time_like_colon_is_not_a_marker(self):
        text = (
            "Question 1\nThe ratio 1:30 was used in the experiment. " + LONG + "\n"
            "Question 2\n" + LONG
        )
        segments, warnings = segment_answers_with_warnings(text, ["1", "2"])
        self.assertIn("1:30", segments["1"])
        self.assertEqual(warnings, [])


class GuardrailWarningTests(unittest.TestCase):
    def test_too_short_segment_discarded_with_warning(self):
        text = (
            "Question 1\n" + LONG + "\n"
            "Question 2\nYes.\n"
            "Question 3\n" + LONG
        )
        segments, warnings = segment_answers_with_warnings(text, ["1", "2", "3"])
        self.assertEqual(sorted(segments), ["1", "3"])
        short = find(warnings, "segment_too_short_discarded", "2")
        self.assertEqual(len(short), 1)
        self.assertIn("very short answer", short[0]["reason"])

    def test_unnumbered_heading_inferred_in_document_order(self):
        text = (
            "Question 1\nFirst answer. " + LONG + "\n"
            "QUESTION\nMiddle answer. " + LONG + "\n"
            "Question 3\nThird answer. " + LONG
        )
        segments, warnings = segment_answers_with_warnings(text, ["1", "2", "3"])
        self.assertEqual(list(segments), ["1", "2", "3"])
        self.assertIn("Middle answer", segments["2"])
        self.assertNotIn("Middle answer", segments["1"])
        # Inferred label is a guess: flagged needs-review, not silent.
        inferred = find(warnings, "unlabeled_heading_inferred", "2")
        self.assertEqual(len(inferred), 1)

    def test_normal_choose_three_of_five_has_no_warnings(self):
        text = (
            "NUMBERS OF THE ANSWERS in the order in which they have been written\n"
            "1, 3, 4\n"
            "Question 1\n" + LONG + "\n"
            "Question 3\n" + LONG + "\n"
            "Question 4\n" + LONG
        )
        segments, warnings = segment_answers_with_warnings(
            text, ["1", "2", "3", "4", "5"]
        )
        self.assertEqual(sorted(segments), ["1", "3", "4"])
        self.assertEqual(warnings, [])

    def test_long_answer_alone_is_not_a_warning(self):
        text = (
            "Question 1\n" + LONG * 6 + "\n"
            "Question 2\n" + LONG + "\n"
            "Question 3\n" + LONG
        )
        segments, warnings = segment_answers_with_warnings(text, ["1", "2", "3"])
        self.assertEqual(sorted(segments), ["1", "2", "3"])
        self.assertEqual(warnings, [])

    def test_length_supports_existing_merged_warning(self):
        text = (
            "NUMBERS OF THE ANSWERS\n1, 2, 3, 4\n"
            "Question 1\n" + LONG + "\n"
            "Question 3\n" + LONG * 6 + " Question 2 " + LONG + "\n"
            "Question 4\n" + LONG
        )
        segments, warnings = segment_answers_with_warnings(
            text, ["1", "2", "3", "4"]
        )
        merged = find(warnings, "possible_merged_answer", "2")
        self.assertEqual(len(merged), 1)
        self.assertIn("much longer than the others", merged[0]["reason"])

    def test_llm_fallback_warning(self):
        # Clean fallback split: no question is flagged. Only genuinely
        # uncertain labels (attempted but empty/tiny/merged) are scoped.
        text = "An answer with no headings at all. " + LONG
        with mock.patch.object(
            seg, "intelligent_segmentation_fallback",
            return_value={"1": LONG, "2": LONG},
        ):
            segments, warnings = segment_answers_with_warnings(text, ["1", "2"])
        self.assertEqual(sorted(segments), ["1", "2"])
        self.assertEqual(find(warnings, "llm_fallback_segmentation"), [])

    def test_segment_answers_still_returns_bare_dict(self):
        text = "Question 1\n" + LONG + "\nQuestion 2\n" + LONG
        segments = segment_answers(text, ["1", "2"])
        self.assertIsInstance(segments, dict)
        self.assertEqual(sorted(segments), ["1", "2"])


class UncategorizedWipeTests(unittest.TestCase):
    """Regression: fallback failure used to return {"Uncategorized": text},
    which graded every question 0 and replaced the previous result."""

    def test_fallback_raises_when_client_unavailable(self):
        from app.services.provider import ProviderUnavailable
        with mock.patch.object(
            seg, "get_openai_client", side_effect=ProviderUnavailable("down")
        ):
            with self.assertRaises(SegmentationError):
                intelligent_segmentation_fallback(LONG, ["1", "2"])

    def test_fallback_raises_on_provider_error(self):
        broken = mock.Mock()
        broken.chat.completions.create.side_effect = RuntimeError("down")
        with mock.patch.object(seg, "get_openai_client", return_value=broken):
            with self.assertRaises(SegmentationError):
                intelligent_segmentation_fallback(LONG, ["1", "2"])

    def _client_returning(self, payload):
        client = mock.Mock()
        message = mock.Mock()
        message.content = payload
        client.chat.completions.create.return_value = mock.Mock(
            choices=[mock.Mock(message=message, finish_reason="stop")]
        )
        return client

    def test_fallback_rejects_uncategorized_only(self):
        client = self._client_returning('{"Uncategorized": "whole script"}')
        with mock.patch.object(seg, "get_openai_client", return_value=client):
            with self.assertRaises(SegmentationError):
                intelligent_segmentation_fallback(LONG, ["1", "2"])

    def test_fallback_drops_invented_labels(self):
        client = self._client_returning(
            '{"1": "real answer", "9": "invented", "Uncategorized": "blob"}'
        )
        with mock.patch.object(seg, "get_openai_client", return_value=client):
            result = intelligent_segmentation_fallback(LONG, ["1", "2"])
        self.assertEqual(result, {"1": "real answer"})

    def test_no_headings_and_fallback_down_raises_not_blob(self):
        text = "An answer with no headings at all. " + LONG
        with mock.patch.object(
            seg, "intelligent_segmentation_fallback",
            side_effect=SegmentationError("down"),
        ):
            with self.assertRaises(SegmentationError):
                segment_answers_with_warnings(text, ["1", "2"])

    def test_heuristic_segments_kept_when_fallback_down(self):
        # Heuristic finds 1 of 4 labels (misses > half), so the LLM
        # fallback runs; when it fails the heuristic split is kept
        # with a warning instead of failing or returning a blob.
        text = "Question 1\n" + LONG
        with mock.patch.object(
            seg, "intelligent_segmentation_fallback",
            side_effect=SegmentationError("down"),
        ):
            segments, warnings = segment_answers_with_warnings(
                text, ["1", "2", "3", "4"]
            )
        self.assertIn("1", segments)
        self.assertNotIn("Uncategorized", segments)
        self.assertIn("llm_fallback_segmentation", codes(warnings))

    def test_short_text_returns_no_segments_not_blob(self):
        segments, _warnings = segment_answers_with_warnings("Q1", ["1", "2"])
        self.assertEqual(segments, {})


@unittest.skipUnless(
    importlib.util.find_spec("pydantic"), "pydantic not installed"
)
class ResponseModelTests(unittest.TestCase):
    def test_new_fields_are_optional_with_safe_defaults(self):
        from app.models.response_models import GradeResponse, QuestionResult

        result = QuestionResult(
            question="1", score=0.0, confidence=0.0, breakdown=[]
        )
        self.assertFalse(result.needs_review)
        self.assertIsNone(result.review_reason)
        response = GradeResponse(student_id="X", questions=[result])
        self.assertEqual(response.segmentation_warnings, [])


if __name__ == "__main__":
    unittest.main()
