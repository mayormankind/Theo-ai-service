"""Synthetic fixtures mirroring production merged-answer shapes.

No student data: every answer body is generated filler. Shapes covered:
variant headings (QUESTION 1A, (3B), [AA3]), headings embedded in the
previous paragraph, header-only fragments before the real answer,
sub-part continuations after another question, repeated page headers,
choose-3-of-5 without LLM fallback, LLM output repair, and scoped
needs-review warnings (uncertain labels only, never the whole script).
"""
import unittest
from unittest import mock

import app.services.segmentation_service as seg
from app.services.segmentation_service import segment_answers_with_warnings

def body(tag):
    return (f"{tag} explains the synthetic concept with enough supporting "
            f"detail to count as a real examination answer here. ") * 3

class VariantHeadingTests(unittest.TestCase):
    def test_question_1a_bracket_3b_aa3(self):
        text = ("NUMBERS OF THE ANSWERS\n1, 3, 4\n"
                "QUESTION 1A\n" + body("Alpha") + "\n"
                "(3B)\n" + body("Gamma") + "\n"
                "[AA4]\n" + body("Delta"))
        segments, warnings = segment_answers_with_warnings(text, ["1","2","3","4","5"])
        self.assertEqual(sorted(segments), ["1","3","4"])
        self.assertIn("Alpha", segments["1"])
        self.assertIn("Gamma", segments["3"])
        self.assertIn("Delta", segments["4"])
        self.assertEqual(warnings, [])

    def test_word_number_and_markdown_heading(self):
        text = "**QUESTION ONE**\n" + body("Alpha") + "\n## Question 2\n" + body("Beta")
        segments, warnings = segment_answers_with_warnings(text, ["1","2"])
        self.assertIn("Alpha", segments["1"]); self.assertIn("Beta", segments["2"])
        self.assertEqual(warnings, [])

class EmbeddedHeadingTests(unittest.TestCase):
    def test_headings_inside_last_segment_split(self):
        # Production shape: every heading ended up inside Q5's segment.
        text = ("NUMBERS OF THE ANSWERS\n2, 4, 5\n"
                "Question 5\n" + body("Echo") +
                " QUESTION 2: " + body("Beta") +
                " QUESTION 4: " + body("Delta"))
        segments, warnings = segment_answers_with_warnings(text, ["1","2","3","4","5"])
        self.assertEqual(sorted(segments), ["2","4","5"])
        self.assertIn("Beta", segments["2"]); self.assertNotIn("Beta", segments["5"])
        self.assertIn("Delta", segments["4"])
        self.assertEqual(warnings, [])

    def test_cross_reference_is_not_a_heading(self):
        text = ("NUMBERS OF THE ANSWERS\n1, 3, 4\n"
                "Question 1\nAs Question 2 shows in the textbook, " + body("Alpha") + "\n"
                "Question 3\n" + body("Gamma") + "\nQuestion 4\n" + body("Delta"))
        segments, warnings = segment_answers_with_warnings(text, ["1","2","3","4","5"])
        self.assertEqual(sorted(segments), ["1","3","4"])
        self.assertEqual(warnings, [])

class FragmentTests(unittest.TestCase):
    def test_header_only_fragment_then_real_answer(self):
        text = ("QUESTION 1\nPage 2\nQuestion 4\n" + body("Delta") +
                "\nQUESTION 1A\n" + body("Alpha") +
                "\nQuestion 3\n" + body("Gamma"))
        segments, warnings = segment_answers_with_warnings(text, ["1","2","3","4","5"])
        self.assertIn("Alpha", segments["1"])
        self.assertIn("Delta", segments["4"])
        self.assertNotIn("Alpha", segments["4"])

    def test_subpart_continuation_after_other_question(self):
        text = ("1a " + body("Alpha") + "\nQuestion 2\n" + body("Beta") +
                "\n1b " + body("AlphaPartTwo"))
        segments, warnings = segment_answers_with_warnings(text, ["1","2"])
        self.assertIn("AlphaPartTwo", segments["1"])
        self.assertNotIn("AlphaPartTwo", segments["2"])

    def test_repeated_page_headers_ignored(self):
        text = ("Question 1\n" + body("Alpha") + "\nPage 2\nQuestion No. Mark\n"
                "IFS 207\nQuestion 3\n" + body("Gamma") +
                "\nPage 3\nQuestion 4\n" + body("Delta"))
        segments, warnings = segment_answers_with_warnings(text, ["1","2","3","4","5"])
        self.assertEqual(sorted(segments), ["1","3","4"])
        self.assertNotIn("Question No", segments["1"])

class FallbackTriggerTests(unittest.TestCase):
    def test_two_of_five_no_attempted_no_llm(self):
        text = "Question 2\n" + body("Beta") + "\nQuestion 5\n" + body("Echo")
        with mock.patch.object(seg, "intelligent_segmentation_fallback",
                               side_effect=AssertionError("LLM must not run")):
            segments, warnings = segment_answers_with_warnings(text, ["1","2","3","4","5"])
        self.assertEqual(sorted(segments), ["2","5"])

    def test_llm_output_repaired_and_warnings_scoped(self):
        text = "No usable headings in this synthetic script. " + body("Alpha")
        llm = {"5": body("Echo") + " QUESTION 2: " + body("Beta"),
               "3": "", "4": body("Delta")}
        with mock.patch.object(seg, "intelligent_segmentation_fallback", return_value=llm):
            segments, warnings = segment_answers_with_warnings(
                "NUMBERS OF THE ANSWERS\n2, 3, 4, 5\n" + text, ["1","2","3","4","5"])
        self.assertIn("Beta", segments["2"])
        self.assertNotIn("Beta", segments["5"])
        flagged = {w["question"] for w in warnings}
        self.assertIn("3", flagged)          # attempted but empty
        self.assertNotIn("5", flagged)       # clean after repair
        self.assertNotIn("4", flagged)
        self.assertNotIn(None, flagged)      # never whole-script

if __name__ == "__main__":
    unittest.main()
