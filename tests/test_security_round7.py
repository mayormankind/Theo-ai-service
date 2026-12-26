"""Round-7 regression tests. Provider calls are always mocked.

Covers: every excess/unmatched bare heading (QUESTION/QTN/ANSWER)
warns individually instead of silently merging/dropping, valid
labelled segmentation unchanged, the backward-compatible /segment
warnings contract (bare dict by default, opt-in warnings shape),
/grade needs-review propagation and OCR warning allowlist, parser
retryable classification, honest image-token cost estimation with
rescaled budgets, rubric empty-shell rejection, similarity blanks,
MediaBox geometry leftovers, and the digest-pinned Dockerfile.
"""
import json
import os
import pathlib
import re
import unittest
from unittest import mock

os.environ.setdefault("ENVIRONMENT", "test")
os.environ.setdefault(
    "AI_SERVICE_SHARED_SECRET", "9f2c7a1e4b8d6053f7a2c9e1b4d60853f7a2c9e1b4d6053a7"
)

from fastapi.testclient import TestClient  # noqa: E402

from app import security  # noqa: E402
from app.main import app  # noqa: E402
from app.routes import grading as grading_route  # noqa: E402
from app.routes import rubric_extraction  # noqa: E402
from app.routes import similarity as similarity_route  # noqa: E402
from app.services import ocr_service, provider  # noqa: E402
from app.services.segmentation_service import (  # noqa: E402
    segment_answers,
    segment_answers_with_warnings,
)
from app.utils import parser_sandbox, parser_worker, uploads  # noqa: E402
from app.utils.uploads import InvalidUpload, pdf_geometry  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
AUTH = {"x-theograder-ai-secret": os.environ["AI_SERVICE_SHARED_SECRET"]}
LONG = "This is a substantial answer with enough content to grade. " * 3
VECTOR = [0.1] * 1536


def codes(warnings):
    return [(w["code"], w["question"], w.get("occurrence"))
            for w in warnings]


class ExcessBareHeadingTests(unittest.TestCase):
    def test_every_excess_heading_warns_individually(self):
        text = ("Question 1\n" + LONG + "\nQUESTION\n" + LONG
                + "\nQTN\n" + LONG + "\nANSWER\n" + LONG)
        segments, warnings = segment_answers_with_warnings(text, ["1"])
        self.assertEqual(sorted(segments), ["1"])
        self.assertEqual(codes(warnings), [
            ("unlabeled_heading_unassigned", None, 1),
            ("unlabeled_heading_unassigned", None, 2),
            ("unlabeled_heading_unassigned", None, 3),
        ])

    def test_inferred_then_excess(self):
        text = ("Question 1\n" + LONG + "\nQUESTION\n" + LONG
                + "\nQUESTION\n" + LONG)
        segments, warnings = segment_answers_with_warnings(
            text, ["1", "2"])
        self.assertEqual(sorted(segments), ["1", "2"])
        self.assertEqual(codes(warnings), [
            ("unlabeled_heading_inferred", "2", 1),
            ("unlabeled_heading_unassigned", None, 2),
        ])

    def test_excess_before_labelled_heading_warns(self):
        text = ("QUESTION\n" + LONG + "\nQuestion 1\n" + LONG
                + "\nANSWER\n" + LONG)
        segments, warnings = segment_answers_with_warnings(text, ["1"])
        self.assertEqual(sorted(segments), ["1"])
        self.assertEqual(codes(warnings), [
            ("unlabeled_heading_unassigned", None, 1),
            ("unlabeled_heading_unassigned", None, 2),
        ])

    def test_no_expected_labels_bare_headings_warn(self):
        text = ("Question 1\n" + LONG + "\nQUESTION\n" + LONG
                + "\nQTN\n" + LONG)
        segments, warnings = segment_answers_with_warnings(text, None)
        self.assertEqual(sorted(segments), ["1"])
        self.assertEqual(codes(warnings), [
            ("unlabeled_heading_unassigned", None, 1),
            ("unlabeled_heading_unassigned", None, 2),
        ])

    def test_valid_labelled_segmentation_unchanged(self):
        text = ("Question 1\n" + LONG + "\nQuestion 2\n" + LONG
                + "\nQuestion 3\n" + LONG)
        segments, warnings = segment_answers_with_warnings(
            text, ["1", "2", "3"])
        self.assertEqual(sorted(segments), ["1", "2", "3"])
        self.assertEqual(warnings, [])
        # Bare-dict helper shape is unchanged for existing callers.
        self.assertEqual(segment_answers(text, ["1", "2", "3"]),
                         segments)


class SegmentContractTests(unittest.TestCase):
    def setUp(self):
        security.reset_security_state_for_tests()
        self.client = TestClient(app, raise_server_exceptions=False)
        self.text = ("Question 1\n" + LONG + "\nQUESTION\n" + LONG
                     + "\nANSWER\n" + LONG)

    def tearDown(self):
        security.reset_security_state_for_tests()

    def test_default_response_is_bare_dict(self):
        resp = self.client.post(
            "/segment",
            json={"raw_text": self.text, "expected_labels": ["1"]},
            headers=AUTH)
        self.assertEqual(resp.status_code, 200, resp.text)
        body = resp.json()
        self.assertEqual(sorted(body), ["1"])
        self.assertIsInstance(body["1"], str)

    def test_include_warnings_shape(self):
        resp = self.client.post(
            "/segment",
            json={"raw_text": self.text, "expected_labels": ["1"],
                  "include_warnings": True},
            headers=AUTH)
        self.assertEqual(resp.status_code, 200, resp.text)
        body = resp.json()
        self.assertEqual(sorted(body["segments"]), ["1"])
        self.assertTrue(body["needs_review"])
        self.assertEqual(
            [(w["code"], w["question"], w["occurrence"])
             for w in body["segmentation_warnings"]],
            [("unlabeled_heading_unassigned", None, 1),
             ("unlabeled_heading_unassigned", None, 2)])

    def test_include_warnings_clean_split(self):
        resp = self.client.post(
            "/segment",
            json={"raw_text": "Question 1\n" + LONG,
                  "expected_labels": ["1"],
                  "include_warnings": True},
            headers=AUTH)
        self.assertEqual(resp.status_code, 200, resp.text)
        body = resp.json()
        self.assertEqual(body["segmentation_warnings"], [])
        self.assertFalse(body["needs_review"])


class GradeWarningPropagationTests(unittest.TestCase):
    def setUp(self):
        security.reset_security_state_for_tests()
        self.client = TestClient(app, raise_server_exceptions=False)
        self.rubric = {"1": [{"point": "concept", "weight": 1,
                              "questionMaxScore": 10}]}

    def tearDown(self):
        security.reset_security_state_for_tests()

    def _grade(self, data):
        with mock.patch.object(grading_route, "get_embeddings",
                               return_value=[VECTOR, VECTOR]):
            return self.client.post("/grade", data=data, headers=AUTH)

    def test_excess_heading_needs_review_everywhere(self):
        resp = self._grade({
            "rubric_str": json.dumps(self.rubric),
            "extracted_text": ("Question 1\n" + LONG + "\nQUESTION\n"
                               + LONG + "\nANSWER\n" + LONG),
        })
        self.assertEqual(resp.status_code, 200, resp.text)
        body = resp.json()
        self.assertTrue(body["needs_review"])
        self.assertTrue(body["questions"][0]["needs_review"])
        unassigned = [w for w in body["segmentation_warnings"]
                      if w["code"] == "unlabeled_heading_unassigned"]
        self.assertEqual([w["occurrence"] for w in unassigned], [1, 2])

    def test_supplied_warning_reason_never_echoed(self):
        supplied = [{"code": "ocr_low_quality", "page": 1,
                     "reason": "RAW CALLER TEXT SHOULD NOT ECHO"}]
        resp = self._grade({
            "rubric_str": json.dumps(self.rubric),
            "extracted_text": "Question 1\n" + LONG,
            "ocr_warnings": json.dumps(supplied),
        })
        self.assertEqual(resp.status_code, 200, resp.text)
        self.assertNotIn("RAW CALLER TEXT", resp.text)
        self.assertEqual(resp.json()["ocr_warnings"][0]["code"],
                         "ocr_low_quality")

    def test_unknown_supplied_warning_code_422(self):
        supplied = [{"code": "made_up_code", "reason": "x"}]
        resp = self._grade({
            "rubric_str": json.dumps(self.rubric),
            "extracted_text": "Question 1\n" + LONG,
            "ocr_warnings": json.dumps(supplied),
        })
        self.assertEqual(resp.status_code, 422)


class ParserRetryableTests(unittest.TestCase):
    def test_worker_retryable_flag_honoured_only_as_bool(self):
        replies = [
            ({"ok": False, "error": "Could not read the file.",
              "retryable": True}, True),
            ({"ok": False, "error": "Could not read the PDF file.",
              "retryable": False}, False),
            ({"ok": False, "error": "student text echoed",
              "retryable": "yes"}, False),
        ]
        for reply, expected in replies:
            with mock.patch.object(
                    parser_sandbox, "run_capped",
                    return_value=json.dumps(reply).encode()):
                with self.assertRaises(
                        parser_sandbox.ParserError) as ctx:
                    parser_sandbox.run_parser("pdf_page_count", b"%PDF-x")
            self.assertEqual(ctx.exception.retryable, expected, reply)
            self.assertNotIn("student text", str(ctx.exception))

    def test_malformed_child_reply_is_retryable(self):
        for raw in (b"not json", b"[1,2]", b'{"ok": true}'):
            with mock.patch.object(parser_sandbox, "run_capped",
                                   return_value=raw):
                with self.assertRaises(
                        parser_sandbox.ParserError) as ctx:
                    parser_sandbox.run_parser("pdf_page_count", b"%PDF-x")
            self.assertTrue(ctx.exception.retryable, raw)

    def test_worker_memory_error_reply_retryable(self):
        import io
        import sys

        header = json.dumps({"op": "pdf_page_count", "args": {}}).encode()
        stdin = io.BytesIO(header + b"\n%PDF-x")
        stdout = io.StringIO()
        with mock.patch.object(parser_worker, "_apply_rlimits"), \
                mock.patch.dict(
                    parser_worker._OPS,
                    {"pdf_page_count": mock.Mock(
                        side_effect=MemoryError())}), \
                mock.patch.object(sys, "stdin",
                                  mock.Mock(buffer=stdin)), \
                mock.patch.object(sys, "stdout", stdout):
            self.assertEqual(parser_worker.main(), 0)
        reply = json.loads(stdout.getvalue())
        self.assertFalse(reply["ok"])
        self.assertTrue(reply["retryable"])

    def test_signal_killed_child_is_retryable(self):
        proc = mock.Mock()
        proc.returncode = -9
        proc.stdin = mock.Mock()
        proc.stdout = mock.Mock()
        proc.stdout.fileno.return_value = 0
        proc.poll.return_value = -9
        with mock.patch.object(parser_sandbox.subprocess, "Popen",
                               return_value=proc), \
                mock.patch.object(parser_sandbox.select, "select",
                                  return_value=([0], [], [])), \
                mock.patch.object(parser_sandbox.os, "read",
                                  return_value=b""):
            with self.assertRaises(parser_sandbox.ParserError) as ctx:
                parser_sandbox.run_capped(
                    ["x"], b"y", timeout=5, max_output=1024, env={})
        self.assertTrue(ctx.exception.retryable)


class CostEstimationTests(unittest.TestCase):
    def test_image_cost_is_honest_tile_estimate(self):
        # 2833 base + 6 tiles * 5667 + 4096 output cap.
        self.assertEqual(provider.estimate_image_cost(12345),
                         2833 + 6 * 5667 + 4096)
        # Not proportional to caller-controlled file bytes.
        self.assertEqual(provider.estimate_image_cost(1),
                         provider.estimate_image_cost(10_000_000))

    def test_defaults_cover_legitimate_maximum(self):
        legit = (40 * (provider.estimate_image_cost() + 250)
                 + (200_000 // 4 + 8192) + 75_000 + 125_000)
        self.assertGreaterEqual(
            provider.DEFAULT_MAX_COST_UNITS_PER_REQUEST, legit)
        self.assertGreaterEqual(
            provider.DEFAULT_GLOBAL_COST_UNITS_PER_HOUR,
            6 * provider.DEFAULT_MAX_COST_UNITS_PER_REQUEST)


class RubricEmptyTests(unittest.TestCase):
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

    def test_empty_shell_rubrics_rejected(self):
        cases = [
            self._rubric(totalMarks=0),
            self._rubric(questions=[{
                "questionNumber": "Q1", "questionText": "Define x",
                "maxScore": 10, "parts": []}]),
            self._rubric(questions=[{
                "questionNumber": "Q1", "questionText": "Define x",
                "maxScore": 0,
                "parts": [{"label": "a", "expectedAnswer": "x",
                           "keyPoints": ["x"], "marks": 0}]}]),
            self._rubric(questions=[{
                "questionNumber": "Q1", "questionText": "Define x",
                "maxScore": 10,
                "parts": [{"label": "a", "expectedAnswer": "",
                           "keyPoints": [], "marks": 10}]}]),
            self._rubric(questions=[{
                "questionNumber": "Q1", "questionText": "Define x",
                "maxScore": 10,
                "parts": [{"label": "a", "expectedAnswer": "x",
                           "keyPoints": ["  "], "marks": 10}]}]),
        ]
        for content in cases:
            with self.assertRaises(Exception, msg=content):
                rubric_extraction._result_from_model_content(content)

    def test_valid_rubric_still_accepted(self):
        result = rubric_extraction._result_from_model_content(
            self._rubric())
        self.assertTrue(result.success)


class SimilarityBlankTests(unittest.TestCase):
    def setUp(self):
        security.reset_security_state_for_tests()
        self.client = TestClient(app, raise_server_exceptions=False)

    def tearDown(self):
        security.reset_security_state_for_tests()

    def test_mixed_blank_point_flagged_no_provider_call(self):
        with mock.patch.object(similarity_route, "get_embeddings") as emb:
            resp = self.client.post(
                "/similarity",
                json={"student_answer": "real answer",
                      "rubric": ["concept", "\t\n "]},
                headers=AUTH)
        self.assertEqual(resp.status_code, 200, resp.text)
        body = resp.json()
        self.assertEqual(body["similarities"], [0.0, 0.0])
        self.assertTrue(body["needs_review"])
        self.assertGreaterEqual(body["empty_inputs"], 1)
        emb.assert_not_called()


class MediaBoxGeometryTests(unittest.TestCase):
    def _pdf(self, media=(0, 0, 612, 792), crop=None):
        import io

        import pypdf
        from pypdf.generic import RectangleObject

        writer = pypdf.PdfWriter()
        page = writer.add_blank_page(width=612, height=792)
        page.mediabox = RectangleObject(media)
        if crop is not None:
            page.cropbox = RectangleObject(crop)
        buf = io.BytesIO()
        writer.write(buf)
        return buf.getvalue()

    def test_offset_origin_box_uses_dimensions(self):
        # Non-zero lower-left: width/height are differences, and a
        # negative origin must not shrink the budgeted size.
        self.assertEqual(
            pdf_geometry(self._pdf(media=(-612, -792, 0, 0)), 1),
            [(8.5, 11.0)])

    def test_zero_area_box_rejected(self):
        with self.assertRaises(InvalidUpload):
            pdf_geometry(self._pdf(media=(0, 0, 0, 792)), 1)


class FinishReasonAllowlistTests(unittest.TestCase):
    def test_raw_provider_finish_reason_not_propagated(self):
        choice = mock.Mock()
        choice.finish_reason = "RAW_PROVIDER_TEXT"
        choice.message.content = "partial"
        client = mock.Mock()
        client.chat.completions.create.return_value = mock.Mock(
            choices=[choice])
        import io

        from PIL import Image

        buf = io.BytesIO()
        Image.new("RGB", (10, 10), "white").save(buf, format="PNG")
        with mock.patch.object(ocr_service, "get_openai_client",
                               return_value=client):
            _text, status = ocr_service.extract_page_text_with_status(
                buf.getvalue())
        self.assertEqual(status["finish_reason"], "unknown")
        self.assertTrue(status["truncated"])


class DockerfileTests(unittest.TestCase):
    def test_base_image_digest_pinned(self):
        dockerfile = (ROOT / "Dockerfile").read_text()
        self.assertRegex(
            dockerfile,
            r"FROM python:3\.11\.11-slim-bookworm@sha256:[0-9a-f]{64}")
        # Port stays quoted (round-6) in both entry points.
        self.assertIn('--port \\"${PORT:-8000}\\"', dockerfile)
        self.assertIn('"${PORT:-8000}"',
                      (ROOT / "start.sh").read_text())
        self.assertIsNotNone(re.search(r"EXPOSE 8000", dockerfile))


if __name__ == "__main__":
    unittest.main()
