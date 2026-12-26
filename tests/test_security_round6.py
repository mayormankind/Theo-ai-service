"""Round-6 regression tests. Provider calls are always mocked.

Covers: any non-"stop" finish_reason treated as truncated/failed on
every provider path (OCR, rubric extraction text+image, segmentation
fallback, identity), /grade ocr_warnings passthrough (supplied and
detected) with a top-level needs_review signal, and the feasible
lows: rubric truncation, empty similarity, parser error
sanitisation/status, cost estimation, MediaBox geometry (inherited
box/UserUnit/rotation), bare QUESTION headings, Dockerfile port
quoting.
"""
import io
import json
import os
import pathlib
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
from app.routes import identity as identity_route  # noqa: E402
from app.routes import rubric_extraction  # noqa: E402
from app.routes import similarity as similarity_route  # noqa: E402
from app.services import ocr_service, provider  # noqa: E402
from app.services.segmentation_service import (  # noqa: E402
    SegmentationError,
    intelligent_segmentation_fallback,
    segment_answers_with_warnings,
)
from app.utils import parser_sandbox, uploads  # noqa: E402
from app.utils.uploads import InvalidUpload, pdf_geometry, pdf_text  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
SECRET = os.environ["AI_SERVICE_SHARED_SECRET"]
AUTH = {"x-theograder-ai-secret": SECRET}
LONG = (
    "This answer explains the concept in enough detail to count as a "
    "real examination answer with supporting points. "
) * 3
VECTOR = [1.0] + [0.0] * 1535
NON_STOP = ["length", "content_filter", "tool_calls", "function_call",
            None, "", "unknown_future_reason"]


def mock_client(content, finish_reason="stop"):
    message = mock.Mock()
    message.content = content
    choice = mock.Mock(message=message)
    choice.finish_reason = finish_reason
    client = mock.Mock()
    client.chat.completions.create.return_value = mock.Mock(
        choices=[choice])
    return client


def png_bytes():
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (10, 10), "white").save(buf, format="PNG")
    return buf.getvalue()


class FinishReasonOcrTests(unittest.TestCase):
    def test_every_non_stop_is_truncated(self):
        for reason in NON_STOP:
            with mock.patch.object(
                    ocr_service, "get_openai_client",
                    return_value=mock_client("partial text", reason)):
                text, status = ocr_service.extract_page_text_with_status(
                    png_bytes())
            self.assertTrue(status["truncated"], reason)
            self.assertEqual(text, "partial text", reason)

    def test_stop_is_clean(self):
        with mock.patch.object(
                ocr_service, "get_openai_client",
                return_value=mock_client("full text", "stop")):
            _text, status = ocr_service.extract_page_text_with_status(
                png_bytes())
        self.assertFalse(status["truncated"])
        self.assertFalse(status["failed"])

    def test_hybrid_warning_code_for_non_length(self):
        statuses = [("Question 1\n" + LONG,
                     {"failed": False, "truncated": True,
                      "illegible_count": 0,
                      "finish_reason": "content_filter"})]
        with mock.patch.object(ocr_service, "get_openai_client",
                               return_value=mock.Mock()):
            with mock.patch.object(ocr_service, "iter_file_page_images",
                                   return_value=iter([b"p1"])):
                with mock.patch.object(
                        ocr_service, "extract_page_text_with_status",
                        side_effect=statuses):
                    result = ocr_service.extract_text_hybrid(b"x", "x.pdf")
        self.assertEqual([w["code"] for w in result["warnings"]],
                         ["ocr_page_incomplete"])
        self.assertTrue(result["needs_review"])
        self.assertTrue(result["truncated"])

    def test_text_only_wrapper_fails_closed(self):
        for reason in NON_STOP:
            with mock.patch.object(
                    ocr_service, "get_openai_client",
                    return_value=mock_client("CSC/21/1234", reason)):
                self.assertEqual(
                    ocr_service.extract_page_text(png_bytes()), "", reason)


RUBRIC_JSON = json.dumps({
    "title": "T", "totalMarks": 10,
    "questions": [{"questionNumber": "Q1", "questionText": "Define x",
                   "maxScore": 10,
                   "parts": [{"label": "a", "expectedAnswer": "x",
                              "keyPoints": ["x"], "marks": 10}]}],
})


class FinishReasonRubricTests(unittest.TestCase):
    def test_text_every_non_stop_rejected(self):
        for reason in NON_STOP:
            with mock.patch.object(
                    rubric_extraction, "get_openai_client",
                    return_value=mock_client(RUBRIC_JSON, reason)):
                with self.assertRaises(ValueError, msg=str(reason)):
                    rubric_extraction._extract_from_text_sync("scheme")

    def test_image_every_non_stop_rejected(self):
        for reason in NON_STOP:
            with mock.patch.object(
                    rubric_extraction, "get_openai_client",
                    return_value=mock_client(RUBRIC_JSON, reason)):
                with mock.patch.object(
                        rubric_extraction, "sanitize_image",
                        return_value=png_bytes()):
                    with self.assertRaises(ValueError, msg=str(reason)):
                        rubric_extraction._extract_from_image_sync(
                            b"x", "png")

    def test_stop_accepted_and_empty_questions_rejected(self):
        with mock.patch.object(
                rubric_extraction, "get_openai_client",
                return_value=mock_client(RUBRIC_JSON, "stop")):
            result = rubric_extraction._extract_from_text_sync("scheme")
        self.assertTrue(result.success)
        empty = json.dumps({"title": "T", "questions": [],
                            "totalMarks": 0})
        with mock.patch.object(
                rubric_extraction, "get_openai_client",
                return_value=mock_client(empty, "stop")):
            with self.assertRaises(ValueError):
                rubric_extraction._extract_from_text_sync("scheme")

    def test_overlong_text_not_silently_truncated(self):
        with self.assertRaises(ValueError):
            rubric_extraction._extract_from_text_sync(
                "x" * (rubric_extraction.MAX_RUBRIC_TEXT_CHARS + 1))

    def test_pdf_text_truncation_refused(self):
        with mock.patch.object(
                uploads, "run_parser",
                return_value={"text": "x" * 10, "truncated": True}):
            with self.assertRaises(InvalidUpload):
                pdf_text(b"%PDF-fake", 50_000)


class FinishReasonSegmentationIdentityTests(unittest.TestCase):
    def test_segmentation_every_non_stop_rejected(self):
        payload = json.dumps({"1": LONG})
        for reason in NON_STOP:
            with mock.patch(
                    "app.services.segmentation_service.get_openai_client",
                    return_value=mock_client(payload, reason)):
                with self.assertRaises(SegmentationError, msg=str(reason)):
                    intelligent_segmentation_fallback(LONG, ["1"])

    def test_identity_non_stop_never_trusts_matric(self):
        for reason in NON_STOP:
            with mock.patch.object(
                    identity_route, "process_file_to_images",
                    return_value=[png_bytes()]):
                with mock.patch.object(
                        identity_route, "extract_page_text_with_status",
                        return_value=("CSC/21/1234",
                                      {"failed": False,
                                       "truncated": True,
                                       "illegible_count": 0,
                                       "finish_reason": reason})):
                    result = identity_route._extract_identity_sync(
                        b"x", "x.png")
            self.assertIsNone(result["matric"], reason)
            self.assertEqual(result["confidence"], 0, reason)
            self.assertTrue(result["needs_review"], reason)

    def test_identity_clean_stop(self):
        with mock.patch.object(
                identity_route, "process_file_to_images",
                return_value=[png_bytes()]):
            with mock.patch.object(
                    identity_route, "extract_page_text_with_status",
                    return_value=("CSC/21/1234",
                                  {"failed": False, "truncated": False,
                                   "illegible_count": 0,
                                   "finish_reason": "stop"})):
                result = identity_route._extract_identity_sync(b"x", "x.png")
        self.assertEqual(result["matric"], "CSC/21/1234")
        self.assertFalse(result["needs_review"])


class GradeWarningsPassthroughTests(unittest.TestCase):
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

    def test_supplied_ocr_warnings_pass_through(self):
        supplied = [{"code": "ocr_page_incomplete", "page": 2,
                     "reason": "OCR output for page 2 was incomplete."}]
        resp = self._grade({
            "rubric_str": json.dumps(self.rubric),
            "extracted_text": "Question 1\n" + LONG,
            "ocr_warnings": json.dumps(supplied),
        })
        self.assertEqual(resp.status_code, 200, resp.text)
        body = resp.json()
        # Round 7: supplied warnings are allowlisted and re-issued
        # with the canonical server reason, never echoed verbatim.
        self.assertEqual(body["ocr_warnings"], [{
            "code": "ocr_page_incomplete", "page": 2,
            "reason": "OCR output for page 2 was incomplete; the "
                      "provider did not finish the page and part of "
                      "it may be missing or refused."}])
        self.assertTrue(body["needs_review"])
        self.assertTrue(body["questions"][0]["needs_review"])
        self.assertTrue(any(
            w["code"] == "ocr_page_incomplete"
            for w in body["segmentation_warnings"]))

    def test_clean_grade_top_level_needs_review_false(self):
        resp = self._grade({
            "rubric_str": json.dumps(self.rubric),
            "extracted_text": "Question 1\n" + LONG,
        })
        self.assertEqual(resp.status_code, 200, resp.text)
        body = resp.json()
        self.assertEqual(body["ocr_warnings"], [])
        self.assertFalse(body["needs_review"])

    def test_malformed_supplied_warnings_422_not_dropped(self):
        for bad in ("not json", json.dumps({"code": "x"}),
                    json.dumps([{"code": "Bad Code!", "reason": "r"}]),
                    json.dumps([{"code": "not_a_real_code",
                                 "reason": "r"}])):
            resp = self._grade({
                "rubric_str": json.dumps(self.rubric),
                "extracted_text": "Question 1\n" + LONG,
                "ocr_warnings": bad,
            })
            self.assertEqual(resp.status_code, 422, bad)


class EmptySimilarityTests(unittest.TestCase):
    def setUp(self):
        security.reset_security_state_for_tests()
        self.client = TestClient(app, raise_server_exceptions=False)

    def tearDown(self):
        security.reset_security_state_for_tests()

    def test_empty_inputs_flagged_no_provider_call(self):
        with mock.patch.object(similarity_route, "get_embeddings") as emb:
            for payload in (
                    {"student_answer": "", "rubric": ["concept"]},
                    {"student_answer": "  ", "rubric": ["concept", ""]},
                    {"student_answer": "answer", "rubric": []},
                    {"student_answer": "answer", "rubric": ["", " "]}):
                resp = self.client.post(
                    "/similarity", json=payload, headers=AUTH)
                self.assertEqual(resp.status_code, 200, resp.text)
                body = resp.json()
                self.assertTrue(body["needs_review"], payload)
                self.assertEqual(
                    body["similarities"],
                    [0.0] * len(payload["rubric"]), payload)
                self.assertGreaterEqual(body["empty_inputs"], 1, payload)
            emb.assert_not_called()


class ParserErrorTests(unittest.TestCase):
    def test_worker_message_allowlist(self):
        self.assertEqual(
            parser_sandbox._safe_parser_message(
                "Could not read the PDF file."),
            "Could not read the PDF file.")
        self.assertEqual(
            parser_sandbox._safe_parser_message(
                "PDF has too many pages (maximum 30)."),
            "PDF has too many pages (maximum 30).")
        for evil in ("student text echoed here", "x" * 500, None, 42,
                     "PDF has too many pages (maximum 9999)."):
            self.assertEqual(
                parser_sandbox._safe_parser_message(evil),
                "Could not read the file.", repr(evil))

    def test_retryable_parser_error_maps_to_503(self):
        err = parser_sandbox.ParserError("Could not read the file.",
                                         retryable=True)
        with mock.patch.object(uploads, "run_parser", side_effect=err):
            with self.assertRaises(InvalidUpload) as ctx:
                uploads.pdf_page_count(b"%PDF-fake")
        self.assertEqual(ctx.exception.status_code, 503)
        err = parser_sandbox.ParserError("Could not read the PDF file.")
        with mock.patch.object(uploads, "run_parser", side_effect=err):
            with self.assertRaises(InvalidUpload) as ctx:
                uploads.pdf_page_count(b"%PDF-fake")
        self.assertEqual(ctx.exception.status_code, 400)


class CostEstimationTests(unittest.TestCase):
    def test_many_short_texts_not_one_unit(self):
        self.assertGreaterEqual(
            provider.estimate_text_cost(*(["abc"] * 100)), 100)
        self.assertEqual(provider.estimate_text_cost("a" * 4000), 1000)
        self.assertGreaterEqual(provider.estimate_text_cost("x"), 1)


class MediaBoxGeometryTests(unittest.TestCase):
    def _pdf(self, media=(0, 0, 612, 792), user_unit=None, rotate=None,
             inherit_media=False):
        import pypdf
        from pypdf.generic import (
            DictionaryObject, FloatObject, NameObject, NumberObject,
            RectangleObject,
        )

        writer = pypdf.PdfWriter()
        page = writer.add_blank_page(width=612, height=792)
        if inherit_media:
            # MediaBox only on the Pages node; page inherits it.
            del page[NameObject("/MediaBox")]
            pages = writer.pages[0].indirect_reference.get_object()
            parent = page[NameObject("/Parent")].get_object()
            parent[NameObject("/MediaBox")] = RectangleObject(media)
            _ = pages, DictionaryObject
        else:
            page.mediabox = RectangleObject(media)
        if user_unit is not None:
            page[NameObject("/UserUnit")] = FloatObject(user_unit)
        if rotate is not None:
            page[NameObject("/Rotate")] = NumberObject(rotate)
        buf = io.BytesIO()
        writer.write(buf)
        return buf.getvalue()

    def test_inherited_mediabox_accepted(self):
        self.assertEqual(
            pdf_geometry(self._pdf(inherit_media=True), 1),
            [(8.5, 11.0)])

    def test_user_unit_scales_budget(self):
        # 8.5x11in at UserUnit 10 is an 85in page: over the cap.
        with self.assertRaises(InvalidUpload):
            pdf_geometry(self._pdf(user_unit=10), 1)
        self.assertEqual(
            pdf_geometry(self._pdf(user_unit=2), 1), [(17.0, 22.0)])

    def test_rotation_swaps_and_diagonal_budgeted(self):
        self.assertEqual(
            pdf_geometry(self._pdf(rotate=90), 1), [(11.0, 8.5)])
        width, height = pdf_geometry(self._pdf(rotate=45), 1)[0]
        self.assertGreater(width, 11.0)
        self.assertGreater(height, 11.0)


class BareQuestionTests(unittest.TestCase):
    def test_bare_variants_inferred_and_flagged(self):
        for heading in ("QUESTION", "QTN", "ANSWER",
                        "QUESTION: Middle answer starts here."):
            text = ("Question 1\nFirst. " + LONG + "\n" + heading + "\n"
                    + ("Middle. " + LONG + "\n"
                       if ":" not in heading else LONG + "\n")
                    + "Question 3\nThird. " + LONG)
            segments, warnings = segment_answers_with_warnings(
                text, ["1", "2", "3"])
            self.assertEqual(sorted(segments), ["1", "2", "3"], heading)
            self.assertIn("unlabeled_heading_inferred",
                          [w["code"] for w in warnings], heading)

    def test_lowercase_question_prose_not_a_heading(self):
        text = ("Question 1\nFirst. " + LONG
                + "\nquestion: this is prose inside the answer. " + LONG
                + "\nQuestion 2\nSecond. " + LONG)
        segments, warnings = segment_answers_with_warnings(
            text, ["1", "2"])
        self.assertEqual(sorted(segments), ["1", "2"])
        self.assertNotIn("unlabeled_heading_inferred",
                         [w["code"] for w in warnings])


class DockerfilePortTests(unittest.TestCase):
    def test_port_quoted_in_cmd(self):
        dockerfile = (ROOT / "Dockerfile").read_text()
        self.assertIn('--port \\"${PORT:-8000}\\"', dockerfile)
        self.assertNotIn("--port ${PORT:-8000}", dockerfile)
        self.assertIn('"${PORT:-8000}"', (ROOT / "start.sh").read_text())


if __name__ == "__main__":
    unittest.main()
