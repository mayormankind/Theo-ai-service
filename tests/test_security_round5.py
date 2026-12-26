"""Round-5 security regression tests. Provider calls are always mocked.

Covers: bounded leading-marker whitespace (200k adversarial timing),
metadata rebuild from pixels (comment/ICC/EXIF/text/XMP stripped),
joint memory arithmetic caps, OCR truncation/low-quality propagation
to needs-review in /grade, unauthenticated global rate cap, sandbox
container/PATH hardening, proxy/CA env handling, regex newline edge,
Unicode cost estimation, global-limiter restart behaviour, Dockerfile
port consistency, .dockerignore coverage, secret-strength edges,
explicit embedding truncation, and the Pillow CVE exception.
"""
import asyncio
import io
import json
import os
import pathlib
import time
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
from app.routes import similarity as similarity_route  # noqa: E402
from app.services import embeddings, ocr_service, provider  # noqa: E402
from app.services.segmentation_service import (  # noqa: E402
    _EMBEDDED_STRONG_RE,
    _match_leading_marker_detailed,
    segment_answers_with_warnings,
)
from app.utils import parser_sandbox, parser_worker, uploads  # noqa: E402
from app.utils.uploads import sanitize_image  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
SECRET = "9f2c7a1e4b8d6053f7a2c9e1b4d60853f7a2c9e1b4d6053a7"
AUTH = {"x-theograder-ai-secret": SECRET}
LONG = (
    "This answer explains the concept in enough detail to count as a "
    "real examination answer with supporting points. "
) * 3
VECTOR = [1.0] + [0.0] * 1535


class LeadingMarkerWhitespaceTests(unittest.TestCase):
    def test_200k_whitespace_shapes_are_fast(self):
        shapes = [
            " " * 200_000,
            " " * 100_000 + "question" + " " * 99_000 + "!",
            "question" + " " * 199_990 + "!",
            "\t" * 100_000 + "Question 1",
            "1" + " " * 199_990 + ".",
            (" " * 999 + "\n") * 200,
        ]
        for shape in shapes:
            start = time.perf_counter()
            _match_leading_marker_detailed(shape.splitlines()[0])
            self.assertLess(time.perf_counter() - start, 1.0, shape[:20])

    def test_200k_segmentation_with_whitespace_flood_is_fast(self):
        text = (
            "Question 1\n" + LONG + "\n" + " " * 150_000
            + "\nQuestion 2\n" + LONG
        )[:200_000]
        start = time.perf_counter()
        segments, _warnings = segment_answers_with_warnings(text, ["1", "2"])
        self.assertLess(time.perf_counter() - start, 5.0)
        self.assertIn("1", segments)
        self.assertIn("2", segments)

    def test_normal_markers_still_match(self):
        for line, label in [
            ("Question 1", "1"), ("  Q2b: answer", "2b"),
            ("(3B) answer", "3b"), ("1. answer", "1"),
            ("Answer 4", "4"), ("ii) answer", "ii"),
        ]:
            hit = _match_leading_marker_detailed(line)
            self.assertIsNotNone(hit, line)
            self.assertEqual(hit[0], label, line)

    def test_marker_does_not_consume_across_newlines(self):
        # "Question" alone is an unlabeled heading; the number on the
        # next line must not be absorbed into it.
        hit = _match_leading_marker_detailed("Question\n1 answer")
        self.assertEqual(hit[0], "__UNLABELED__")
        self.assertIsNone(_EMBEDDED_STRONG_RE.search("QUESTION\n\n2: x"))
        self.assertIsNotNone(_EMBEDDED_STRONG_RE.search("QUESTION 2: x"))


class MetadataRebuildTests(unittest.TestCase):
    def _assert_stripped(self, fmt, kind, save_kwargs, markers):
        from PIL import Image, PngImagePlugin

        img = Image.new("RGB", (20, 20), "white")
        buf = io.BytesIO()
        if fmt == "PNG":
            info = PngImagePlugin.PngInfo()
            info.add_text("Comment", "SECRETPNGTEXT")
            img.save(buf, format=fmt, pnginfo=info, **save_kwargs)
        else:
            img.save(buf, format=fmt, **save_kwargs)
        original = buf.getvalue()
        self.assertTrue(any(m in original for m in markers), kind)
        clean = sanitize_image(original, kind)
        for marker in markers:
            self.assertNotIn(marker, clean, (kind, marker))
        with Image.open(io.BytesIO(clean)) as reopened:
            self.assertEqual(dict(reopened.getexif()), {}, kind)
            self.assertNotIn("icc_profile", reopened.info, kind)
            self.assertNotIn("comment", reopened.info, kind)
            self.assertNotIn("exif", reopened.info, kind)
            self.assertEqual(reopened.size, (20, 20), kind)

    def test_jpeg_comment_icc_exif_stripped(self):
        from PIL import Image

        exif = Image.Exif()
        exif[0x010E] = "SECRETEXIF"
        self._assert_stripped(
            "JPEG", "jpeg",
            {"comment": b"SECRETCOMMENT",
             "icc_profile": b"SECRETICC123456",
             "exif": exif.tobytes()},
            [b"SECRETCOMMENT", b"SECRETICC", b"SECRETEXIF"])

    def test_png_text_icc_stripped(self):
        self._assert_stripped(
            "PNG", "png", {"icc_profile": b"SECRETICC123456"},
            [b"SECRETPNGTEXT", b"iCCP", b"tEXt"])

    def test_webp_exif_icc_xmp_stripped(self):
        from PIL import Image

        exif = Image.Exif()
        exif[0x010E] = "SECRETEXIF"
        self._assert_stripped(
            "WEBP", "webp",
            {"exif": exif.tobytes(),
             "icc_profile": b"SECRETICC123456",
             "xmp": b"<x:xmpmeta>SECRETXMP</x:xmpmeta>"},
            [b"SECRETICC", b"SECRETEXIF", b"SECRETXMP"])


class JointMemoryCapTests(unittest.TestCase):
    def test_caps_are_coherent(self):
        self.assertLessEqual(uploads.MAX_IMAGE_PIXELS, 12_000_000)
        self.assertLessEqual(parser_worker.MAX_IMAGE_PIXELS, 12_000_000)
        self.assertLessEqual(parser_worker.MAX_SANITIZED_IMAGE_BYTES,
                             16 * 1024 * 1024)
        self.assertLessEqual(ocr_service.MAX_PAGE_PIXELS, 8_000_000)
        self.assertLessEqual(ocr_service.MAX_TOTAL_PIXELS, 120_000_000)
        self.assertLessEqual(parser_worker.MAX_RENDER_PIXELS, 9_000_000)
        self.assertEqual(security.DEFAULT_MAX_CONCURRENT, 2)

    def test_env_cannot_raise_concurrency_or_buckets(self):
        env = {"MAX_CONCURRENT_REQUESTS": "1000",
               "RATE_LIMIT_MAX_BUCKETS": "100000000",
               "MAX_REQUEST_BYTES": str(1024 * 1024 * 1024)}
        with mock.patch.dict(os.environ, env):
            security.reset_security_state_for_tests()
            try:
                self.assertLessEqual(security._get_semaphore()._value, 2)
            finally:
                security.reset_security_state_for_tests()
            self.assertLessEqual(security._RateLimiter._max_buckets(), 5000)
            self.assertLessEqual(security.max_request_bytes(),
                                 22 * 1024 * 1024)

    def test_child_memory_ceilings_lowered(self):
        for path in ("app/utils/parser_sandbox.py",
                     "app/utils/parser_worker.py",
                     "app/utils/render_worker.py",
                     "app/services/ocr_service.py"):
            source = (ROOT / path).read_text()
            self.assertNotIn('"1024"', source, path)
            self.assertNotIn(", 1024)", source, path)

    def test_instance_sizing_documented(self):
        readme = (ROOT / "README.md").read_text()
        self.assertIn("Instance sizing (joint memory budget)", readme)
        self.assertIn("1 GiB minimum instance", readme)
        compose = (ROOT / "docker-compose.yml").read_text()
        self.assertIn("mem_limit: 1g", compose)
        self.assertIn("memswap_limit: 1g", compose)


class OcrWarningPropagationTests(unittest.TestCase):
    def setUp(self):
        security.reset_security_state_for_tests()
        self.client = TestClient(app, raise_server_exceptions=False)

    def tearDown(self):
        security.reset_security_state_for_tests()

    def _mock_ocr_client(self, content, finish_reason="stop"):
        message = mock.Mock()
        message.content = content
        choice = mock.Mock(message=message, finish_reason="stop")
        choice.finish_reason = finish_reason
        client = mock.Mock()
        client.chat.completions.create.return_value = mock.Mock(
            choices=[choice])
        return client

    def test_finish_reason_length_is_truncation(self):
        from PIL import Image

        buf = io.BytesIO()
        Image.new("RGB", (10, 10), "white").save(buf, format="PNG")
        with mock.patch.object(
                ocr_service, "get_openai_client",
                return_value=self._mock_ocr_client("partial", "length")):
            text, status = ocr_service.extract_page_text_with_status(
                buf.getvalue())
        self.assertEqual(text, "partial")
        self.assertTrue(status["truncated"])

    def test_hybrid_warnings_for_truncated_illegible_failed(self):
        pages = [b"p1", b"p2", b"p3"]
        statuses = [
            ("Question 1\n" + LONG,
             {"failed": False, "truncated": True, "illegible_count": 0}),
            ("[illegible] " + LONG,
             {"failed": False, "truncated": False, "illegible_count": 1}),
            ("", {"failed": True, "truncated": False,
                  "illegible_count": 0}),
        ]
        with mock.patch.object(ocr_service, "get_openai_client",
                               return_value=mock.Mock()):
            with mock.patch.object(ocr_service, "iter_file_page_images",
                                   return_value=iter(pages)):
                with mock.patch.object(
                        ocr_service, "extract_page_text_with_status",
                        side_effect=statuses):
                    result = ocr_service.extract_text_hybrid(b"x", "x.pdf")
        codes = {w["code"] for w in result["warnings"]}
        self.assertEqual(codes, {"ocr_page_truncated", "ocr_low_quality",
                                 "ocr_page_failed"})
        self.assertTrue(result["needs_review"])
        self.assertTrue(result["truncated"])
        self.assertEqual(result["confidence_flag"],
                         "low_quality_fallback_used")

    def test_grade_ocr_warnings_force_needs_review(self):
        rubric = {"1": [{"point": "concept", "weight": 1,
                         "questionMaxScore": 10}]}
        text = "Question 1\n" + LONG + " [illegible]"
        with mock.patch.object(grading_route, "get_embeddings",
                               return_value=[VECTOR, VECTOR]):
            resp = self.client.post(
                "/grade",
                data={"rubric_str": json.dumps(rubric),
                      "extracted_text": text},
                headers=AUTH)
        self.assertEqual(resp.status_code, 200, resp.text)
        body = resp.json()
        self.assertTrue(body["questions"][0]["needs_review"])
        self.assertIn("illegible", body["questions"][0]["review_reason"])
        self.assertEqual(body["ocr_warnings"][0]["code"], "ocr_low_quality")
        self.assertTrue(any(
            w["code"] == "ocr_low_quality"
            for w in body["segmentation_warnings"]))

    def test_grade_clean_text_not_flagged(self):
        rubric = {"1": [{"point": "concept", "weight": 1,
                         "questionMaxScore": 10}]}
        with mock.patch.object(grading_route, "get_embeddings",
                               return_value=[VECTOR, VECTOR]):
            resp = self.client.post(
                "/grade",
                data={"rubric_str": json.dumps(rubric),
                      "extracted_text": "Question 1\n" + LONG},
                headers=AUTH)
        self.assertEqual(resp.status_code, 200, resp.text)
        body = resp.json()
        self.assertFalse(body["questions"][0]["needs_review"])
        self.assertEqual(body["ocr_warnings"], [])


class EmbeddingTruncationTests(unittest.TestCase):
    def setUp(self):
        security.reset_security_state_for_tests()
        self.client = TestClient(app, raise_server_exceptions=False)

    def tearDown(self):
        security.reset_security_state_for_tests()

    def test_grade_long_answer_flagged_not_silent(self):
        rubric = {"1": [{"point": "concept", "weight": 1,
                         "questionMaxScore": 10}]}
        long_answer = "Question 1\n" + (LONG * 40)  # > 6000 chars
        self.assertGreater(len(long_answer), embeddings.MAX_EMBEDDING_CHARS)
        with mock.patch.object(grading_route, "get_embeddings",
                               return_value=[VECTOR, VECTOR]):
            resp = self.client.post(
                "/grade",
                data={"rubric_str": json.dumps(rubric),
                      "extracted_text": long_answer},
                headers=AUTH)
        self.assertEqual(resp.status_code, 200, resp.text)
        body = resp.json()
        self.assertTrue(body["questions"][0]["needs_review"])
        self.assertIn("embedding length limit",
                      body["questions"][0]["review_reason"])
        self.assertTrue(any(
            w["code"] == "embedding_input_truncated"
            for w in body["segmentation_warnings"]))

    def test_similarity_reports_truncated_inputs(self):
        with mock.patch.object(similarity_route, "get_embeddings",
                               return_value=[VECTOR, VECTOR]):
            resp = self.client.post(
                "/similarity",
                json={"student_answer": "x" * 7000, "rubric": ["concept"]},
                headers=AUTH)
        self.assertEqual(resp.status_code, 200, resp.text)
        body = resp.json()
        self.assertEqual(body["truncated_inputs"], 1)
        self.assertTrue(body["needs_review"])


class UnauthenticatedGlobalCapTests(unittest.TestCase):
    def test_distributed_unauth_flood_bounded_auth_unaffected(self):
        async def run():
            limiter = security._RateLimiter()
            env = {"RATE_LIMIT_UNAUTHENTICATED_GLOBAL_PER_MINUTE": "10",
                   "RATE_LIMIT_UNAUTHENTICATED_PER_IP_PER_MINUTE": "1000"}
            with mock.patch.dict(os.environ, env):
                results = [
                    await limiter.check(f"203.0.113.{i}",
                                        stage="unauthenticated")
                    for i in range(15)
                ]
                self.assertEqual(results[:10], [True] * 10)
                self.assertEqual(results[10:], [False] * 5)
                # Authenticated traffic has its own global bucket.
                self.assertTrue(await limiter.check(
                    "203.0.113.99", stage="authenticated"))
                self.assertTrue(await limiter.check(
                    "203.0.113.99", stage="global"))

        asyncio.run(run())


class SandboxHardeningTests(unittest.TestCase):
    def test_child_env_fixed_path_and_allowlist(self):
        with mock.patch.dict(os.environ,
                             {"PATH": "/tmp/evil:/usr/bin",
                              "LD_PRELOAD": "/tmp/evil.so",
                              "HTTPS_PROXY": "http://evil.example",
                              "SSL_CERT_FILE": "/tmp/evil.pem"}):
            env = parser_sandbox._child_env({
                "PATH": "/tmp/evil", "PYTHONPATH": "/tmp/evil",
                "LD_PRELOAD": "/tmp/evil.so",
                "PARSER_MEMORY_MB": "512"})
        self.assertEqual(env["PATH"], "/usr/local/bin:/usr/bin:/bin")
        self.assertNotIn("/tmp/evil", env["PYTHONPATH"])
        self.assertNotIn("LD_PRELOAD", env)
        self.assertNotIn("HTTPS_PROXY", env)
        self.assertNotIn("SSL_CERT_FILE", env)
        self.assertEqual(env["PARSER_MEMORY_MB"], "512")
        self.assertEqual(env["PYTHONNOUSERSITE"], "1")

    def test_compose_container_hardening(self):
        compose = (ROOT / "docker-compose.yml").read_text()
        for needle in ("read_only: true", "cap_drop:", "ALL",
                       "no-new-privileges:true", "noexec,nosuid,nodev",
                       "user: appuser", "pids_limit: 128",
                       "memswap_limit: 1g", "max-size"):
            self.assertIn(needle, compose)

    def test_render_worker_fixed_path(self):
        source = (ROOT / "app/utils/render_worker.py").read_text()
        self.assertIn('os.environ["PATH"] = "/usr/local/bin:/usr/bin:/bin"',
                      source)
        self.assertIn("os.execv(candidate", source)


class ProxyCaEnvTests(unittest.TestCase):
    def setUp(self):
        provider.reset_provider_client_for_tests()

    def tearDown(self):
        provider.reset_provider_client_for_tests()

    def test_transport_ignores_proxy_and_ca_env(self):
        env = {"OPENAI_API_KEY": "test-key",
               "HTTP_PROXY": "http://evil.example:8080",
               "HTTPS_PROXY": "http://evil.example:8080",
               "ALL_PROXY": "http://evil.example:8080",
               "SSL_CERT_FILE": "/tmp/evil-ca.pem",
               "SSL_CERT_DIR": "/tmp/evil-ca"}
        sentinel = mock.Mock()
        with mock.patch.dict(os.environ, env):
            for name in provider._REJECTED_PROVIDER_ENV:
                os.environ.pop(name, None)
            os.environ.pop("OPENAI_BASE_URL", None)
            with mock.patch("httpx2.Client",
                            return_value=sentinel) as transport:
                with mock.patch("openai.OpenAI",
                                return_value=mock.Mock()) as ctor:
                    provider.get_openai_client()
        kwargs = transport.call_args.kwargs
        self.assertFalse(kwargs["trust_env"])
        self.assertTrue(kwargs["verify"])
        self.assertFalse(kwargs["follow_redirects"])
        self.assertIs(ctor.call_args.kwargs["http_client"], sentinel)
        self.assertEqual(ctor.call_args.kwargs["base_url"],
                         "https://api.openai.com/v1")

    def test_real_transport_trust_env_off(self):
        client = provider._provider_http_client(10.0)
        try:
            self.assertFalse(client.trust_env)
        finally:
            client.close()


class CostAndRestartTests(unittest.TestCase):
    def test_unicode_cost_not_underestimated(self):
        self.assertEqual(provider.estimate_text_cost("a" * 4000), 1000)
        self.assertGreaterEqual(provider.estimate_text_cost("漢" * 4000),
                                4000)
        self.assertGreaterEqual(provider.estimate_text_cost("😀" * 1000),
                                1000)
        self.assertGreater(provider.estimate_text_cost("café " * 1000),
                           provider.estimate_text_cost("cafe " * 1000))

    def test_restart_behaviour_documented_and_bounded(self):
        for name in ("Dockerfile", "start.sh"):
            content = (ROOT / name).read_text()
            self.assertNotIn("--limit-max-requests 10000", content, name)
            self.assertIn("limit-max-requests", content, name)  # explained
        readme = (ROOT / "README.md").read_text()
        self.assertIn("reset on restart", readme)
        security_source = (ROOT / "app/security.py").read_text()
        self.assertIn("Restart behaviour", security_source)


class PortAndDockerignoreTests(unittest.TestCase):
    def test_port_8000_consistent_everywhere(self):
        dockerfile = (ROOT / "Dockerfile").read_text()
        self.assertIn("EXPOSE 8000", dockerfile)
        self.assertIn("PORT=8000", dockerfile)
        self.assertIn("${PORT:-8000}", dockerfile)
        self.assertIn("os.getenv('PORT','8000')", dockerfile)
        # No proxy-honouring urllib healthcheck.
        self.assertNotIn("import urllib", dockerfile)
        self.assertIn("http.client", dockerfile)
        compose = (ROOT / "docker-compose.yml").read_text()
        self.assertIn('"127.0.0.1:8000:8000"', compose)
        self.assertIn('PORT: "8000"', compose)
        render = (ROOT / "render.yaml").read_text()
        self.assertIn("value: 8000", render)
        start = (ROOT / "start.sh").read_text()
        self.assertIn('"${PORT:-8000}"', start)

    def test_dockerignore_coverage(self):
        content = (ROOT / ".dockerignore").read_text()
        for pattern in ("**/.env", "**/*.env", "**/*.key", "**/*.pem",
                        "**/*.crt", "**/*.p8", "**/*.jks", "**/*secret*",
                        "**/*token*", "**/*password*", "**/.netrc",
                        "**/.npmrc", "**/.git/**", "**/*.sqlite3",
                        "**/*.log", "**/venv/**", "**/node_modules/**"):
            self.assertIn(pattern, content)
        self.assertLess(content.index("!app/**"), content.index("**/.env"))


class SecretStrengthEdgeTests(unittest.TestCase):
    def test_weak_edges_rejected(self):
        for weak in (
            "correct-horse-battery-staple-2026!",
            "correct horse battery staple 123!",
            "TheQuickBrownFoxJumpsOverTheLazyDog1!",
            "q w e r t y u i o p a s d f g h j k l z x",
            "a-b-c-d-e-f-g-h-i-j-k-l-m-n-o-p-q-r-s-t",
            "1qaz2wsx3edc4rfv5tgb6yhn7ujm8ik9ol0p",
            "letmein-letmein-letmein-letmein-123",
            "sunshine-sunshine-sunshine-sunshine1",
            "xK9mQ2vR7zL4pW8nB3yT6uH5jF1xK9mQ2vR7zL4pW8n",
            "Tr0ub4dor&3Tr0ub4dor&3Tr0ub4dor&3xx",
        ):
            self.assertFalse(security.secret_strength_ok(weak), weak[:20])

    def test_generated_secrets_still_accepted(self):
        for strong in (
            SECRET,
            "kX9$mQ2!vR7#zL4&pW8@nB3^yT6*uH5%jF1",
            "9f2c7a1e4b8d6053f7a2c9e1b4d60853f7a2c9e1b4d6053a7",
        ):
            self.assertTrue(security.secret_strength_ok(strong), strong[:12])


class PillowExceptionRound5Tests(unittest.TestCase):
    def test_exception_still_documented_no_fixed_release(self):
        readme = (ROOT / "README.md").read_text()
        self.assertIn("CVE-2026-137940", readme)
        self.assertIn("31 January 2027", readme)
        self.assertIn("re-checked in round 5", readme)
        requirements = (ROOT / "requirements.txt").read_text()
        self.assertIn("Pillow==13.0.0", requirements)
        for path in (ROOT / "app").rglob("*.py"):
            self.assertNotIn("ImageMath", path.read_text(), str(path))


if __name__ == "__main__":
    unittest.main()
