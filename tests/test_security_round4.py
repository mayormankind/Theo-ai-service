"""Round-4 security regression tests. Provider calls are always mocked.

Covers: quadratic segmentation scans (200k repeated markers), parser
sandbox residuals (parent non-dumpable, RLIMIT_NPROC, Pillow conversion
inside the sandbox, zombie reaping), compose production + local-only
dev bypass, MediaBox/CropBox pixel budget and NaN geometry, .dockerignore
secret patterns at depth, CORS localhost prefix confusion, OpenAI base
URL allowlist, memory-peak env ceilings, legitimate-maximum rubric
provider budget, and the documented Pillow CVE exception.
"""
import io
import os
import pathlib
import sys
import time
import unittest
from unittest import mock

os.environ.setdefault("ENVIRONMENT", "test")
os.environ.setdefault(
    "AI_SERVICE_SHARED_SECRET", "9f2c7a1e4b8d6053f7a2c9e1b4d60853f7a2c9e1b4d6053a7"
)

ROOT = pathlib.Path(__file__).resolve().parent.parent

from app import security  # noqa: E402
from app.services import provider  # noqa: E402
from app.services.segmentation_service import (  # noqa: E402
    SegmentationError,
    segment_answers_with_warnings,
)
from app.utils import parser_sandbox  # noqa: E402
from app.utils.parser_sandbox import ParserError, run_capped, run_parser  # noqa: E402
from app.utils.uploads import InvalidUpload, pdf_geometry  # noqa: E402

LONG = (
    "This answer explains the concept in enough detail to count as a "
    "real examination answer with supporting points. "
) * 3


class SegmentationQuadraticTests(unittest.TestCase):
    def test_200k_repeated_markers_fast_and_retryable(self):
        text = ("Question 1\n" * 18181)[:200_000]
        start = time.perf_counter()
        with self.assertRaises(SegmentationError):
            segment_answers_with_warnings(text, ["1", "2", "3"])
        self.assertLess(time.perf_counter() - start, 5.0)

    def test_rejected_marker_flood_is_linear(self):
        text = (
            "Question 1\n" + LONG + "\nQuestion 2\n" + LONG + "\n"
            + ("1. listed item text\n" * 9000)
        )[:200_000]
        start = time.perf_counter()
        segments, warnings = segment_answers_with_warnings(
            text, [str(i) for i in range(1, 51)])
        self.assertLess(time.perf_counter() - start, 5.0)
        self.assertIn("1", segments)
        self.assertLessEqual(len(warnings), 100)

    def test_one_line_embedded_marker_flood_is_linear(self):
        text = ("Question 1 " + "QUESTION 2: answer " * 10000)[:200_000]
        start = time.perf_counter()
        segments, warnings = segment_answers_with_warnings(text, ["1", "2"])
        self.assertLess(time.perf_counter() - start, 5.0)
        self.assertLessEqual(len(warnings), 100)

    def test_header_scan_does_not_strip_beyond_head(self):
        # A marker after a huge preamble is not a header strip: the main
        # scan still finds the answer, and the preamble is not silently
        # discarded by an unbounded header regex.
        text = ("preamble words here\n" * 3000) + "Question 1\n" + LONG
        segments, _ = segment_answers_with_warnings(text, ["1"])
        self.assertIn("1", segments)


class ParserSandboxResidualTests(unittest.TestCase):
    def test_parent_non_dumpable_in_subprocess(self):
        out = run_capped(
            [sys.executable, "-c",
             "import ctypes; libc=ctypes.CDLL(None);"
             "from app.utils.parser_sandbox import ensure_parent_non_dumpable;"
             "print(ensure_parent_non_dumpable(),"
             " libc.prctl(3,0,0,0,0))"],
            b"", timeout=10, max_output=4096,
            env=parser_sandbox._child_env())
        self.assertEqual(out.decode().strip(), "True 0")

    def test_parser_worker_rlimit_nproc(self):
        out = run_capped(
            [sys.executable, "-c",
             "import resource;"
             "from app.utils.parser_worker import _apply_rlimits;"
             "_apply_rlimits();"
             "print(resource.getrlimit(resource.RLIMIT_NPROC)[0],"
             " resource.getrlimit(resource.RLIMIT_CORE)[0])"],
            b"", timeout=10, max_output=4096,
            env=parser_sandbox._child_env())
        nproc, core = out.decode().split()
        self.assertLessEqual(int(nproc), 64)
        self.assertEqual(int(core), 0)

    def test_render_worker_rlimit_nproc(self):
        out = run_capped(
            [sys.executable, "-c",
             "import resource;"
             "from app.utils.render_worker import _apply_rlimits;"
             "_apply_rlimits();"
             "print(resource.getrlimit(resource.RLIMIT_NPROC)[0])"],
            b"", timeout=10, max_output=4096,
            env=parser_sandbox._child_env())
        self.assertLessEqual(int(out.decode().strip()), 64)

    def test_run_capped_timeout_reaps_no_zombie(self):
        with self.assertRaises(ParserError):
            run_capped(
                [sys.executable, "-c", "import time; time.sleep(30)"],
                b"", timeout=0.5, max_output=4096,
                env=parser_sandbox._child_env())
        # A killed-but-not-waited child would be reaped here as a zombie
        # (pid returned); a properly reaped one raises ChildProcessError.
        try:
            pid, _status = os.waitpid(-1, os.WNOHANG)
            self.assertEqual(pid, 0, "zombie child left behind")
        except ChildProcessError:
            pass

    def test_run_capped_output_cap_reaps_no_zombie(self):
        with self.assertRaises(ParserError):
            run_capped(
                [sys.executable, "-c",
                 "import sys; sys.stdout.write('x' * 1000000)"],
                b"", timeout=10, max_output=4096,
                env=parser_sandbox._child_env())
        try:
            pid, _status = os.waitpid(-1, os.WNOHANG)
            self.assertEqual(pid, 0, "zombie child left behind")
        except ChildProcessError:
            pass

    def test_png_to_jpeg_runs_in_sandbox_op(self):
        from PIL import Image

        buf = io.BytesIO()
        Image.new("RGB", (40, 30), "white").save(buf, format="PNG")
        result = run_parser("png_to_jpeg", buf.getvalue(),
                            {"max_pixels": 1_000_000})
        self.assertEqual(result["format"], "jpeg")
        self.assertEqual((result["width"], result["height"]), (40, 30))
        # Oversized pixel claim is rejected inside the sandbox.
        with self.assertRaises(ParserError):
            run_parser("png_to_jpeg", buf.getvalue(), {"max_pixels": 10})

    def test_ocr_service_does_not_import_pillow_in_parent(self):
        source = (ROOT / "app/services/ocr_service.py").read_text()
        self.assertNotIn("from PIL", source)
        self.assertNotIn("import PIL", source)
        self.assertIn("png_to_jpeg", source)


class DevBypassAndComposeTests(unittest.TestCase):
    def test_compose_is_production(self):
        compose = (ROOT / "docker-compose.yml").read_text()
        self.assertIn("ENVIRONMENT: production", compose)
        self.assertNotIn("ENVIRONMENT: development", compose)

    def test_dev_bypass_needs_explicit_flag_and_local(self):
        with mock.patch.dict(os.environ, {"ENVIRONMENT": "development"}):
            os.environ.pop("ALLOW_DEV_AUTH_BYPASS", None)
            self.assertFalse(security._dev_bypass_allowed())
        env = {"ENVIRONMENT": "development", "ALLOW_DEV_AUTH_BYPASS": "1"}
        with mock.patch.dict(os.environ, env):
            with mock.patch.object(
                    security, "_in_container_or_platform", return_value=False):
                self.assertTrue(security._dev_bypass_allowed())
            with mock.patch.object(
                    security, "_in_container_or_platform", return_value=True):
                self.assertFalse(security._dev_bypass_allowed())
        env = {"ENVIRONMENT": "production", "ALLOW_DEV_AUTH_BYPASS": "1"}
        with mock.patch.dict(os.environ, env):
            self.assertFalse(security._dev_bypass_allowed())


class PdfGeometryTests(unittest.TestCase):
    def _pdf(self, media, crop=None):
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

    def test_nan_mediabox_rejected_not_500(self):
        # Same-length byte replacement keeps xref offsets valid; pypdf's
        # writer itself refuses to serialise NaN.
        data = self._pdf([0, 0, 612, 792]).replace(b"612", b"nan", 1)
        with self.assertRaises(InvalidUpload):
            pdf_geometry(data, 1)

    def test_overflow_cropbox_rejected(self):
        # A several-hundred-digit box coordinate parses to inf in float
        # terms; it must be rejected, not budgeted as a small page.
        # (A literal "nan" token is dropped by pypdf's parser before it
        # can reach geometry; the worker finite-checks regardless.)
        data = self._pdf([0, 0, 612, 792], crop=[0, 0, 613, 792])
        data = data.replace(b"613", b"9" * 400, 1)
        with self.assertRaises(InvalidUpload):
            pdf_geometry(data, 1)

    def test_huge_cropbox_budgets_pixel_cap(self):
        # Small MediaBox, huge CropBox: the renderer uses CropBox, so
        # geometry must budget the crop box, not just the media box.
        data = self._pdf([0, 0, 612, 792], crop=[0, 0, 72 * 100, 72 * 100])
        with self.assertRaises(InvalidUpload):
            pdf_geometry(data, 1)

    def test_parent_rejects_nan_geometry_from_worker(self):
        with mock.patch(
                "app.utils.uploads.run_parser",
                return_value={"geometry": [[float("nan"), 11.0]]}):
            with self.assertRaises(InvalidUpload):
                pdf_geometry(b"%PDF-fake", 1)
        with mock.patch(
                "app.utils.uploads.run_parser",
                return_value={"geometry": [[float("inf"), 11.0]]}):
            with self.assertRaises(InvalidUpload):
                pdf_geometry(b"%PDF-fake", 1)

    def test_normal_geometry_still_works(self):
        geometry = pdf_geometry(self._pdf([0, 0, 612, 792]), 1)
        self.assertEqual(geometry, [(8.5, 11.0)])


class DockerignoreTests(unittest.TestCase):
    def test_secret_patterns_at_any_depth(self):
        content = (ROOT / ".dockerignore").read_text()
        for pattern in ("**/.env", "**/.env.*", "**/*.key", "**/*.pem",
                        "**/*secret*", "**/embedding_cache.json"):
            self.assertIn(pattern, content)
        # Secret patterns must come after the !app/** re-inclusion.
        self.assertLess(content.index("!app/**"), content.index("**/.env"))


class CorsLocalhostTests(unittest.TestCase):
    def _origin(self, raw, env_extra=None):
        env = {"FRONTEND_ORIGIN": raw, "ENVIRONMENT": "development"}
        env.update(env_extra or {})
        with mock.patch.dict(os.environ, env):
            with mock.patch.object(
                    security, "_in_container_or_platform", return_value=False):
                return security.allowed_frontend_origin()

    def test_localhost_prefix_confusion_rejected(self):
        for raw in ("http://localhost.evil.example",
                    "http://localhost@evil.example",
                    "http://localhost:3000/path",
                    "https://user@example.com",
                    "https://example.com@evil.example"):
            self.assertIsNone(self._origin(raw), raw)

    def test_real_localhost_allowed_in_local_dev_only(self):
        self.assertEqual(self._origin("http://localhost:3000"),
                         "http://localhost:3000")
        self.assertEqual(self._origin("http://127.0.0.1:3000"),
                         "http://127.0.0.1:3000")
        self.assertIsNone(self._origin(
            "http://localhost:3000", {"ENVIRONMENT": "production"}))


class ProviderBaseUrlTests(unittest.TestCase):
    def setUp(self):
        provider.reset_provider_client_for_tests()

    def tearDown(self):
        provider.reset_provider_client_for_tests()

    def test_evil_base_url_fails_closed(self):
        env = {"OPENAI_API_KEY": "test-key",
               "OPENAI_BASE_URL": "https://evil.example/v1"}
        with mock.patch.dict(os.environ, env):
            with self.assertRaises(provider.ProviderUnavailable):
                provider.get_openai_client()

    def test_org_project_env_fails_closed(self):
        for name in ("OPENAI_ORG_ID", "OPENAI_PROJECT_ID"):
            env = {"OPENAI_API_KEY": "test-key", name: "org-123"}
            with mock.patch.dict(os.environ, env):
                os.environ.pop("OPENAI_BASE_URL", None)
                with self.assertRaises(provider.ProviderUnavailable):
                    provider.get_openai_client()

    def test_exact_base_url_pinned_explicitly(self):
        env = {"OPENAI_API_KEY": "test-key",
               "OPENAI_BASE_URL": "https://api.openai.com/v1/"}
        fake_client = mock.Mock()
        with mock.patch.dict(os.environ, env):
            for name in provider._REJECTED_PROVIDER_ENV:
                os.environ.pop(name, None)
            with mock.patch("openai.OpenAI", return_value=fake_client) as ctor:
                self.assertIs(provider.get_openai_client(), fake_client)
        self.assertEqual(ctor.call_args.kwargs["base_url"],
                         "https://api.openai.com/v1")
        self.assertEqual(ctor.call_args.kwargs["max_retries"], 0)


class MemoryPeakCapTests(unittest.TestCase):
    def test_env_cannot_raise_memory_ceilings(self):
        env = {
            "MAX_REQUEST_BYTES": str(1024 * 1024 * 1024),
            "MAX_FILE_BYTES": str(1024 * 1024 * 1024),
            "RATE_LIMIT_MAX_BUCKETS": "100000000",
            "EMBEDDING_CACHE_MAX_ENTRIES": "100000",
            "MAX_CONCURRENT_REQUESTS": "1000",
        }
        with mock.patch.dict(os.environ, env):
            self.assertLessEqual(security.max_request_bytes(), 24 * 1024 * 1024)
            self.assertLessEqual(security.max_file_bytes(), 20 * 1024 * 1024)
            self.assertLessEqual(
                security._RateLimiter._max_buckets(), 50_000)
            from app.services import embeddings

            self.assertLessEqual(embeddings._cache_max_entries(), 512)
            security.reset_security_state_for_tests()
            try:
                self.assertLessEqual(security._get_semaphore()._value, 8)
            finally:
                security.reset_security_state_for_tests()

    def test_parser_memory_env_ceiling(self):
        self.assertEqual(
            parser_sandbox._env_int("PARSER_MEMORY_MB", 1024, 256, 1024),
            1024)
        source = (ROOT / "app/utils/parser_sandbox.py").read_text()
        self.assertNotIn("256, 4096", source)


class LegitMaxRubricBudgetTests(unittest.TestCase):
    def test_defaults_cover_legitimate_maximum(self):
        # 40 OCR calls (30 pages + retries) + 1 segmentation fallback +
        # 50 combined embedding batches (50-question rubric).
        self.assertGreaterEqual(provider.DEFAULT_MAX_CALLS_PER_REQUEST, 91)
        # OCR 40 * (image 2833+6*5667 + output cap 4096 + prompt
        # ~250) + fallback (200k/4+8192) + answer embeddings
        # (50*6000/4) + rubric embeddings (500k JSON chars/4).
        # Round 7 corrected the image-token estimate (was a flat
        # 2000/page); defaults were rescaled to match.
        legit_cost = (40 * (2833 + 6 * 5667 + 4096 + 250)
                      + (200_000 // 4 + 8192) + 75_000 + 125_000)
        self.assertGreaterEqual(
            provider.DEFAULT_MAX_COST_UNITS_PER_REQUEST, legit_cost)
        budget = provider.ProviderBudget(deadline_seconds=60)
        self.assertGreaterEqual(budget.max_calls, 91)
        self.assertGreaterEqual(budget.max_cost_units, legit_cost)

    def test_grading_uses_one_embedding_batch_per_question(self):
        source = (ROOT / "app/routes/grading.py").read_text()
        self.assertIn("[clean_student_answer, *rubric_texts]", source)


class PillowExceptionTests(unittest.TestCase):
    def test_imagemath_not_used_anywhere(self):
        for path in (ROOT / "app").rglob("*.py"):
            self.assertNotIn("ImageMath", path.read_text(), str(path))

    def test_exception_documented_with_expiry(self):
        readme = (ROOT / "README.md").read_text()
        self.assertIn("CVE-2026-137940", readme)
        self.assertIn("31 January 2027", readme)
        self.assertIn("same UID", readme)
        self.assertIn("network namespace", readme)


if __name__ == "__main__":
    unittest.main()
