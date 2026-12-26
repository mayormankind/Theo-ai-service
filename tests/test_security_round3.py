"""Round-3 security regression tests. Provider calls are always mocked.

Covers: fail-closed proxy trust (empty/invalid CIDRs, multiple
X-Forwarded-For headers), split unauthenticated/authenticated/health
rate buckets, duplicate secret header rejection, rate-limited CORS
preflight, phrase/keyboard secret rejection, concurrency slot held
before/during body read and until worker threads finish after timeout,
body read deadline, linear-time OCR cleanup, provider cost + global
caps, strict model-output validation, EXIF stripping, keyed embedding
cache keys, and safe path logging.
"""
import asyncio
import io
import json
import os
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
from app.services import embeddings, ocr_service, provider  # noqa: E402
from app.services.provider import ProviderBudget, ProviderUnavailable  # noqa: E402
from app.utils.concurrency import run_heavy_sync  # noqa: E402
from app.utils.text_preprocessing import clean_ocr_output  # noqa: E402

SECRET = os.environ["AI_SERVICE_SHARED_SECRET"]
AUTH = {"x-theograder-ai-secret": SECRET}
LONG = (
    "This answer explains the concept in enough detail to count as a "
    "real examination answer with supporting points. "
) * 3


def segment_payload():
    return {"raw_text": "Question 1\n" + LONG, "expected_labels": ["1"]}


class Round3TestCase(unittest.TestCase):
    def setUp(self):
        security.reset_security_state_for_tests()
        self.client = TestClient(app, raise_server_exceptions=False)

    def tearDown(self):
        security.reset_security_state_for_tests()


class ProxyTrustTests(unittest.TestCase):
    def _scope(self, headers, peer="198.51.100.1"):
        return {"headers": headers, "client": (peer, 1234)}

    def test_empty_cidrs_never_trust_forwarded_for(self):
        env = {"TRUST_PROXY_HEADERS": "1", "TRUSTED_PROXY_CIDRS": ""}
        with mock.patch.dict(os.environ, env):
            self.assertEqual(
                security._client_ip(self._scope(
                    [(b"x-forwarded-for", b"203.0.113.7")])),
                "198.51.100.1")
            self.assertFalse(security.proxy_config_valid())

    def test_missing_cidrs_never_trust(self):
        with mock.patch.dict(os.environ, {"TRUST_PROXY_HEADERS": "1"}):
            os.environ.pop("TRUSTED_PROXY_CIDRS", None)
            self.assertEqual(
                security._client_ip(self._scope(
                    [(b"x-forwarded-for", b"203.0.113.7")])),
                "198.51.100.1")

    def test_invalid_cidr_poisons_config(self):
        env = {"TRUST_PROXY_HEADERS": "1",
               "TRUSTED_PROXY_CIDRS": "198.51.100.0/24,not-a-cidr"}
        with mock.patch.dict(os.environ, env):
            self.assertEqual(
                security._client_ip(self._scope(
                    [(b"x-forwarded-for", b"203.0.113.7")])),
                "198.51.100.1")
            self.assertFalse(security.proxy_config_valid())

    def test_multiple_forwarded_for_headers_combined_in_order(self):
        env = {"TRUST_PROXY_HEADERS": "1",
               "TRUSTED_PROXY_CIDRS": "198.51.100.0/24"}
        headers = [(b"x-forwarded-for", b"6.6.6.6"),
                   (b"x-forwarded-for", b"203.0.113.7")]
        with mock.patch.dict(os.environ, env):
            # Rightmost entry across ALL headers is the appended client.
            self.assertEqual(security._client_ip(self._scope(headers)),
                             "203.0.113.7")

    def test_malformed_trusted_tail_falls_back_to_peer(self):
        env = {"TRUST_PROXY_HEADERS": "1",
               "TRUSTED_PROXY_CIDRS": "198.51.100.0/24"}
        for bad in (b"203.0.113.7:1234", b"not-an-ip", b"fe80::1%eth0",
                    b"[203.0.113.7]"):
            with mock.patch.dict(os.environ, env):
                self.assertEqual(
                    security._client_ip(self._scope(
                        [(b"x-forwarded-for", bad)])),
                    "198.51.100.1", bad)

    def test_ipv4_mapped_candidate_normalised(self):
        env = {"TRUST_PROXY_HEADERS": "1",
               "TRUSTED_PROXY_CIDRS": "198.51.100.0/24"}
        with mock.patch.dict(os.environ, env):
            self.assertEqual(
                security._client_ip(self._scope(
                    [(b"x-forwarded-for", b"::ffff:203.0.113.7")])),
                "203.0.113.7")


class SplitBucketTests(Round3TestCase):
    def test_unauthenticated_flood_does_not_lock_out_frontend(self):
        env = {"RATE_LIMIT_UNAUTHENTICATED_PER_IP_PER_MINUTE": "3",
               "RATE_LIMIT_AUTHENTICATED_PER_IP_PER_MINUTE": "100"}
        with mock.patch.dict(os.environ, env):
            security.reset_security_state_for_tests()
            codes = [self.client.post("/segment", json=segment_payload(),
                                      headers={"x-theograder-ai-secret": "wrong"})
                     .status_code for _ in range(5)]
            self.assertEqual(codes[:3], [401, 401, 401])
            self.assertEqual(codes[3], 429)
            # The legitimate secret holder from the same address works.
            resp = self.client.post("/segment", json=segment_payload(),
                                    headers=AUTH)
            self.assertEqual(resp.status_code, 200)
            # Health is a third bucket, unaffected by either.
            self.assertEqual(self.client.get("/health").status_code, 200)

    def test_authenticated_limit_does_not_block_health(self):
        env = {"RATE_LIMIT_AUTHENTICATED_PER_IP_PER_MINUTE": "1"}
        with mock.patch.dict(os.environ, env):
            security.reset_security_state_for_tests()
            self.assertEqual(self.client.post(
                "/segment", json=segment_payload(), headers=AUTH).status_code, 200)
            self.assertEqual(self.client.post(
                "/segment", json=segment_payload(), headers=AUTH).status_code, 429)
            self.assertEqual(self.client.get("/health").status_code, 200)


class DuplicateSecretAndPreflightTests(Round3TestCase):
    def test_duplicate_secret_header_rejected(self):
        resp = self.client.post(
            "/segment", json=segment_payload(),
            headers=[("x-theograder-ai-secret", SECRET),
                     ("x-theograder-ai-secret", SECRET)])
        self.assertEqual(resp.status_code, 400)

    def test_preflight_only_for_configured_origin(self):
        env = {"FRONTEND_ORIGIN": "https://theograder.example"}
        with mock.patch.dict(os.environ, env):
            ok = self.client.options("/segment", headers={
                "Origin": "https://theograder.example",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers":
                    "content-type, x-theograder-ai-secret",
            })
            self.assertEqual(ok.status_code, 204)
            self.assertEqual(ok.headers.get("access-control-allow-origin"),
                             "https://theograder.example")
            self.assertNotIn("access-control-allow-credentials", ok.headers)
            evil = self.client.options("/segment", headers={
                "Origin": "https://evil.example",
                "Access-Control-Request-Method": "POST",
            })
            self.assertEqual(evil.status_code, 403)
            self.assertNotIn("access-control-allow-origin", evil.headers)
            # Actual request still needs the secret, and carries CORS.
            resp = self.client.post("/segment", json=segment_payload(),
                                    headers={**AUTH,
                                             "Origin": "https://theograder.example"})
            self.assertEqual(resp.status_code, 200)
            self.assertEqual(resp.headers.get("access-control-allow-origin"),
                             "https://theograder.example")
            resp = self.client.post(
                "/segment", json=segment_payload(),
                headers={"Origin": "https://theograder.example"})
            self.assertEqual(resp.status_code, 401)


class SecretStrengthRound3Tests(unittest.TestCase):
    def test_phrase_and_keyboard_secrets_rejected(self):
        for weak in (
            "correct-horse-battery-staple-extra-words",
            "this-is-a-very-long-passphrase-indeed",
            "qwertyuiop-asdfghjkl-zxcvbnm-1234",
            "Xk9mQ2wErTyUiOpAsDfGhJkLzXcVbN123",  # keyboard runs inside
            "abcdefghijklmnop-1234567890-xyz!",   # alphabet sequence
        ):
            self.assertFalse(security.secret_strength_ok(weak), weak[:16])

    def test_random_secrets_accepted(self):
        self.assertTrue(security.secret_strength_ok(SECRET))
        self.assertTrue(security.secret_strength_ok(
            "kX9$mQ2!vR7#zL4&pW8@nB3^yT6*uH5%jF1"))


class ConcurrencyDeadlineTests(Round3TestCase):
    def _scope(self):
        return {
            "type": "http", "method": "POST", "path": "/segment",
            "headers": [(b"x-theograder-ai-secret", SECRET.encode())],
            "client": ("127.0.0.1", 1234),
        }

    def test_slot_held_during_body_read_and_body_deadline(self):
        async def run():
            async def downstream(scope, receive, send):
                await receive()
                await send({"type": "http.response.start", "status": 200,
                            "headers": []})
                await send({"type": "http.response.body", "body": b"ok"})

            middleware = security.SecurityMiddleware(downstream)
            env = {"MAX_CONCURRENT_REQUESTS": "1",
                   "BODY_READ_TIMEOUT_SECONDS": "1",
                   "SLOT_WAIT_TIMEOUT_SECONDS": "0"}
            with mock.patch.dict(os.environ, env):
                security.reset_security_state_for_tests()
                first_sent, second_sent = [], []

                async def slow_receive():
                    await asyncio.sleep(3)
                    return {"type": "http.request", "body": b"{}",
                            "more_body": False}

                async def fast_receive():
                    return {"type": "http.request", "body": b"{}",
                            "more_body": False}

                async def send1(message):
                    first_sent.append(message)

                async def send2(message):
                    second_sent.append(message)

                first = asyncio.create_task(
                    middleware(self._scope(), slow_receive, send1))
                await asyncio.sleep(0.2)
                # Slot is already taken even though no body arrived yet.
                await middleware(self._scope(), fast_receive, send2)
                await first
                return first_sent, second_sent

        first_sent, second_sent = asyncio.run(run())
        self.assertEqual(second_sent[0]["status"], 429)
        # Body deadline fires instead of waiting for the slow sender.
        self.assertEqual(first_sent[0]["status"], 408)

    def test_timeout_holds_slot_until_worker_thread_finishes(self):
        async def run():
            worker_done = {"done": False}

            def slow_worker():
                time.sleep(1.5)
                worker_done["done"] = True
                return "late"

            async def downstream(scope, receive, send):
                await receive()
                await run_heavy_sync(slow_worker)
                await send({"type": "http.response.start", "status": 200,
                            "headers": []})
                await send({"type": "http.response.body", "body": b"ok"})

            middleware = security.SecurityMiddleware(downstream)
            env = {"MAX_CONCURRENT_REQUESTS": "1",
                   "REQUEST_TIMEOUT_SECONDS": "1",
                   "SLOT_WAIT_TIMEOUT_SECONDS": "0"}
            with mock.patch.dict(os.environ, env):
                security.reset_security_state_for_tests()

                async def receive():
                    return {"type": "http.request", "body": b"{}",
                            "more_body": False}

                sent1, sent2, sent3 = [], [], []

                async def make_send(store):
                    async def send(message):
                        store.append(message)
                    return send

                await middleware(self._scope(), receive, await make_send(sent1))
                self.assertEqual(sent1[0]["status"], 504)
                self.assertFalse(worker_done["done"])
                # Timed-out worker still holds the only slot.
                await middleware(self._scope(), receive, await make_send(sent2))
                self.assertEqual(sent2[0]["status"], 429)
                # After the thread finishes, the slot frees.
                for _ in range(50):
                    if worker_done["done"]:
                        break
                    await asyncio.sleep(0.1)
                await asyncio.sleep(0.2)
                with mock.patch.dict(os.environ,
                                     {"REQUEST_TIMEOUT_SECONDS": "10"}):
                    await middleware(self._scope(), receive,
                                     await make_send(sent3))
                self.assertEqual(sent3[0]["status"], 200)

        asyncio.run(run())


class CleanOcrTests(unittest.TestCase):
    def test_preamble_and_fences_stripped(self):
        self.assertEqual(
            clean_ocr_output("Here is the extracted text:\n\nQUESTION 1\nAns"),
            "QUESTION 1\nAns")
        self.assertEqual(clean_ocr_output("```\nQUESTION 1\n```"),
                         "QUESTION 1")
        # Real first line containing a keyword is not a preamble.
        text = "The text structure of the cell is complex.\nMore answer."
        self.assertEqual(clean_ocr_output(text), text)

    def test_adversarial_input_is_linear_time(self):
        for adv in ("text " * 40000,
                    "structure follows text " * 9000,
                    "a" * 200000,
                    "text:\n" * 30000,
                    ("word " * 100 + "\n") * 400):
            start = time.perf_counter()
            clean_ocr_output(adv)
            elapsed = time.perf_counter() - start
            self.assertLess(elapsed, 1.0, f"{len(adv)} chars took {elapsed:.2f}s")


class ProviderCostBudgetTests(unittest.TestCase):
    def setUp(self):
        provider.reset_global_provider_cap_for_tests()

    def tearDown(self):
        provider.reset_global_provider_cap_for_tests()

    def test_cost_cap_not_just_call_count(self):
        budget = ProviderBudget(max_calls=100, deadline_seconds=60,
                                max_cost_units=10_000)
        budget.consume(cost_units=6_000)
        with self.assertRaises(ProviderUnavailable):
            budget.consume(cost_units=6_000)

    def test_global_cap_across_requests(self):
        env = {"PROVIDER_GLOBAL_COST_UNITS_PER_HOUR": "1000",
               "PROVIDER_GLOBAL_CALLS_PER_HOUR": "100"}
        with mock.patch.dict(os.environ, env):
            provider.reset_global_provider_cap_for_tests()
            first = ProviderBudget(max_calls=10, deadline_seconds=60,
                                   max_cost_units=100_000)
            second = ProviderBudget(max_calls=10, deadline_seconds=60,
                                    max_cost_units=100_000)
            first.consume(cost_units=900)
            with self.assertRaises(ProviderUnavailable):
                second.consume(cost_units=200)

    def test_deadline_anchored_at_request_start(self):
        budget = ProviderBudget(max_calls=10,
                                deadline_at=time.monotonic() - 1)
        with self.assertRaises(ProviderUnavailable):
            budget.consume()

    def test_cancellation_blocks_new_work(self):
        budget = ProviderBudget(max_calls=10, deadline_seconds=60)
        budget.cancel()
        with self.assertRaises(ProviderUnavailable):
            budget.consume()
        with self.assertRaises(ProviderUnavailable):
            budget.check_deadline()


class StrictModelOutputTests(Round3TestCase):
    def _rubric_content(self, mutate=None):
        payload = {
            "title": "Exam", "description": None, "courseCode": "IFS101",
            "examType": "Final", "totalMarks": 20,
            "questions": [{
                "questionNumber": "Q1", "questionText": "Define X",
                "maxScore": 20,
                "parts": [{"label": "a", "expectedAnswer": "X is...",
                           "keyPoints": ["point"], "marks": 20}],
            }],
        }
        if mutate:
            mutate(payload)
        return json.dumps(payload)

    def test_valid_rubric_accepted_typed_parts(self):
        from app.routes.rubric_extraction import _result_from_model_content

        result = _result_from_model_content(self._rubric_content())
        self.assertTrue(result.success)
        self.assertEqual(result.rubric.questions[0].parts[0].label, "a")

    def test_prose_duplicate_keys_and_extra_fields_rejected(self):
        from app.routes.rubric_extraction import _result_from_model_content

        with self.assertRaises(Exception):
            _result_from_model_content("Here is the rubric: "
                                       + self._rubric_content())
        with self.assertRaises(Exception):
            _result_from_model_content(
                '{"title": "a", "title": "b", "questions": [],'
                ' "totalMarks": 0}')
        with self.assertRaises(Exception):
            _result_from_model_content(self._rubric_content(
                lambda p: p.update({"surprise": True})))
        with self.assertRaises(Exception):
            _result_from_model_content(self._rubric_content(
                lambda p: p["questions"][0]["parts"][0].update(
                    {"marks": "lots"})))
        with self.assertRaises(Exception):
            _result_from_model_content(self._rubric_content(
                lambda p: p["questions"].append(p["questions"][0])))


class ExifAndParserTests(unittest.TestCase):
    def _jpeg_with_exif(self):
        from PIL import Image

        img = Image.new("RGB", (20, 20), "white")
        exif = Image.Exif()
        exif[271] = "TestCamera"          # Make
        exif[315] = "Private Person"      # Artist
        buf = io.BytesIO()
        img.save(buf, format="JPEG", exif=exif.tobytes())
        return buf.getvalue()

    def test_exif_stripped_by_sanitize(self):
        from PIL import Image

        from app.utils.uploads import sanitize_image

        original = self._jpeg_with_exif()
        self.assertIn(b"TestCamera", original)
        clean = sanitize_image(original, "jpeg")
        self.assertNotIn(b"TestCamera", clean)
        self.assertNotIn(b"Private Person", clean)
        with Image.open(io.BytesIO(clean)) as img:
            self.assertEqual(img.size, (20, 20))
            self.assertFalse(dict(img.getexif()))

    def test_ocr_image_path_yields_sanitized_bytes(self):
        original = self._jpeg_with_exif()
        pages = list(ocr_service.iter_file_page_images(original, "x.jpg"))
        self.assertEqual(len(pages), 1)
        self.assertNotIn(b"TestCamera", pages[0])

    def test_pdf_text_capped_in_sandbox(self):
        import pypdf as PyPDF2

        from app.utils.uploads import pdf_text

        writer = PyPDF2.PdfWriter()
        writer.add_blank_page(width=612, height=792)
        buf = io.BytesIO()
        writer.write(buf)
        self.assertEqual(pdf_text(buf.getvalue(), 100), "")


class EmbeddingCacheSafetyTests(unittest.TestCase):
    def setUp(self):
        embeddings._cache.clear()

    def tearDown(self):
        embeddings._cache.clear()

    def test_cache_key_is_keyed_not_plain_sha256(self):
        import hashlib

        key = embeddings.cache_key("student answer")
        plain = hashlib.sha256(
            (embeddings.EMBEDDING_MODEL + "\x00student answer").encode()
        ).hexdigest()
        self.assertNotEqual(key, plain)
        self.assertRegex(key, r"^[0-9a-f]{64}$")

    def test_string_and_zero_vectors_rejected(self):
        for vector in (["0.1"] * 1536, [0.0] * 1536, [True] * 1536):
            client = mock.Mock()
            client.embeddings.create.return_value = mock.Mock(
                data=[mock.Mock(embedding=vector, index=0)],
                model=embeddings.EMBEDDING_MODEL)
            with mock.patch.object(embeddings, "get_openai_client",
                                   return_value=client):
                with self.assertRaises(embeddings.EmbeddingError):
                    embeddings.get_embeddings_batch(["answer"])


class LoggingPrivacyTests(Round3TestCase):
    def test_safe_path_label(self):
        self.assertEqual(security.safe_path_label("/grade"), "/grade")
        self.assertEqual(
            security.safe_path_label("/grade/IFS-24-9293-secret"),
            "<unmatched>")

    def test_auth_failure_logging_rate_limited(self):
        with self.assertLogs("theograder.ai_service", level="WARNING") as logs:
            for _ in range(5):
                self.client.post("/segment", json=segment_payload(),
                                 headers={"x-theograder-ai-secret": "wrong"})
        failures = [line for line in logs.output
                    if "ai_service_auth_failure" in line]
        self.assertEqual(len(failures), 1)
        self.assertNotIn("wrong", failures[0])


class DeploymentConfigTests(unittest.TestCase):
    def _read(self, name):
        import pathlib

        return (pathlib.Path(__file__).resolve().parent.parent / name).read_text()

    def test_uvicorn_proxy_and_limits_flags(self):
        for name in ("Dockerfile", "start.sh"):
            content = self._read(name)
            self.assertIn("--no-proxy-headers", content, name)
            self.assertIn("--limit-concurrency", content, name)
            self.assertIn("--workers 1", content, name)

    def test_lockfile_hashes_and_no_pdf2image(self):
        lock = self._read("requirements.lock")
        self.assertIn("--hash=sha256:", lock)
        self.assertNotIn("pdf2image", lock.lower())
        self.assertNotIn("pdf2image", self._read("requirements.txt").lower())
        self.assertIn("--require-hashes", self._read("Dockerfile"))

    def test_app_code_not_writable_by_runtime_user(self):
        dockerfile = self._read("Dockerfile")
        self.assertIn("chmod -R a-w /app", dockerfile)
        self.assertNotIn("chown -R appuser", dockerfile)
        compose = self._read("docker-compose.yml")
        self.assertIn("read_only: true", compose)
        self.assertIn("cap_drop", compose)


if __name__ == "__main__":
    unittest.main()
