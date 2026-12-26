"""Server-to-server authentication, rate limiting, concurrency and size caps.

The AI service is called only by the TheoGrader Next.js server. It must never
be callable directly from a browser: every non-health route requires the
shared secret in the ``x-theograder-ai-secret`` header.

Fail-closed rules
-----------------
* If ``AI_SERVICE_SHARED_SECRET`` is set it must be at least 32 characters
  and every request must present it (constant-time comparison).
* If it is missing/short the service refuses all non-health traffic, except
  when ``ENVIRONMENT`` is explicitly ``development``/``test``/``local`` and
  the process is not running on Render. Production therefore fails closed.
"""
from __future__ import annotations

import asyncio
import hashlib
import hmac
import ipaddress
import json
import logging
import math
import os
import time
from collections import OrderedDict, deque

logger = logging.getLogger("theograder.ai_service")

SECRET_HEADER = "x-theograder-ai-secret"
MIN_SECRET_LENGTH = 32
HEALTH_PATHS = {"/", "/health"}

# Defaults are deliberately bounded; every value can be tuned by env var
# within the hard ceilings enforced in _env_int.
DEFAULT_MAX_REQUEST_BYTES = 21 * 1024 * 1024  # frontend upload limit is 20 MB
DEFAULT_MAX_FILE_BYTES = 20 * 1024 * 1024
DEFAULT_RATE_PER_IP = 120          # requests / minute / client IP
DEFAULT_RATE_GLOBAL = 600          # authenticated requests / minute
DEFAULT_MAX_CONCURRENT = 4         # heavy requests in flight
DEFAULT_REQUEST_TIMEOUT = 180      # seconds


def _env_int(name: str, default: int, minimum: int, maximum: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw)
    except ValueError:
        return default
    return max(minimum, min(value, maximum))


def max_request_bytes() -> int:
    return _env_int("MAX_REQUEST_BYTES", DEFAULT_MAX_REQUEST_BYTES,
                    1, 64 * 1024 * 1024)


def max_file_bytes() -> int:
    return _env_int("MAX_FILE_BYTES", DEFAULT_MAX_FILE_BYTES,
                    1, 64 * 1024 * 1024)


def is_production() -> bool:
    env = (os.getenv("ENVIRONMENT") or os.getenv("APP_ENV") or "").strip().lower()
    if env in {"production", "prod", "staging"}:
        return True
    # Render injects these into every service; their presence means deployed.
    return bool(os.getenv("RENDER") or os.getenv("RENDER_SERVICE_ID"))


def _dev_bypass_allowed() -> bool:
    if is_production():
        return False
    env = (os.getenv("ENVIRONMENT") or os.getenv("APP_ENV") or "").strip().lower()
    return env in {"development", "dev", "test", "local"}


_PLACEHOLDER_MARKERS = (
    "change-me", "changeme", "placeholder", "example-secret",
    "your-secret", "your_secret", "insert-secret", "replace-me",
    "replace_me", "default-secret", "secret-here",
)


def secret_strength_ok(secret: str) -> bool:
    """Length alone is not strength: a 64-char string of one repeated
    character, or a documented placeholder, must fail closed. A random
    hex/base64 secret of 32+ chars passes easily (Shannon entropy of
    random hex is ~4 bits/char); the bar is set well below that so a
    properly generated secret is never rejected at rollout."""
    if len(secret) < MIN_SECRET_LENGTH:
        return False
    lowered = secret.lower()
    if any(marker in lowered for marker in _PLACEHOLDER_MARKERS):
        return False
    n = len(secret)
    counts: dict[str, int] = {}
    for ch in secret:
        counts[ch] = counts.get(ch, 0) + 1
    if len(counts) < 10:
        return False
    # Reject short-period repetitions ("0123456789" x4, "abcd" x16):
    # high per-character entropy on paper, trivially guessable in fact.
    for period in range(1, 17):
        unit = secret[:period]
        if (unit * (n // period + 1))[:n] == secret:
            return False
    entropy = -sum((c / n) * math.log2(c / n) for c in counts.values())
    return entropy >= 3.0


def configured_secret() -> str | None:
    secret = os.getenv("AI_SERVICE_SHARED_SECRET") or ""
    return secret if secret_strength_ok(secret) else None


def secret_matches(presented: str | None) -> bool:
    """Constant-time check. Hashing first keeps compare_digest inputs the
    same length regardless of what the caller sent."""
    expected = configured_secret()
    if expected is None or not presented:
        return False
    return hmac.compare_digest(
        hashlib.sha256(presented.encode("utf-8")).digest(),
        hashlib.sha256(expected.encode("utf-8")).digest(),
    )


def docs_enabled() -> bool:
    if is_production():
        return False
    return (os.getenv("ENABLE_API_DOCS") or "").strip().lower() in {"1", "true", "yes"}


def allowed_frontend_origin() -> str | None:
    """Exact origin only. Wildcards, paths and non-HTTPS (outside local dev)
    are rejected; no origin configured means no CORS at all, which is the
    correct posture for a server-to-server service."""
    origin = (os.getenv("FRONTEND_ORIGIN") or "").strip().rstrip("/")
    if not origin or "*" in origin:
        return None
    if origin.startswith("https://") and "/" not in origin[len("https://"):]:
        return origin
    if _dev_bypass_allowed() and origin.startswith("http://localhost"):
        return origin
    return None


class _RateLimiter:
    """In-process sliding-window limiter. The service runs a single worker
    (see Dockerfile), so in-process state is authoritative for this instance.
    A multi-instance deployment needs a shared limiter at the platform edge.

    Memory is hard-bounded: per-IP buckets live in an LRU map capped at
    RATE_LIMIT_MAX_BUCKETS (default 10000). Expired buckets are pruned
    periodically and the least-recently-seen bucket is evicted when the cap
    is hit, so rotating source IPs cannot grow memory without bound. The
    health endpoint has its own generous per-IP bucket so platform health
    checks keep working while health-flooding is still braked."""

    WINDOW = 60.0

    def __init__(self) -> None:
        self._per_ip: "OrderedDict[str, deque]" = OrderedDict()
        self._health: "OrderedDict[str, deque]" = OrderedDict()
        self._global: deque = deque()
        self._lock = asyncio.Lock()
        self._checks_since_prune = 0

    @staticmethod
    def _max_buckets() -> int:
        return _env_int("RATE_LIMIT_MAX_BUCKETS", 10000, 100, 1000000)

    def _prune(self, buckets: "OrderedDict[str, deque]", now: float) -> None:
        cutoff = now - self.WINDOW
        stale = [k for k, v in buckets.items() if not v or v[-1] <= cutoff]
        for k in stale:
            del buckets[k]

    def _bucket_for(self, buckets, client_ip: str, now: float) -> deque:
        bucket = buckets.get(client_ip)
        if bucket is not None:
            buckets.move_to_end(client_ip)
            return bucket
        # New bucket: keep the map bounded by pruning expired entries
        # first, then evicting least-recently-seen if still at cap.
        if len(buckets) >= self._max_buckets():
            self._prune(buckets, now)
            while len(buckets) >= self._max_buckets():
                buckets.popitem(last=False)
        bucket = deque()
        buckets[client_ip] = bucket
        return bucket

    async def check(self, client_ip: str, *, stage: str) -> bool:
        """stage="ip" counts the per-IP bucket; stage="global" counts only
        the global authenticated bucket (so one request is never double
        counted against its IP); stage="health" counts the health bucket."""
        now = time.monotonic()
        async with self._lock:
            self._checks_since_prune += 1
            if self._checks_since_prune >= 1000:
                self._checks_since_prune = 0
                self._prune(self._per_ip, now)
                self._prune(self._health, now)
            if stage in ("ip", "health"):
                if stage == "ip":
                    buckets, limit = self._per_ip, _env_int(
                        "RATE_LIMIT_PER_IP_PER_MINUTE",
                        DEFAULT_RATE_PER_IP, 1, 100000)
                else:
                    buckets, limit = self._health, _env_int(
                        "RATE_LIMIT_HEALTH_PER_IP_PER_MINUTE", 600, 10, 100000)
                bucket = self._bucket_for(buckets, client_ip, now)
                while bucket and bucket[0] <= now - self.WINDOW:
                    bucket.popleft()
                if len(bucket) >= limit:
                    return False
                bucket.append(now)
                return True
            if stage == "global":
                global_limit = _env_int("RATE_LIMIT_GLOBAL_PER_MINUTE",
                                        DEFAULT_RATE_GLOBAL, 1, 100000)
                while self._global and self._global[0] <= now - self.WINDOW:
                    self._global.popleft()
                if len(self._global) >= global_limit:
                    return False
                self._global.append(now)
            return True

    def reset(self) -> None:
        self._per_ip.clear()
        self._health.clear()
        self._global.clear()
        self._checks_since_prune = 0

    def bucket_count_for_tests(self) -> int:
        return len(self._per_ip) + len(self._health)


_rate_limiter = _RateLimiter()
_semaphore: asyncio.Semaphore | None = None
_semaphore_limit: int | None = None


def _get_semaphore() -> asyncio.Semaphore:
    global _semaphore, _semaphore_limit
    limit = _env_int("MAX_CONCURRENT_REQUESTS", DEFAULT_MAX_CONCURRENT, 1, 64)
    if _semaphore is None or _semaphore_limit != limit:
        _semaphore = asyncio.Semaphore(limit)
        _semaphore_limit = limit
    return _semaphore


def reset_security_state_for_tests() -> None:
    global _semaphore, _semaphore_limit
    _rate_limiter.reset()
    _semaphore = None
    _semaphore_limit = None


def _trusted_proxy_hops() -> int:
    """How many appending proxies sit in front of this process.

    Safe default is 0: X-Forwarded-For is ignored entirely and the direct
    peer address is used, so a caller cannot spoof its rate-limit bucket.
    Set TRUST_PROXY_HEADERS to the number of trusted appending proxies
    (e.g. "1" when the platform edge appends the real client IP) only
    after confirming the platform actually appends rather than forwards
    the caller-supplied header. Legacy "true"/"yes" means 1 hop."""
    raw = (os.getenv("TRUST_PROXY_HEADERS") or "").strip().lower()
    if raw in {"true", "yes"}:
        return 1
    try:
        return max(0, min(int(raw), 10))
    except ValueError:
        return 0


def _peer_is_trusted_proxy(peer: str | None) -> bool:
    """Optional TRUSTED_PROXY_CIDRS (comma-separated): when set, forwarded
    headers are honoured only if the direct peer is inside one of them."""
    raw = (os.getenv("TRUSTED_PROXY_CIDRS") or "").strip()
    if not raw:
        return True
    if not peer:
        return False
    try:
        peer_ip = ipaddress.ip_address(peer)
    except ValueError:
        return False
    for cidr in raw.split(","):
        try:
            if peer_ip in ipaddress.ip_network(cidr.strip(), strict=False):
                return True
        except ValueError:
            continue
    return False


def _client_ip(scope) -> str:
    client = scope.get("client")
    peer = client[0] if client else None
    hops = _trusted_proxy_hops()
    if hops and _peer_is_trusted_proxy(peer):
        for name, value in scope.get("headers", []):
            if name == b"x-forwarded-for":
                entries = [e.strip() for e in
                           value.decode("latin-1").split(",") if e.strip()]
                # Each trusted proxy appends the address it saw, so the
                # real client is `hops` entries from the right. Entries
                # further left are caller-supplied and spoofable; the
                # first entry must never be trusted.
                if len(entries) >= hops:
                    candidate = entries[-hops]
                    try:
                        return str(ipaddress.ip_address(candidate))
                    except ValueError:
                        break
                break
    return peer or "unknown"


async def _send_json(send, status: int, detail: str, extra_headers=None) -> None:
    body = json.dumps({"detail": detail}).encode("utf-8")
    headers = [
        (b"content-type", b"application/json"),
        (b"content-length", str(len(body)).encode("latin-1")),
        (b"x-content-type-options", b"nosniff"),
        (b"cache-control", b"no-store"),
    ]
    if extra_headers:
        headers.extend(extra_headers)
    await send({"type": "http.response.start", "status": status, "headers": headers})
    await send({"type": "http.response.body", "body": body})


class SecurityMiddleware:
    """Pure ASGI middleware: auth, rate limits, body cap, concurrency, timeout.

    Order matters: per-IP rate limit first (brute-force brake), then auth,
    then the global authenticated limit, body-size cap, concurrency slot and
    finally the request timeout around the downstream app.
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        path = scope.get("path", "")
        method = scope.get("method", "GET")
        client_ip = _client_ip(scope)
        if path in HEALTH_PATHS and method in {"GET", "HEAD"}:
            # Generous per-IP brake: platform health checks (a few per
            # minute from a small set of addresses) are unaffected, but
            # health-flooding is no longer free.
            if not await _rate_limiter.check(client_ip, stage="health"):
                await _send_json(send, 429, "Too many requests",
                                 [(b"retry-after", b"60")])
                return
            await self.app(scope, receive, send)
            return

        headers = {k.decode("latin-1").lower(): v.decode("latin-1")
                   for k, v in scope.get("headers", [])}

        if not await _rate_limiter.check(client_ip, stage="ip"):
            await _send_json(send, 429, "Too many requests",
                             [(b"retry-after", b"60")])
            return

        secret = configured_secret()
        if secret is None:
            if not _dev_bypass_allowed():
                logger.error("ai_service_misconfigured: shared secret missing or too weak")
                await _send_json(send, 503, "Service unavailable")
                return
        elif not secret_matches(headers.get(SECRET_HEADER)):
            await _send_json(send, 401, "Unauthorized")
            return

        if not await _rate_limiter.check(client_ip, stage="global"):
            await _send_json(send, 429, "Too many requests",
                             [(b"retry-after", b"60")])
            return

        # Body-size cap, enforced BEFORE the app runs. The whole body is
        # pre-read here (bounded by the cap) and replayed to the app, so
        # an oversized chunked body is rejected with 413 and the app can
        # never process a truncated prefix of it. Buffering is bounded by
        # MAX_REQUEST_BYTES and every upload path already materialises the
        # file in memory, so this adds no new unbounded allocation.
        cap = max_request_bytes()
        declared_lengths = {
            v.decode("latin-1").strip()
            for k, v in scope.get("headers", [])
            if k.lower() == b"content-length"
        }
        if len(declared_lengths) > 1:
            await _send_json(send, 400, "Invalid request")
            return
        declared = None
        if declared_lengths:
            try:
                declared = int(declared_lengths.pop())
            except ValueError:
                await _send_json(send, 400, "Invalid request")
                return
            if declared < 0:
                await _send_json(send, 400, "Invalid request")
                return
            if declared > cap:
                await _send_json(send, 413, "Request too large")
                return

        body_chunks: list[bytes] = []
        received = 0
        while True:
            message = await receive()
            if message.get("type") == "http.disconnect":
                return
            if message.get("type") != "http.request":
                continue
            chunk = message.get("body", b"")
            received += len(chunk)
            if received > cap or (declared is not None and received > declared):
                await _send_json(send, 413, "Request too large")
                return
            if chunk:
                body_chunks.append(chunk)
            if not message.get("more_body", False):
                break
        body = b"".join(body_chunks)
        replayed = False

        async def replay_receive():
            nonlocal replayed
            if not replayed:
                replayed = True
                return {"type": "http.request", "body": body,
                        "more_body": False}
            return {"type": "http.disconnect"}

        semaphore = _get_semaphore()
        try:
            await asyncio.wait_for(semaphore.acquire(), timeout=2.0)
        except asyncio.TimeoutError:
            await _send_json(send, 429, "Too many requests",
                             [(b"retry-after", b"5")])
            return

        response_started = False

        async def tracking_send(message):
            nonlocal response_started
            if message.get("type") == "http.response.start":
                response_started = True
                hdrs = list(message.get("headers", []))
                hdrs.append((b"x-content-type-options", b"nosniff"))
                hdrs.append((b"cache-control", b"no-store"))
                message = {**message, "headers": hdrs}
            await send(message)

        timeout = _env_int("REQUEST_TIMEOUT_SECONDS",
                           DEFAULT_REQUEST_TIMEOUT, 1, 900)
        # Per-request provider budget: hard cap on OpenAI calls and a
        # deadline inside the request timeout, so retry amplification
        # cannot turn one request into unbounded provider spend and
        # provider work stops being started once the deadline passes.
        from app.services.provider import ProviderBudget, budget_scope

        budget = ProviderBudget(
            max_calls=_env_int("PROVIDER_MAX_CALLS_PER_REQUEST", 80, 1, 1000),
            deadline_seconds=max(1.0, timeout - 5.0),
        )
        try:
            with budget_scope(budget):
                await asyncio.wait_for(
                    self.app(scope, replay_receive, tracking_send),
                    timeout=timeout,
                )
        except asyncio.TimeoutError:
            logger.warning("ai_service_request_timeout path=%s", path)
            if not response_started:
                await _send_json(send, 504, "Request timed out")
        finally:
            semaphore.release()
