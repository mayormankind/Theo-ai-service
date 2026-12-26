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
import os
import time
from collections import deque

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


def configured_secret() -> str | None:
    secret = os.getenv("AI_SERVICE_SHARED_SECRET") or ""
    return secret if len(secret) >= MIN_SECRET_LENGTH else None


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
    A multi-instance deployment needs a shared limiter at the platform edge."""

    def __init__(self) -> None:
        self._per_ip: dict[str, deque] = {}
        self._global: deque = deque()
        self._lock = asyncio.Lock()

    async def check(self, client_ip: str, *, stage: str) -> bool:
        """stage="ip" counts the per-IP bucket; stage="global" counts only
        the global authenticated bucket (so one request is never double
        counted against its IP)."""
        now = time.monotonic()
        window = 60.0
        per_ip_limit = _env_int("RATE_LIMIT_PER_IP_PER_MINUTE",
                                DEFAULT_RATE_PER_IP, 1, 100000)
        global_limit = _env_int("RATE_LIMIT_GLOBAL_PER_MINUTE",
                                DEFAULT_RATE_GLOBAL, 1, 100000)
        async with self._lock:
            if stage == "ip":
                bucket = self._per_ip.setdefault(client_ip, deque())
                while bucket and bucket[0] <= now - window:
                    bucket.popleft()
                if len(bucket) >= per_ip_limit:
                    return False
                bucket.append(now)
            # Opportunistic cleanup so the dict cannot grow without bound.
            if len(self._per_ip) > 10000:
                stale = [k for k, v in self._per_ip.items() if not v]
                for k in stale:
                    del self._per_ip[k]
            if stage == "global":
                while self._global and self._global[0] <= now - window:
                    self._global.popleft()
                if len(self._global) >= global_limit:
                    return False
                self._global.append(now)
            return True

    def reset(self) -> None:
        self._per_ip.clear()
        self._global.clear()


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


def _client_ip(scope) -> str:
    if (os.getenv("TRUST_PROXY_HEADERS") or "").strip().lower() in {"1", "true", "yes"}:
        for name, value in scope.get("headers", []):
            if name == b"x-forwarded-for":
                candidate = value.decode("latin-1").split(",")[0].strip()
                try:
                    return str(ipaddress.ip_address(candidate))
                except ValueError:
                    break
    client = scope.get("client")
    return client[0] if client else "unknown"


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
        if path in HEALTH_PATHS and method in {"GET", "HEAD"}:
            await self.app(scope, receive, send)
            return

        headers = {k.decode("latin-1").lower(): v.decode("latin-1")
                   for k, v in scope.get("headers", [])}
        client_ip = _client_ip(scope)

        if not await _rate_limiter.check(client_ip, stage="ip"):
            await _send_json(send, 429, "Too many requests",
                             [(b"retry-after", b"60")])
            return

        secret = configured_secret()
        if secret is None:
            if not _dev_bypass_allowed():
                logger.error("ai_service_misconfigured: shared secret missing or too short")
                await _send_json(send, 503, "Service unavailable")
                return
        elif not secret_matches(headers.get(SECRET_HEADER)):
            await _send_json(send, 401, "Unauthorized")
            return

        if not await _rate_limiter.check(client_ip, stage="global"):
            await _send_json(send, 429, "Too many requests",
                             [(b"retry-after", b"60")])
            return

        # Body-size cap. Content-Length is checked up front; chunked bodies
        # are counted as they stream and rejected past the cap without
        # buffering more than the cap.
        cap = max_request_bytes()
        content_length = headers.get("content-length")
        if content_length is not None:
            try:
                if int(content_length) > cap:
                    await _send_json(send, 413, "Request too large")
                    return
            except ValueError:
                await _send_json(send, 400, "Invalid request")
                return

        received = 0
        too_large = False

        async def capped_receive():
            nonlocal received, too_large
            message = await receive()
            if message.get("type") == "http.request":
                received += len(message.get("body", b""))
                if received > cap:
                    too_large = True
                    # Stop feeding the app; it will see an empty final chunk
                    # and the 413 below replaces whatever it produces only if
                    # no response has started. Upload readers enforce their
                    # own streaming cap as the primary control.
                    return {"type": "http.request", "body": b"", "more_body": False}
            return message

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
                if too_large and not response_started:
                    response_started = True
                    await _send_json(send, 413, "Request too large")
                    return
                response_started = True
                # Security headers on every protected response.
                hdrs = list(message.get("headers", []))
                hdrs.append((b"x-content-type-options", b"nosniff"))
                hdrs.append((b"cache-control", b"no-store"))
                message = {**message, "headers": hdrs}
            elif too_large and message.get("type") == "http.response.body":
                return  # swallow downstream body after our 413
            await send(message)

        timeout = _env_int("REQUEST_TIMEOUT_SECONDS",
                           DEFAULT_REQUEST_TIMEOUT, 1, 900)
        try:
            await asyncio.wait_for(
                self.app(scope, capped_receive, tracking_send), timeout=timeout
            )
        except asyncio.TimeoutError:
            logger.warning("ai_service_request_timeout path=%s", path)
            if not response_started:
                await _send_json(send, 504, "Request timed out")
        finally:
            semaphore.release()
