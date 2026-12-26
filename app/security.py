"""Server-to-server authentication, rate limiting, concurrency and size caps.

The AI service is called only by the TheoGrader Next.js server. It must never
be callable directly from a browser: every non-health route requires the
shared secret in the ``x-theograder-ai-secret`` header.

Fail-closed rules
-----------------
* If ``AI_SERVICE_SHARED_SECRET`` is set it must be a strong random value
  (see :func:`secret_strength_ok`) and every request must present it
  (constant-time comparison, exactly one header).
* If it is missing/weak the service refuses all non-health traffic, except
  when ``ENVIRONMENT`` is explicitly ``development``/``test``/``local``,
  ``ALLOW_DEV_AUTH_BYPASS=1`` is also set, and the process is not running
  in a container or on a hosting platform. Production (and the shipped
  docker-compose, which sets ``ENVIRONMENT=production``) fails closed.
* Proxy headers are ignored unless BOTH ``TRUST_PROXY_HEADERS`` (number of
  trusted appending hops) and ``TRUSTED_PROXY_CIDRS`` (the direct peers
  allowed to speak for clients) are configured. An empty CIDR list never
  trusts a proxy header. Uvicorn is also run with ``--no-proxy-headers``
  so this module is the only place X-Forwarded-For is interpreted.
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
import re
import time
from urllib.parse import urlparse
from collections import OrderedDict, deque

logger = logging.getLogger("theograder.ai_service")

SECRET_HEADER = "x-theograder-ai-secret"
MIN_SECRET_LENGTH = 32
MAX_SECRET_LENGTH = 512
HEALTH_PATHS = {"/", "/health"}

# Route templates that may appear in logs. Anything else is logged as
# "<unmatched>" so caller-controlled paths (which can contain student
# identifiers or tokens) never reach log storage.
KNOWN_PATHS = {
    "/", "/health", "/segment", "/grade", "/ocr", "/similarity",
    "/extract/from-text", "/extract/from-document", "/extract-identity",
    "/docs", "/redoc", "/openapi.json",
}


def safe_path_label(path: str) -> str:
    return path if path in KNOWN_PATHS else "<unmatched>"

# Defaults are deliberately bounded; every value can be tuned by env var
# within the hard ceilings enforced in _env_int.
DEFAULT_MAX_REQUEST_BYTES = 21 * 1024 * 1024  # frontend upload limit is 20 MB
DEFAULT_MAX_FILE_BYTES = 20 * 1024 * 1024
DEFAULT_RATE_AUTHENTICATED_PER_IP = 120   # requests / minute / client IP
DEFAULT_RATE_UNAUTHENTICATED_PER_IP = 60  # failed/absent-secret requests
DEFAULT_RATE_GLOBAL = 600                 # authenticated requests / minute
DEFAULT_RATE_UNAUTHENTICATED_GLOBAL = 600  # failed/absent-secret / minute, all IPs
# Joint memory budget (README "Instance sizing"): each heavy request
# can hold a 21MiB body plus file/sanitised/base64 copies in the parent
# and a parser/render child, so concurrency is the peak-memory
# multiplier and is capped at 2 even via env.
DEFAULT_MAX_CONCURRENT = 2                # heavy requests in flight
DEFAULT_REQUEST_TIMEOUT = 180             # seconds, from request start
DEFAULT_BODY_READ_TIMEOUT = 30            # seconds to receive the body
DEFAULT_SLOT_WAIT_TIMEOUT = 2             # seconds waiting for a slot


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
    # Hard ceiling near the default: the body is buffered whole, per
    # concurrent request, so an env typo must not multiply peak memory.
    return _env_int("MAX_REQUEST_BYTES", DEFAULT_MAX_REQUEST_BYTES,
                    1, 22 * 1024 * 1024)


def max_file_bytes() -> int:
    return _env_int("MAX_FILE_BYTES", DEFAULT_MAX_FILE_BYTES,
                    1, 20 * 1024 * 1024)


def is_production() -> bool:
    env = (os.getenv("ENVIRONMENT") or os.getenv("APP_ENV") or "").strip().lower()
    if env in {"production", "prod", "staging"}:
        return True
    # Render injects these into every service; their presence means deployed.
    return bool(os.getenv("RENDER") or os.getenv("RENDER_SERVICE_ID"))


def _in_container_or_platform() -> bool:
    if os.getenv("RENDER") or os.getenv("RENDER_SERVICE_ID"):
        return True
    if os.getenv("KUBERNETES_SERVICE_HOST"):
        return True
    return os.path.exists("/.dockerenv") or os.path.exists("/run/.containerenv")


def _is_local_dev_environment() -> bool:
    """Explicit local development only: a dev ENVIRONMENT value, and not
    a container/platform deployment (where ENVIRONMENT=development in a
    compose file or dashboard must never weaken auth)."""
    if is_production() or _in_container_or_platform():
        return False
    env = (os.getenv("ENVIRONMENT") or os.getenv("APP_ENV") or "").strip().lower()
    return env in {"development", "dev", "test", "local"}


def _dev_bypass_allowed() -> bool:
    # Two explicit opt-ins, local only. ENVIRONMENT alone (the old rule)
    # meant any deployment that inherited a development value, including
    # the shipped docker-compose, silently dropped authentication when
    # the secret was missing.
    if not _is_local_dev_environment():
        return False
    return (os.getenv("ALLOW_DEV_AUTH_BYPASS") or "").strip().lower() in {
        "1", "true", "yes"}


_PLACEHOLDER_MARKERS = (
    "change-me", "changeme", "placeholder", "example-secret",
    "your-secret", "your_secret", "insert-secret", "replace-me",
    "replace_me", "default-secret", "secret-here",
    # Common human-chosen fragments: a machine-generated secret
    # containing one of these by chance is vanishingly unlikely, and
    # failing closed only asks the operator to regenerate.
    "password", "letmein", "iloveyou", "sunshine", "monkey",
    "dragon", "football", "welcome", "admin123", "theograder",
)

# Keyboard walks and sequences are guessable even at length.
_KEYBOARD_ROWS = (
    "qwertyuiop", "asdfghjkl", "zxcvbnm", "1234567890",
    "abcdefghijklmnopqrstuvwxyz",
    # Column/diagonal walks ("1qaz2wsx...", "qazwsxedc...").
    "1qaz2wsx3edc4rfv5tgb6yhn7ujm8ik9ol0p",
    "qazwsxedcrfvtgbyhnujmikolp",
)


def _has_keyboard_or_sequence_run(lowered: str, run: int = 6) -> bool:
    for row in _KEYBOARD_ROWS:
        for source in (row, row[::-1]):
            for start in range(len(source) - run + 1):
                if source[start:start + run] in lowered:
                    return True
    return False


def secret_strength_ok(secret: str) -> bool:
    """Length alone is not strength. Fail closed on placeholders, common
    fragments, repeated units, keyboard/sequence walks (including
    separator-spaced and column walks), and word phrases (four or more
    alphabetic words, camelCase included, with or without digits or
    symbols mixed in): a shared secret must be machine-generated
    random, e.g. ``openssl rand -hex 32``. The bar stays well below
    random hex/base64 entropy so a properly generated secret is never
    rejected at rollout."""
    if not (MIN_SECRET_LENGTH <= len(secret) <= MAX_SECRET_LENGTH):
        return False
    # A generated secret contains no whitespace or control characters;
    # their presence means a human typed a phrase. (Outer whitespace
    # from the env value is stripped before this check.)
    if any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127
           for ch in secret):
        return False
    lowered = secret.lower()
    if any(marker in lowered for marker in _PLACEHOLDER_MARKERS):
        return False
    if _has_keyboard_or_sequence_run(lowered):
        return False
    # Separator-spaced walks ("q w e r t y...", "a-b-c-d-e-f...") are
    # the same walk with the separators removed.
    compact = re.sub(r"[^a-z0-9]", "", lowered)
    if _has_keyboard_or_sequence_run(compact):
        return False
    # Word phrases, including camelCase and digit/symbol decoration
    # ("correct-horse-battery-staple-2026!", "TheQuickBrownFox...1!"):
    # four or more word-like tokens covering most of the secret.
    camel_split = re.sub(r"(?<=[a-z])(?=[A-Z])", "-", secret)
    tokens = [t for t in re.split(r"[^A-Za-z]+", camel_split) if t]
    word_tokens = [t for t in tokens if len(t) >= 3]
    if (len(word_tokens) >= 4
            and sum(len(t) for t in tokens) >= 0.6 * len(secret)
            and len(set(t.lower() for t in word_tokens)) >= 3):
        return False  # a phrase, not a random secret
    # A repeated token ("letmein-letmein-...", "sunshine-sunshine-...")
    # is guessable however it is decorated.
    lowered_tokens = [t.lower() for t in tokens if len(t) >= 4]
    if lowered_tokens and max(
            lowered_tokens.count(t) for t in set(lowered_tokens)) >= 3:
        return False
    n = len(secret)
    counts: dict[str, int] = {}
    for ch in secret:
        counts[ch] = counts.get(ch, 0) + 1
    if len(counts) < 10:
        return False
    # Reject repetitions of any period, exact or near-exact and
    # case-insensitive ("0123456789" x4, a 27-char unit repeated with
    # a truncated second copy): high per-character entropy on paper,
    # trivially guessable in fact. At least 12 repeated positions are
    # required, so a random secret matching its own period at >=90%
    # of them is negligible-probability. n <= 512, so this is cheap.
    for period in range(1, n - 11):
        matches = sum(
            1 for i in range(period, n)
            if lowered[i] == lowered[i - period])
        if matches >= 0.9 * (n - period):
            return False
    entropy = -sum((c / n) * math.log2(c / n) for c in counts.values())
    return entropy >= 3.0


def configured_secret() -> str | None:
    secret = os.getenv("AI_SERVICE_SHARED_SECRET") or ""
    return secret if secret_strength_ok(secret) else None


def secret_matches(presented: str | None) -> bool:
    """Constant-time check. Hashing first keeps compare_digest inputs the
    same length regardless of what the caller sent; absurdly long
    presented values are refused without hashing them."""
    expected = configured_secret()
    if expected is None or not presented:
        return False
    if len(presented) > MAX_SECRET_LENGTH:
        return False
    return hmac.compare_digest(
        hashlib.sha256(presented.encode("utf-8")).digest(),
        hashlib.sha256(expected.encode("utf-8")).digest(),
    )


def docs_enabled() -> bool:
    if not _is_local_dev_environment():
        return False
    return (os.getenv("ENABLE_API_DOCS") or "").strip().lower() in {"1", "true", "yes"}


def allowed_frontend_origin() -> str | None:
    """Exact origin only. Wildcards, paths, userinfo and non-HTTPS
    (outside local dev) are rejected; no origin configured means no CORS
    at all, which is the correct posture for a server-to-server service.

    Parsed, never prefix-matched: ``http://localhost.evil.example`` and
    ``http://localhost@evil.example`` both start with the old
    ``http://localhost`` prefix and must not be treated as local."""
    origin = (os.getenv("FRONTEND_ORIGIN") or "").strip().rstrip("/")
    if not origin or "*" in origin or any(
            ch.isspace() or ord(ch) < 32 for ch in origin) or "\\" in origin:
        return None
    try:
        parsed = urlparse(origin)
        port = parsed.port  # raises on an invalid/out-of-range port
    except ValueError:
        return None
    if (parsed.username or parsed.password or parsed.query
            or parsed.fragment or parsed.path not in ("", "/")
            or not parsed.hostname):
        return None
    host = parsed.hostname.lower()
    if "_" in host:
        return None
    netloc = f"[{host}]" if ":" in host else host
    if port is not None:
        netloc = f"{netloc}:{port}"
    if parsed.scheme == "https":
        return f"https://{netloc}"
    if (parsed.scheme == "http" and _is_local_dev_environment()
            and host in {"localhost", "127.0.0.1", "::1"}):
        return f"http://{netloc}"
    return None


class _RateLimiter:
    """In-process sliding-window limiter with separate buckets.

    Unauthenticated, authenticated and health traffic have independent
    per-IP buckets (plus global caps), so an unauthenticated flood from
    a shared proxy egress address cannot lock out the legitimate
    secret-holding frontend, and health checks keep working while both
    are being flooded. The service runs a single worker (see
    Dockerfile), so in-process state is authoritative for this instance;
    a multi-instance deployment needs a shared limiter at the edge.

    Restart behaviour: windows are in-process and reset on restart.
    That is bounded, not silent: uvicorn is run without
    --limit-max-requests (an unauthenticated flood must not be able to
    force a worker restart and reset every window), the service is a
    single worker, and the provider-side spend cap in the rollout
    checklist is the restart-proof backstop. A platform restart/deploy
    resets at most one minute of rate windows and one hour of the
    in-process provider cap.

    Memory is hard-bounded: per-IP buckets live in LRU maps capped at
    RATE_LIMIT_MAX_BUCKETS (default 2000) each, expired buckets are
    pruned periodically and the least-recently-seen bucket is evicted
    when a cap is hit, so rotating source IPs cannot grow memory
    without bound."""

    WINDOW = 60.0
    _STAGES = {
        # stage -> (bucket map name, env var, default, legacy env var)
        "unauthenticated": ("_unauth", "RATE_LIMIT_UNAUTHENTICATED_PER_IP_PER_MINUTE",
                            DEFAULT_RATE_UNAUTHENTICATED_PER_IP, None),
        "authenticated": ("_auth", "RATE_LIMIT_AUTHENTICATED_PER_IP_PER_MINUTE",
                          DEFAULT_RATE_AUTHENTICATED_PER_IP,
                          "RATE_LIMIT_PER_IP_PER_MINUTE"),
        "health": ("_health", "RATE_LIMIT_HEALTH_PER_IP_PER_MINUTE", 600, None),
    }

    def __init__(self) -> None:
        self._unauth: "OrderedDict[str, deque]" = OrderedDict()
        self._auth: "OrderedDict[str, deque]" = OrderedDict()
        self._health: "OrderedDict[str, deque]" = OrderedDict()
        self._global: deque = deque()
        self._global_unauthenticated: deque = deque()
        self._global_health: deque = deque()
        self._lock = asyncio.Lock()
        self._checks_since_prune = 0

    @staticmethod
    def _max_buckets() -> int:
        return _env_int("RATE_LIMIT_MAX_BUCKETS", 2000, 100, 5000)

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
        if len(buckets) >= self._max_buckets():
            self._prune(buckets, now)
            while len(buckets) >= self._max_buckets():
                buckets.popitem(last=False)
        bucket = deque()
        buckets[client_ip] = bucket
        return bucket

    @staticmethod
    def _window_allows(bucket: deque, now: float, limit: int) -> bool:
        while bucket and bucket[0] <= now - _RateLimiter.WINDOW:
            bucket.popleft()
        if len(bucket) >= limit:
            return False
        bucket.append(now)
        return True

    async def check(self, client_ip: str, *, stage: str) -> bool:
        """Count one request against a stage bucket. Legacy stage="ip"
        maps to the unauthenticated bucket."""
        if stage == "ip":
            stage = "unauthenticated"
        now = time.monotonic()
        async with self._lock:
            self._checks_since_prune += 1
            if self._checks_since_prune >= 1000:
                self._checks_since_prune = 0
                for attr in ("_unauth", "_auth", "_health"):
                    self._prune(getattr(self, attr), now)
            if stage in self._STAGES:
                attr, env_name, default, legacy = self._STAGES[stage]
                limit = _env_int(env_name, default, 1, 10000)
                if legacy and not os.getenv(env_name) and os.getenv(legacy):
                    limit = _env_int(legacy, default, 1, 10000)
                bucket = self._bucket_for(getattr(self, attr), client_ip, now)
                if not self._window_allows(bucket, now, limit):
                    return False
                if stage == "unauthenticated":
                    # Global cap: a distributed failed-secret flood that
                    # stays under every per-IP limit is still bounded.
                    # It is a separate bucket from the authenticated
                    # global cap, so exhausting it cannot lock out the
                    # legitimate secret-holding frontend.
                    global_limit = _env_int(
                        "RATE_LIMIT_UNAUTHENTICATED_GLOBAL_PER_MINUTE",
                        DEFAULT_RATE_UNAUTHENTICATED_GLOBAL, 10, 10000)
                    return self._window_allows(
                        self._global_unauthenticated, now, global_limit)
                if stage == "health":
                    # Global health cap bounds a distributed flood that
                    # stays under every per-IP limit.
                    global_limit = _env_int(
                        "RATE_LIMIT_HEALTH_GLOBAL_PER_MINUTE", 3000, 10, 10000)
                    return self._window_allows(
                        self._global_health, now, global_limit)
                return True
            if stage == "global":
                global_limit = _env_int("RATE_LIMIT_GLOBAL_PER_MINUTE",
                                        DEFAULT_RATE_GLOBAL, 1, 10000)
                return self._window_allows(self._global, now, global_limit)
            return True

    def reset(self) -> None:
        self._unauth.clear()
        self._auth.clear()
        self._health.clear()
        self._global.clear()
        self._global_unauthenticated.clear()
        self._global_health.clear()
        self._checks_since_prune = 0

    def bucket_count_for_tests(self) -> int:
        return len(self._unauth) + len(self._auth) + len(self._health)


class _RateLimitedLogger:
    """Auth-failure/misconfiguration logging that cannot be turned into
    a log-flood: at most one line per interval per event, with the
    suppressed count. Never logs IPs, paths or presented secrets."""

    INTERVAL = 60.0

    def __init__(self) -> None:
        self._state: dict[str, list] = {}

    def log(self, event: str) -> None:
        now = time.monotonic()
        last, suppressed = self._state.get(event, [0.0, 0])
        if now - last >= self.INTERVAL:
            logger.warning("%s suppressed=%s", event, suppressed)
            self._state[event] = [now, 0]
        else:
            self._state[event] = [last, suppressed + 1]

    def reset(self) -> None:
        self._state.clear()


_rate_limiter = _RateLimiter()
_auth_logger = _RateLimitedLogger()
_semaphore: asyncio.Semaphore | None = None
_semaphore_limit: int | None = None
_background_tasks: set = set()


def _get_semaphore() -> asyncio.Semaphore:
    global _semaphore, _semaphore_limit
    limit = _env_int("MAX_CONCURRENT_REQUESTS", DEFAULT_MAX_CONCURRENT, 1, 2)
    if _semaphore is None or _semaphore_limit != limit:
        _semaphore = asyncio.Semaphore(limit)
        _semaphore_limit = limit
    return _semaphore


def reset_security_state_for_tests() -> None:
    global _semaphore, _semaphore_limit
    _rate_limiter.reset()
    _auth_logger.reset()
    _semaphore = None
    _semaphore_limit = None
    try:
        from app.services.provider import reset_global_provider_cap_for_tests

        reset_global_provider_cap_for_tests()
    except Exception:
        pass


def _trusted_proxy_hops() -> int:
    """How many appending proxies sit in front of this process.

    Safe default is 0: X-Forwarded-For is ignored entirely. Set
    TRUST_PROXY_HEADERS to the number of trusted appending proxies
    (e.g. "1" when the platform edge appends the real client IP) AND
    TRUSTED_PROXY_CIDRS to the peer ranges allowed to speak for clients,
    only after confirming the platform actually appends rather than
    forwards the caller-supplied header. Legacy "true"/"yes" means 1."""
    raw = (os.getenv("TRUST_PROXY_HEADERS") or "").strip().lower()
    if raw in {"true", "yes"}:
        return 1
    try:
        return max(0, min(int(raw), 10))
    except ValueError:
        return 0


def _trusted_proxy_networks():
    """Parsed TRUSTED_PROXY_CIDRS, or None when unset/empty/invalid.

    Empty means *no* peer is trusted: configuring hops without CIDRs
    must not silently trust whoever connects directly."""
    raw = (os.getenv("TRUSTED_PROXY_CIDRS") or "").strip()
    if not raw:
        return None
    networks = []
    for cidr in raw.split(","):
        cidr = cidr.strip()
        if not cidr:
            return None
        try:
            networks.append(ipaddress.ip_network(cidr, strict=False))
        except ValueError:
            return None  # one bad entry poisons the config: fail closed
    return networks or None


def proxy_config_valid() -> bool:
    """True when proxy trust is either off or fully configured."""
    return _trusted_proxy_hops() == 0 or _trusted_proxy_networks() is not None


def _peer_is_trusted_proxy(peer: str | None) -> bool:
    networks = _trusted_proxy_networks()
    if networks is None or not peer:
        return False
    try:
        peer_ip = ipaddress.ip_address(peer)
    except ValueError:
        return False
    for network in networks:
        try:
            if peer_ip in network:
                return True
        except TypeError:
            continue  # address-family mismatch
    return False


_MAX_XFF_BYTES = 8192
_MAX_XFF_ENTRIES = 32


def _client_ip(scope) -> str:
    client = scope.get("client")
    peer = client[0] if client else None
    hops = _trusted_proxy_hops()
    if hops and _peer_is_trusted_proxy(peer):
        # Multiple X-Forwarded-For headers are equivalent to one
        # comma-joined header, in order; combine all of them or an
        # attacker could hide entries in a second header.
        values = [value for name, value in scope.get("headers", [])
                  if name.lower() == b"x-forwarded-for"]
        if values and sum(len(v) for v in values) <= _MAX_XFF_BYTES:
            entries = [e.strip() for v in values
                       for e in v.decode("latin-1").split(",") if e.strip()]
            if _MAX_XFF_ENTRIES >= len(entries) >= hops:
                # Each trusted proxy appends the address it saw, so the
                # real client is `hops` entries from the right. Entries
                # further left are caller-supplied and spoofable. Every
                # entry in the trusted tail must be a bare IP; anything
                # else (ports, zone ids, junk) fails back to the peer.
                tail = entries[-hops:]
                parsed = []
                for entry in tail:
                    if "%" in entry:
                        parsed = None
                        break
                    try:
                        parsed.append(ipaddress.ip_address(entry))
                    except ValueError:
                        parsed = None
                        break
                if parsed:
                    candidate = parsed[0]
                    mapped = getattr(candidate, "ipv4_mapped", None)
                    return str(mapped or candidate)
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


def _header_values(scope, name: bytes) -> list:
    return [v for k, v in scope.get("headers", []) if k.lower() == name]


def _cors_headers(scope) -> list:
    """CORS response headers when the Origin exactly matches the one
    configured frontend origin; otherwise none. Handled here (not in a
    separate CORS middleware outside the security layer) so preflight
    requests are rate-limited like everything else."""
    origins = _header_values(scope, b"origin")
    allowed = allowed_frontend_origin()
    if allowed and len(origins) == 1 and origins[0].decode("latin-1") == allowed:
        return [
            (b"access-control-allow-origin", allowed.encode("latin-1")),
            (b"vary", b"Origin"),
        ]
    return []


class SecurityMiddleware:
    """Pure ASGI middleware: auth, rate limits, body cap/deadline,
    concurrency slot (acquired before the body is read and held until
    worker threads finish), and an overall deadline from request start."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        started_at = time.monotonic()
        path = scope.get("path", "")
        method = scope.get("method", "GET")
        client_ip = _client_ip(scope)
        cors = _cors_headers(scope)

        if path in HEALTH_PATHS and method in {"GET", "HEAD"}:
            if not await _rate_limiter.check(client_ip, stage="health"):
                await _send_json(send, 429, "Too many requests",
                                 [(b"retry-after", b"60")])
                return
            await self.app(scope, receive, send)
            return

        # CORS preflight: answered here, inside the unauthenticated
        # rate bucket, only for the one configured origin. A preflight
        # never authenticates the actual request that follows it.
        if method == "OPTIONS" and _header_values(scope, b"origin") \
                and _header_values(scope, b"access-control-request-method"):
            if not await _rate_limiter.check(client_ip, stage="unauthenticated"):
                await _send_json(send, 429, "Too many requests",
                                 [(b"retry-after", b"60")])
                return
            requested_method = _header_values(
                scope, b"access-control-request-method")[0].decode("latin-1")
            requested_headers = {
                h.strip().lower()
                for v in _header_values(scope, b"access-control-request-headers")
                for h in v.decode("latin-1").split(",") if h.strip()
            }
            if (not cors or requested_method not in {"GET", "HEAD", "POST"}
                    or not requested_headers <= {"content-type", SECRET_HEADER}):
                await _send_json(send, 403, "Forbidden")
                return
            headers = cors + [
                (b"access-control-allow-methods", b"GET, HEAD, POST, OPTIONS"),
                (b"access-control-allow-headers",
                 f"Content-Type, {SECRET_HEADER}".encode("latin-1")),
                (b"access-control-max-age", b"600"),
                (b"content-length", b"0"),
                (b"x-content-type-options", b"nosniff"),
                (b"cache-control", b"no-store"),
            ]
            await send({"type": "http.response.start", "status": 204,
                        "headers": headers})
            await send({"type": "http.response.body", "body": b""})
            return

        secret_values = _header_values(scope, SECRET_HEADER.encode("latin-1"))
        presented = (secret_values[0].decode("latin-1")
                     if len(secret_values) == 1 else None)
        secret = configured_secret()
        authenticated = bool(secret) and secret_matches(presented)
        dev_bypass = secret is None and _dev_bypass_allowed()

        if len(secret_values) > 1 or not (authenticated or dev_bypass):
            # Failed/absent/duplicate-secret traffic counts against the
            # unauthenticated bucket only; it cannot exhaust the
            # authenticated bucket the real frontend uses. The secret
            # check itself is one hash + constant-time compare, and a
            # correct secret is never locked out by an attacker's
            # failures from the same egress address.
            if not await _rate_limiter.check(client_ip, stage="unauthenticated"):
                await _send_json(send, 429, "Too many requests",
                                 [(b"retry-after", b"60")] + cors)
                return
            if secret is None and not dev_bypass:
                _auth_logger.log("ai_service_misconfigured")
                await _send_json(send, 503, "Service unavailable", cors)
            elif len(secret_values) > 1:
                _auth_logger.log("ai_service_auth_failure")
                await _send_json(send, 400, "Invalid request", cors)
            else:
                _auth_logger.log("ai_service_auth_failure")
                await _send_json(send, 401, "Unauthorized", cors)
            return

        if not await _rate_limiter.check(client_ip, stage="authenticated"):
            await _send_json(send, 429, "Too many requests",
                             [(b"retry-after", b"60")] + cors)
            return
        if not await _rate_limiter.check(client_ip, stage="global"):
            await _send_json(send, 429, "Too many requests",
                             [(b"retry-after", b"60")] + cors)
            return

        timeout = _env_int("REQUEST_TIMEOUT_SECONDS",
                           DEFAULT_REQUEST_TIMEOUT, 1, 900)
        overall_deadline = started_at + timeout

        # Cheap header validation before taking a heavy slot.
        cap = max_request_bytes()
        declared_lengths = {
            v.decode("latin-1").strip()
            for v in _header_values(scope, b"content-length")
        }
        if len(declared_lengths) > 1:
            await _send_json(send, 400, "Invalid request", cors)
            return
        declared = None
        if declared_lengths:
            try:
                declared = int(declared_lengths.pop())
            except ValueError:
                await _send_json(send, 400, "Invalid request", cors)
                return
            if declared < 0:
                await _send_json(send, 400, "Invalid request", cors)
                return
            if declared > cap:
                await _send_json(send, 413, "Request too large", cors)
                return

        # Acquire the heavy slot BEFORE reading the body: body buffering
        # is part of the heavy work, and slow uploads must count against
        # concurrency (bounded by the body deadline below) instead of
        # stacking unboundedly in front of the semaphore.
        semaphore = _get_semaphore()
        slot_wait = _env_int("SLOT_WAIT_TIMEOUT_SECONDS",
                             DEFAULT_SLOT_WAIT_TIMEOUT, 0, 60)
        wait_budget = min(float(slot_wait),
                          max(0.0, overall_deadline - time.monotonic()))
        try:
            if wait_budget <= 0:
                if semaphore.locked():
                    raise asyncio.TimeoutError()
                await semaphore.acquire()
            else:
                await asyncio.wait_for(semaphore.acquire(),
                                       timeout=wait_budget)
        except asyncio.TimeoutError:
            await _send_json(send, 429, "Too many requests",
                             [(b"retry-after", b"5")] + cors)
            return

        from app.services.provider import ProviderBudget, budget_scope
        from app.utils.concurrency import (
            install_registry,
            pending_futures,
            reset_registry,
        )

        # Provider deadline anchored at request start: queue wait and
        # body read consume the same budget as provider work, with a
        # small reserve to serialise the response.
        reserve = min(5.0, timeout * 0.1)
        budget = ProviderBudget(
            max_calls=_env_int("PROVIDER_MAX_CALLS_PER_REQUEST", 100, 1, 200),
            deadline_at=overall_deadline - reserve,
        )
        registry, registry_token = install_registry()
        slot_released = False

        def release_slot() -> None:
            """Release now, or defer until worker threads really finish
            so timed-out work stays inside the concurrency cap."""
            nonlocal slot_released
            if slot_released:
                return
            slot_released = True
            pending = pending_futures(registry)
            if not pending:
                semaphore.release()
                return

            async def reaper():
                try:
                    await asyncio.gather(
                        *[asyncio.wrap_future(f) for f in pending],
                        return_exceptions=True,
                    )
                finally:
                    semaphore.release()

            task = asyncio.create_task(reaper())
            _background_tasks.add(task)
            task.add_done_callback(_background_tasks.discard)

        try:
            # Body read with a hard deadline. The whole body is
            # pre-read (bounded by the cap) and replayed to the app, so
            # an oversized chunked body is rejected with 413 and the
            # app can never process a truncated prefix of it.
            body_timeout = _env_int("BODY_READ_TIMEOUT_SECONDS",
                                    DEFAULT_BODY_READ_TIMEOUT, 1, 300)
            body_deadline = min(started_at + body_timeout, overall_deadline)

            async def read_body():
                chunks: list[bytes] = []
                received = 0
                while True:
                    message = await receive()
                    if message.get("type") == "http.disconnect":
                        return None
                    if message.get("type") != "http.request":
                        continue
                    chunk = message.get("body", b"")
                    received += len(chunk)
                    if received > cap or (declared is not None
                                           and received > declared):
                        return "too_large"
                    if chunk:
                        chunks.append(chunk)
                    if not message.get("more_body", False):
                        return b"".join(chunks)

            try:
                body = await asyncio.wait_for(
                    read_body(),
                    timeout=max(0.0, body_deadline - time.monotonic()),
                )
            except asyncio.TimeoutError:
                budget.cancel()
                await _send_json(send, 408, "Request body timed out", cors)
                return
            if body is None:
                budget.cancel()
                return  # client disconnected mid-body
            if body == "too_large":
                await _send_json(send, 413, "Request too large", cors)
                return

            replayed = False

            async def replay_receive():
                nonlocal replayed
                if not replayed:
                    replayed = True
                    return {"type": "http.request", "body": body,
                            "more_body": False}
                return {"type": "http.disconnect"}

            response_started = False

            async def tracking_send(message):
                nonlocal response_started
                if message.get("type") == "http.response.start":
                    response_started = True
                    hdrs = list(message.get("headers", []))
                    hdrs.append((b"x-content-type-options", b"nosniff"))
                    hdrs.append((b"cache-control", b"no-store"))
                    hdrs.extend(cors)
                    message = {**message, "headers": hdrs}
                await send(message)

            try:
                with budget_scope(budget):
                    await asyncio.wait_for(
                        self.app(scope, replay_receive, tracking_send),
                        timeout=max(0.0, overall_deadline - time.monotonic()),
                    )
            except asyncio.TimeoutError:
                # Cooperative cancellation: worker threads cannot be
                # killed, but no new provider call/render may start,
                # and the slot is held until they finish (release_slot).
                budget.cancel()
                logger.warning("ai_service_request_timeout path=%s",
                               safe_path_label(path))
                if not response_started:
                    await _send_json(send, 504, "Request timed out", cors)
        except asyncio.CancelledError:
            budget.cancel()
            raise
        finally:
            reset_registry(registry_token)
            release_slot()
