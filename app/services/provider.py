"""Single lazy OpenAI client factory.

Clients are created on first use (never at import with a dummy key), with a
bounded timeout and no SDK-level retries: retry policy belongs to the
calling code, which can keep it small and observable. Provider errors are
converted to a generic ProviderUnavailable so raw provider messages, which
can echo request content, never reach clients or logs.
"""
from __future__ import annotations

import logging
import math
import os

logger = logging.getLogger("theograder.ai_service")


class ProviderUnavailable(RuntimeError):
    """Generic, client-safe provider failure."""


_client = None
_http_client = None


# The only provider endpoint this service may talk to. The OpenAI SDK
# reads OPENAI_BASE_URL (and OPENAI_ORG_ID / OPENAI_PROJECT_ID) from the
# environment when arguments are omitted, so a stray or hostile env value
# could silently redirect the API key plus student scripts/rubrics to
# another host or project (with different data-retention terms). The
# base URL is therefore pinned explicitly and any env override that is
# not exactly the allowlisted value fails closed.
ALLOWED_OPENAI_BASE_URL = "https://api.openai.com/v1"
_REJECTED_PROVIDER_ENV = (
    "OPENAI_ORG_ID", "OPENAI_PROJECT_ID", "OPENAI_ADMIN_KEY",
    "OPENAI_WEBHOOK_SECRET",
)


def _validated_base_url() -> str:
    raw = (os.getenv("OPENAI_BASE_URL") or "").strip().rstrip("/")
    if raw and raw != ALLOWED_OPENAI_BASE_URL:
        raise ProviderUnavailable("AI provider is not configured")
    for name in _REJECTED_PROVIDER_ENV:
        if (os.getenv(name) or "").strip():
            raise ProviderUnavailable("AI provider is not configured")
    return ALLOWED_OPENAI_BASE_URL


def _provider_http_client(timeout: float):
    """HTTP transport with environment trust disabled.

    Pinning the base URL is not enough on its own: the SDK's default
    httpx client reads proxy variables (HTTP_PROXY/HTTPS_PROXY/
    ALL_PROXY/NO_PROXY) and CA overrides (SSL_CERT_FILE/SSL_CERT_DIR)
    from the environment, so a stray or hostile env value could route
    the API key and student data through a proxy with a custom CA
    despite the pinned host. trust_env=False ignores all of it,
    verify=True keeps certificate checking on, redirects are not
    followed to another host, and connections are bounded to the
    service concurrency. A deployment that genuinely needs a proxy
    must change this in code, deliberately, not via env."""
    import httpx2

    return httpx2.Client(
        trust_env=False,
        verify=True,
        follow_redirects=False,
        timeout=httpx2.Timeout(timeout, connect=min(10.0, timeout)),
        limits=httpx2.Limits(max_connections=4,
                             max_keepalive_connections=2,
                             keepalive_expiry=30.0),
    )


def get_openai_client():
    global _client, _http_client
    if _client is not None:
        return _client
    api_key = (os.getenv("OPENAI_API_KEY") or "").strip()
    if not api_key:
        raise ProviderUnavailable("AI provider is not configured")
    base_url = _validated_base_url()
    try:
        from openai import OpenAI

        timeout = float(os.getenv("OPENAI_TIMEOUT_SECONDS", "60"))
        if not math.isfinite(timeout):
            timeout = 60.0
        timeout = max(5.0, min(timeout, 300.0))
        _http_client = _provider_http_client(timeout)
        _client = OpenAI(api_key=api_key, base_url=base_url,
                         timeout=timeout, max_retries=0,
                         http_client=_http_client)
    except ProviderUnavailable:
        raise
    except Exception as exc:  # never log the key or provider payload
        logger.warning("provider_client_init_failed type=%s", type(exc).__name__)
        raise ProviderUnavailable("AI provider unavailable") from None
    return _client


def reset_provider_client_for_tests() -> None:
    global _client, _http_client
    _client = None
    if _http_client is not None:
        try:
            _http_client.close()
        except Exception:
            pass
        _http_client = None


def is_stop_finish_reason(choice) -> bool:
    """True only for a clean provider completion.

    Any other finish_reason (``length``, ``content_filter``,
    ``tool_calls``, ``function_call``, a missing/None value, or a
    future provider value) means the content may be partial, refused
    or not the answer at all, so callers must treat it as
    truncated/failed and never silently accept the partial output."""
    return getattr(choice, "finish_reason", None) == "stop"


def log_provider_error(event: str, exc: Exception) -> None:
    """Log only the event and exception class. Exception strings from the
    provider can contain student/rubric/model text and must not be logged."""
    status = getattr(exc, "status_code", None)
    if not isinstance(status, int) or isinstance(status, bool):
        status = None
    logger.warning("%s type=%s status=%s", event, type(exc).__name__, status)


# ---------------------------------------------------------------------------
# Provider spend budget: calls, estimated cost, deadline, global cap
# ---------------------------------------------------------------------------
# One inbound request must not amplify into unbounded OpenAI spend through
# retries or many pages, and call count alone is not spend: one vision call
# with 4096 output tokens costs far more than one small embedding batch.
# Every provider call site therefore reserves *estimated cost units*
# (roughly input tokens + the output-token cap it sets) before calling.
# The security middleware installs a per-request budget whose deadline is
# anchored at request start (body read and queue wait included), and a
# process-wide rolling cap bounds total spend per hour across requests,
# so rotating callers cannot drain the provider account either. The
# global cap is in-process (single worker, see Dockerfile) and resets
# on restart: bounded by running uvicorn without --limit-max-requests
# (no attacker-forced restart) and by the provider-side spend limit,
# which a multi-instance deployment needs in any case.
import contextvars
import threading
import time as _time
from collections import deque
from contextlib import contextmanager

# Defaults sized for the legitimate worst case, with headroom, far below
# unbounded. Legitimate maximum: 30-page OCR with retries (40 calls x
# ~41,181 units = 1,647,240; see estimate_image_cost -- a high-detail
# gpt-4o-mini page is ~36,835 image tokens, not the ~2,000 previously
# reserved, so the unit defaults below were rescaled ~3.3x when the
# estimate was corrected; the dollar bound is unchanged) +
# segmentation fallback (200k chars/4 + 8192 = 58,192) + embeddings
# for a maximum rubric (50 answers truncated to 6000 chars = 75,000;
# rubric JSON capped at 500k chars = 125,000) is ~1.91M units and
# 40 + 1 + 50 = 91 calls (one combined answer+points embedding batch
# per question).
DEFAULT_MAX_CALLS_PER_REQUEST = 100
DEFAULT_MAX_COST_UNITS_PER_REQUEST = 2_000_000
DEFAULT_GLOBAL_COST_UNITS_PER_HOUR = 13_000_000
DEFAULT_GLOBAL_CALLS_PER_HOUR = 4_000
_GLOBAL_WINDOW_SECONDS = 3600.0


def _env_int(name: str, default: int, minimum: int, maximum: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw)
    except ValueError:
        return default
    return max(minimum, min(value, maximum))


def estimate_text_cost(*texts: str, output_token_cap: int = 0) -> int:
    """Conservative token estimate plus the output cap the caller sets
    on the provider call. Never zero for a real call.

    ASCII is ~4 chars/token, but non-ASCII text tokenises far denser
    (CJK/emoji/Arabic are roughly a token per character or more), so
    chars//4 alone let Unicode input under-reserve its real spend by
    ~4x. Each non-ASCII character therefore counts as a full unit.
    Counting via an ASCII encode keeps this C-speed on 200k chars and
    treats lone surrogates from JSON as non-ASCII instead of raising."""
    units = 0
    for text in texts:
        text = text or ""
        ascii_chars = len(text.encode("ascii", "ignore"))
        non_ascii_chars = len(text) - ascii_chars
        # Ceil per text: floor division let a batch of many short
        # inputs (100 embedding texts of 3 chars) reserve ~1 unit.
        if text:
            units += max(1, (ascii_chars + 3) // 4) + non_ascii_chars
    return max(1, units + max(0, int(output_token_cap)))


# gpt-4o-mini high-detail image tokens (provider-documented tile
# scheme): 2,833 base + 5,667 per 512px tile after fitting the image
# in 2048x2048 and scaling the shortest side to 768px. A normal exam
# page (A4 aspect) lands on 6 tiles = 36,835 tokens. The previous
# flat 2,000 allowance under-reserved a vision call ~18x, so the
# cost cap bound far less spend than its arithmetic claimed.
_IMAGE_BASE_TOKENS = 2_833
_IMAGE_TILE_TOKENS = 5_667
_IMAGE_WORST_CASE_TILES = 6


def estimate_image_cost(image_bytes_len: int = 0,
                        output_token_cap: int = 4096) -> int:
    """Vision call estimate: high-detail image tokens for a bounded
    page render plus the output cap. Deliberately not proportional
    to file bytes, which a caller could inflate or deflate
    independently of provider billing; page geometry/aspect is
    bounded upstream (render pixel cap), so the worst-case tile
    count for a normal page is the honest reserve.

    Known remaining low (round-8, documented not fixed): an
    extreme-aspect image (very wide/short or tall/narrow, within the
    upstream dimension/pixel caps) tiles into more than 6 tiles
    under the provider scheme, so this flat reserve under-counts
    that call. Call sites do not currently receive image dimensions
    (sanitise/render return bytes only), so a dimension-aware
    reserve needs that plumbing; until then the per-request/global
    caps and the provider-side spend limit are the backstop, and
    normal exam-page aspects are reserved honestly."""
    return (_IMAGE_BASE_TOKENS
            + _IMAGE_WORST_CASE_TILES * _IMAGE_TILE_TOKENS
            + max(0, int(output_token_cap)))


class _GlobalProviderCap:
    """Rolling one-hour process-wide cap on provider calls and cost."""

    def __init__(self) -> None:
        self._events: deque = deque()  # (monotonic_ts, calls, cost_units)
        self._calls = 0
        self._cost = 0
        self._lock = threading.Lock()

    def _prune(self, now: float) -> None:
        cutoff = now - _GLOBAL_WINDOW_SECONDS
        while self._events and self._events[0][0] <= cutoff:
            _, calls, cost = self._events.popleft()
            self._calls -= calls
            self._cost -= cost

    def reserve(self, calls: int, cost_units: int) -> None:
        now = _time.monotonic()
        max_cost = _env_int("PROVIDER_GLOBAL_COST_UNITS_PER_HOUR",
                            DEFAULT_GLOBAL_COST_UNITS_PER_HOUR,
                            1_000, 40_000_000)
        max_calls = _env_int("PROVIDER_GLOBAL_CALLS_PER_HOUR",
                             DEFAULT_GLOBAL_CALLS_PER_HOUR, 1, 20_000)
        with self._lock:
            self._prune(now)
            if (self._cost + cost_units > max_cost
                    or self._calls + calls > max_calls):
                raise ProviderUnavailable(
                    "AI provider global budget exceeded")
            self._events.append((now, calls, cost_units))
            self._calls += calls
            self._cost += cost_units

    def reset(self) -> None:
        with self._lock:
            self._events.clear()
            self._calls = 0
            self._cost = 0


_global_cap = _GlobalProviderCap()


def reset_global_provider_cap_for_tests() -> None:
    _global_cap.reset()


class ProviderBudget:
    """Thread-safe per-request cap: calls, estimated cost, deadline.

    ``deadline_at`` (monotonic) anchors the deadline at request start so
    slow body reads and queue waits consume the same budget as provider
    work. ``cancel()`` is cooperative cancellation for worker threads
    that cannot be killed: after it, no new provider call or render may
    start under this budget."""

    def __init__(self, max_calls: int = DEFAULT_MAX_CALLS_PER_REQUEST, deadline_seconds: float = 175.0,
                 max_cost_units: int | None = None,
                 deadline_at: float | None = None):
        self.max_calls = max(1, int(max_calls))
        if deadline_at is not None:
            self.deadline = float(deadline_at)
        else:
            self.deadline = (_time.monotonic()
                             + max(0.001, float(deadline_seconds)))
        if max_cost_units is None:
            max_cost_units = _env_int(
                "PROVIDER_MAX_COST_UNITS_PER_REQUEST",
                DEFAULT_MAX_COST_UNITS_PER_REQUEST, 1_000, 4_000_000)
        self.max_cost_units = max(1, int(max_cost_units))
        self._used = 0
        self._cost_used = 0
        self._cancelled = threading.Event()
        self._lock = threading.Lock()

    @property
    def used(self) -> int:
        with self._lock:
            return self._used

    @property
    def cost_used(self) -> int:
        with self._lock:
            return self._cost_used

    @property
    def cancelled(self) -> bool:
        return self._cancelled.is_set()

    def cancel(self) -> None:
        self._cancelled.set()

    def remaining_seconds(self) -> float:
        return self.deadline - _time.monotonic()

    def check_deadline(self) -> None:
        if self._cancelled.is_set():
            raise ProviderUnavailable("AI provider request cancelled")
        if self.remaining_seconds() <= 0:
            raise ProviderUnavailable("AI provider deadline exceeded")

    def consume(self, calls: int = 1, cost_units: int = 1) -> float:
        """Reserve provider work before it starts. Returns seconds
        remaining for use as the per-call provider timeout. Raises
        ProviderUnavailable when any cap or the deadline is exhausted,
        before any spend."""
        calls = max(1, int(calls))
        cost_units = max(1, int(cost_units))
        with self._lock:
            if self._cancelled.is_set():
                raise ProviderUnavailable("AI provider request cancelled")
            remaining = self.remaining_seconds()
            if remaining <= 0:
                raise ProviderUnavailable("AI provider deadline exceeded")
            if self._used + calls > self.max_calls:
                raise ProviderUnavailable("AI provider call budget exceeded")
            if self._cost_used + cost_units > self.max_cost_units:
                raise ProviderUnavailable("AI provider cost budget exceeded")
            # Global cap last-but-before-commit: if it refuses, this
            # request's budget is not charged for work that never ran.
            _global_cap.reserve(calls, cost_units)
            self._used += calls
            self._cost_used += cost_units
            return remaining


_current_budget: contextvars.ContextVar = contextvars.ContextVar(
    "theograder_provider_budget", default=None
)


def current_budget() -> "ProviderBudget | None":
    return _current_budget.get()


@contextmanager
def budget_scope(budget: ProviderBudget):
    token = _current_budget.set(budget)
    try:
        yield budget
    finally:
        _current_budget.reset(token)


def ensure_budget(max_calls: int = DEFAULT_MAX_CALLS_PER_REQUEST, deadline_seconds: float = 175.0):
    """Return (budget, created). Pipelines called outside the middleware
    (tests, scripts) still get a bounded budget instead of none."""
    existing = current_budget()
    if existing is not None:
        return existing, False
    return ProviderBudget(max_calls=max_calls,
                          deadline_seconds=deadline_seconds), True


def consume_provider_call(calls: int = 1,
                          cost_units: int = 1) -> float | None:
    """Consume from the ambient budget if one is installed. Returns the
    remaining seconds (for per-call timeout), or None when no budget is
    installed and the caller's own bounds apply. Callers must pass a
    cost estimate; the default of 1 exists only for legacy call sites
    and is not a spend bound by itself."""
    budget = current_budget()
    if budget is None:
        return None
    return budget.consume(calls, cost_units=cost_units)
