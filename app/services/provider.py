"""Single lazy OpenAI client factory.

Clients are created on first use (never at import with a dummy key), with a
bounded timeout and no SDK-level retries: retry policy belongs to the
calling code, which can keep it small and observable. Provider errors are
converted to a generic ProviderUnavailable so raw provider messages, which
can echo request content, never reach clients or logs.
"""
from __future__ import annotations

import logging
import os

logger = logging.getLogger("theograder.ai_service")


class ProviderUnavailable(RuntimeError):
    """Generic, client-safe provider failure."""


_client = None


def get_openai_client():
    global _client
    if _client is not None:
        return _client
    api_key = (os.getenv("OPENAI_API_KEY") or "").strip()
    if not api_key:
        raise ProviderUnavailable("AI provider is not configured")
    try:
        from openai import OpenAI

        timeout = float(os.getenv("OPENAI_TIMEOUT_SECONDS", "60"))
        timeout = max(5.0, min(timeout, 300.0))
        _client = OpenAI(api_key=api_key, timeout=timeout, max_retries=0)
    except ProviderUnavailable:
        raise
    except Exception as exc:  # never log the key or provider payload
        logger.warning("provider_client_init_failed type=%s", type(exc).__name__)
        raise ProviderUnavailable("AI provider unavailable") from None
    return _client


def reset_provider_client_for_tests() -> None:
    global _client
    _client = None


def log_provider_error(event: str, exc: Exception) -> None:
    """Log only the event and exception class. Exception strings from the
    provider can contain student/rubric/model text and must not be logged."""
    status = getattr(exc, "status_code", None)
    logger.warning("%s type=%s status=%s", event, type(exc).__name__, status)


# ---------------------------------------------------------------------------
# Per-request provider call budget
# ---------------------------------------------------------------------------
# One inbound request must not be able to amplify into unbounded OpenAI
# spend through retries or many pages. The security middleware installs a
# budget (max provider calls + deadline) for every request; every provider
# call site consumes from it before calling. Direct/library callers without
# a budget installed get a conservative default budget per top-level
# pipeline via ensure_budget().
import contextvars
import threading
import time as _time
from contextlib import contextmanager


class ProviderBudget:
    """Thread-safe cap on provider calls and wall-clock deadline."""

    def __init__(self, max_calls: int = 80, deadline_seconds: float = 175.0):
        self.max_calls = max(1, int(max_calls))
        self.deadline = _time.monotonic() + max(0.001, float(deadline_seconds))
        self._used = 0
        self._lock = threading.Lock()

    @property
    def used(self) -> int:
        with self._lock:
            return self._used

    def remaining_seconds(self) -> float:
        return self.deadline - _time.monotonic()

    def check_deadline(self) -> None:
        if self.remaining_seconds() <= 0:
            raise ProviderUnavailable("AI provider deadline exceeded")

    def consume(self, calls: int = 1) -> float:
        """Reserve `calls` provider calls. Returns seconds remaining for
        use as the per-call provider timeout. Raises ProviderUnavailable
        when the call cap or deadline is exhausted, before any spend."""
        with self._lock:
            if self._used + calls > self.max_calls:
                raise ProviderUnavailable("AI provider call budget exceeded")
            remaining = self.remaining_seconds()
            if remaining <= 0:
                raise ProviderUnavailable("AI provider deadline exceeded")
            self._used += calls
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


def ensure_budget(max_calls: int = 80, deadline_seconds: float = 175.0):
    """Return (budget, created). Pipelines called outside the middleware
    (tests, scripts) still get a bounded budget instead of none."""
    existing = current_budget()
    if existing is not None:
        return existing, False
    return ProviderBudget(max_calls=max_calls,
                          deadline_seconds=deadline_seconds), True


def consume_provider_call(calls: int = 1) -> float | None:
    """Consume from the ambient budget if one is installed. Returns the
    remaining seconds (for per-call timeout), or None when no budget is
    installed and the caller's own bounds apply."""
    budget = current_budget()
    if budget is None:
        return None
    return budget.consume(calls)
