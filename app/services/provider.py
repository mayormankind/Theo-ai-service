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
