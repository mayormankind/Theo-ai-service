# src/ai-service/app/services/embeddings.py
"""Embeddings with a bounded, hashed, in-memory-only cache.

The previous cache persisted raw student/rubric text as JSON keys on disk
(embedding_cache.json). That is gone: cache keys are SHA-256 hashes of the
model name plus text, entries expire after a TTL, the cache is size-bounded
with LRU eviction, and nothing is written to disk.
"""
from __future__ import annotations

import hashlib
import secrets as _secrets
import logging
import math
import os
import threading
import time
from collections import OrderedDict
from typing import List

import numpy as np

from app.services.provider import (
    ProviderUnavailable,
    consume_provider_call,
    estimate_text_cost,
    get_openai_client,
    log_provider_error,
)

logger = logging.getLogger("theograder.ai_service")

EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_DIMENSIONS = 1536
# Cap input length to stay safely under the provider per-input limit.
# Truncation at this cap is explicit, never silent: get_embeddings_batch
# logs it and callers (grading/similarity) surface it as needs-review /
# a truncated_inputs count, because only the prefix was scored.
MAX_EMBEDDING_CHARS = 6000
_MAX_EMBEDDING_CHARS = MAX_EMBEDDING_CHARS
_MAX_BATCH = 100


class EmbeddingError(Exception):
    """Embedding provider failure.

    Callers MUST treat this as "not gradeable" and flag the script for
    re-grading. It must never be swallowed into a zero-vector, because a
    zero-vector yields cosine similarity 0.0 and would silently score a
    student 0 for an infrastructure blip rather than a wrong answer.
    The message is generic by design.
    """


def _cache_max_entries() -> int:
    # Each entry is a Python list of 1536 floats (~50KB with float
    # objects, not the 12KB a packed array would take); the hard ceiling
    # is the default so env cannot grow peak memory past ~25MB here.
    try:
        return max(0, min(int(os.getenv("EMBEDDING_CACHE_MAX_ENTRIES", "512")), 512))
    except ValueError:
        return 512


def _cache_ttl_seconds() -> float:
    try:
        value = float(os.getenv("EMBEDDING_CACHE_TTL_SECONDS", "3600"))
        if not math.isfinite(value):
            return 3600.0
        return max(0.0, min(value, 86400.0))
    except ValueError:
        return 3600.0


# Per-process random key: cache keys are keyed hashes, so they cannot be
# dictionary-attacked offline to recover student/rubric text, and they
# are useless outside this process.
_CACHE_KEY = _secrets.token_bytes(32)


def cache_key(text: str) -> str:
    """Keyed-hash key: raw student/rubric text is never stored."""
    return hashlib.blake2b(
        (EMBEDDING_MODEL + "\x00" + str(EMBEDDING_DIMENSIONS) + "\x00"
         + text).encode("utf-8"),
        key=_CACHE_KEY, digest_size=32,
    ).hexdigest()


class _EmbeddingCache:
    def __init__(self) -> None:
        self._entries: "OrderedDict[str, tuple[float, List[float]]]" = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: str) -> List[float] | None:
        now = time.monotonic()
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return None
            stored_at, vector = entry
            if (len(vector) != EMBEDDING_DIMENSIONS
                    or not all(isinstance(v, float) and math.isfinite(v)
                               for v in vector)):
                # Poisoned/corrupt entry: evict, never serve.
                del self._entries[key]
                return None
            if now - stored_at > _cache_ttl_seconds():
                del self._entries[key]
                return None
            self._entries.move_to_end(key)
            return list(vector)

    def put(self, key: str, vector: List[float]) -> None:
        if (len(vector) != EMBEDDING_DIMENSIONS
                or not all(isinstance(v, float) and math.isfinite(v)
                           for v in vector)):
            return
        limit = _cache_max_entries()
        if limit == 0:
            return
        with self._lock:
            self._entries[key] = (time.monotonic(), list(vector))
            self._entries.move_to_end(key)
            while len(self._entries) > limit:
                self._entries.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()

    def keys_for_tests(self) -> list[str]:
        with self._lock:
            return list(self._entries.keys())


_cache = _EmbeddingCache()


def get_embedding(text: str) -> List[float]:
    return get_embeddings_batch([text])[0]


def get_embeddings_batch(texts: List[str]) -> List[List[float]]:
    """Batch embeddings. Blank inputs map to zero-vectors; a provider
    failure raises EmbeddingError so grading aborts instead of scoring 0."""
    if not texts:
        return []
    if len(texts) > _MAX_BATCH:
        raise EmbeddingError("Embedding batch too large")
    truncated = sum(1 for t in texts if t and len(t) > MAX_EMBEDDING_CHARS)
    if truncated:
        logger.warning("embedding_input_truncated count=%s limit=%s",
                       truncated, MAX_EMBEDDING_CHARS)

    embeddings: list = [None] * len(texts)
    uncached_texts: list[str] = []
    uncached_keys: list[str] = []
    uncached_indices: list[int] = []

    for i, text in enumerate(texts):
        if not text or not text.strip():
            embeddings[i] = [0.0] * EMBEDDING_DIMENSIONS
            continue
        safe_text = text[:_MAX_EMBEDDING_CHARS]
        key = cache_key(safe_text)
        cached = _cache.get(key)
        if cached is not None:
            embeddings[i] = cached
        else:
            uncached_texts.append(safe_text)
            uncached_keys.append(key)
            uncached_indices.append(i)

    if uncached_texts:
        try:
            client = get_openai_client()
            remaining = consume_provider_call(
                cost_units=estimate_text_cost(*uncached_texts))
            kwargs = {}
            if remaining is not None:
                kwargs["timeout"] = max(1.0, min(remaining, 120.0))
            response = client.embeddings.create(
                model=EMBEDDING_MODEL, input=uncached_texts, **kwargs
            )
            model = getattr(response, "model", None)
            if isinstance(model, str) and model != EMBEDDING_MODEL:
                raise EmbeddingError("Embedding provider unavailable")
            if not isinstance(getattr(response, "data", None), list) \
                    or len(response.data) != len(uncached_texts):
                raise EmbeddingError("Embedding provider unavailable")
            # Validate indices and vectors before trusting any of them:
            # a malformed/short/non-finite vector must abort grading,
            # never silently score against a wrong-dimension space.
            seen_indices = set()
            for embedding_data in response.data:
                index = getattr(embedding_data, "index", None)
                if (not isinstance(index, int) or isinstance(index, bool)
                        or index < 0 or index >= len(uncached_texts)
                        or index in seen_indices):
                    raise EmbeddingError("Embedding provider unavailable")
                seen_indices.add(index)
                raw_vector = embedding_data.embedding
                if (not isinstance(raw_vector, list)
                        or len(raw_vector) != EMBEDDING_DIMENSIONS
                        or any(isinstance(v, bool)
                               or not isinstance(v, (int, float))
                               for v in raw_vector)):
                    raise EmbeddingError("Embedding provider unavailable")
                vector = [float(v) for v in raw_vector]
                if not all(math.isfinite(v) for v in vector):
                    raise EmbeddingError("Embedding provider unavailable")
                norm = math.sqrt(sum(v * v for v in vector))
                if not (0.01 < norm < 100.0):
                    raise EmbeddingError("Embedding provider unavailable")
                _cache.put(uncached_keys[index], vector)
                embeddings[uncached_indices[index]] = vector
        except EmbeddingError:
            raise
        except ProviderUnavailable:
            raise EmbeddingError("Embedding provider unavailable") from None
        except Exception as exc:
            log_provider_error("embedding_provider_error", exc)
            raise EmbeddingError("Embedding provider unavailable") from None

    return embeddings


def cosine_similarity(a: List[float], b: List[float]) -> float:
    if (not a or not b or len(a) != EMBEDDING_DIMENSIONS
            or len(b) != EMBEDDING_DIMENSIONS):
        return 0.0
    if not all(math.isfinite(v) for v in a) or not all(
            math.isfinite(v) for v in b):
        return 0.0
    a_array = np.array(a, dtype=float)
    b_array = np.array(b, dtype=float)
    a_norm = np.linalg.norm(a_array)
    b_norm = np.linalg.norm(b_array)
    if a_norm == 0 or b_norm == 0:
        return 0.0
    return float(np.dot(a_array, b_array) / (a_norm * b_norm))
