"""Bounded worker-thread execution with completion tracking.

Why not FastAPI ``run_in_threadpool``: when the security middleware times a
request out, cancelling the awaiting coroutine does not stop the worker
thread doing provider/parser work. If the concurrency slot were released
at that moment, timed-out work would keep running *outside* the
concurrency cap and an attacker could stack unbounded threads by
repeatedly timing out. Every heavy sync call therefore goes through
:func:`run_heavy_sync`, which registers its ``concurrent.futures.Future``
in a per-request registry installed by the middleware. On timeout or
client disconnect the middleware keeps holding the slot until every
registered future has actually finished (see app/security.py).

Context variables (the per-request provider budget) are propagated into
the worker thread explicitly via ``copy_context``.
"""
from __future__ import annotations

import asyncio
import concurrent.futures
import contextvars
import functools
import os
import threading

# Registry of in-flight worker futures for the current request. The
# middleware installs a fresh list per request; nested/background code
# without a registry simply is not tracked (library/test callers).
_registry: contextvars.ContextVar = contextvars.ContextVar(
    "theograder_worker_registry", default=None
)

_executor: concurrent.futures.ThreadPoolExecutor | None = None
_executor_lock = threading.Lock()


def _max_workers() -> int:
    # The middleware semaphore is the real concurrency gate; the pool
    # only needs enough threads for slot holders plus timed-out work
    # still finishing under a held slot. Bounded regardless of env.
    try:
        value = int(os.getenv("MAX_CONCURRENT_REQUESTS", "2"))
    except ValueError:
        value = 2
    # Slot holders (capped at 2, joint memory budget) plus timed-out
    # work still finishing under a held slot.
    return max(1, min(value, 2)) + 2


def _get_executor() -> concurrent.futures.ThreadPoolExecutor:
    global _executor
    with _executor_lock:
        if _executor is None:
            _executor = concurrent.futures.ThreadPoolExecutor(
                max_workers=_max_workers(),
                thread_name_prefix="theograder-worker",
            )
        return _executor


def install_registry() -> tuple[list, contextvars.Token]:
    registry: list = []
    token = _registry.set(registry)
    return registry, token


def reset_registry(token: contextvars.Token) -> None:
    _registry.reset(token)


def pending_futures(registry: list) -> list:
    return [f for f in registry if not f.done()]


async def run_heavy_sync(func, *args, **kwargs):
    """Run ``func`` in the bounded worker pool, tracked for the request.

    Cancellation of the awaiting coroutine does not abandon the future:
    it stays registered so the middleware can hold the concurrency slot
    until the thread really finishes."""
    loop = asyncio.get_running_loop()
    ctx = contextvars.copy_context()
    call = functools.partial(ctx.run, func, *args, **kwargs)
    future = _get_executor().submit(call)
    registry = _registry.get()
    if registry is not None:
        registry.append(future)
    # Shield so a timeout/cancel of the request does not cancel the
    # wrapper future (which would not stop the thread anyway and would
    # lose track of its completion).
    return await asyncio.shield(asyncio.wrap_future(future, loop=loop))
