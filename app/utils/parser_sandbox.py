"""Run untrusted-document parsers in a bounded subprocess.

pypdf and Pillow parse attacker-controlled bytes; a parser bug or a
decompression bomb should cost one subprocess with CPU/memory/file
rlimits and a hard timeout, not the service process holding the shared
secret and provider key. The child environment is built from an
allowlist, so no secret is present in the parser process at all.

``PARSER_SUBPROCESS=0`` disables isolation for local debugging only and
is ignored in production.
"""
from __future__ import annotations

import json
import logging
import os
import select
import signal
import subprocess
import sys
import time
from pathlib import Path

logger = logging.getLogger("theograder.ai_service")

_REPO_ROOT = Path(__file__).resolve().parents[2]
_MAX_PARSER_OUTPUT = 40 * 1024 * 1024
# Per-operation output caps: most replies are tiny, and a 40MB allowance
# for every parser call multiplies peak memory under concurrency. Only
# image re-encode replies (base64) need the large cap.
_OP_OUTPUT_CAPS = {
    "pdf_page_count": 64 * 1024,
    "pdf_geometry": 64 * 1024,
    "pdf_text": 4 * 1024 * 1024,
    "validate_image": 64 * 1024,
    "sanitize_image": 24 * 1024 * 1024,
    "png_to_jpeg": 18 * 1024 * 1024,
}


def ensure_parent_non_dumpable() -> bool:
    """Mark this (parent) process non-dumpable via prctl(PR_SET_DUMPABLE, 0).

    Parser/render children run as the same UID (see README residual), so
    without this a compromised parser could ptrace the parent or read
    /proc/<parent>/mem and /proc/<parent>/environ and recover the shared
    secret and provider key. Non-dumpable makes the kernel refuse that
    for same-UID processes. It does not stop same-UID signalling or
    network access; true isolation needs a separate UID/container.
    Returns True when dumpable is now 0 (or the platform has no prctl
    and there is nothing to set)."""
    try:
        import ctypes

        libc = ctypes.CDLL(None, use_errno=True)
        PR_SET_DUMPABLE = 4
        PR_GET_DUMPABLE = 3
        if libc.prctl(PR_SET_DUMPABLE, 0, 0, 0, 0) != 0:
            return False
        return libc.prctl(PR_GET_DUMPABLE, 0, 0, 0, 0) == 0
    except Exception:
        return False


class ParserError(ValueError):
    """Caller supplied a file we will not process. Message is safe.

    ``retryable`` distinguishes a parser timeout/resource failure
    (503: try again) from a genuinely unreadable upload (400)."""

    def __init__(self, message: str, *, retryable: bool = False):
        super().__init__(message)
        self.retryable = retryable


# Only these fixed worker messages may reach a caller. Anything else
# from the worker (buggy/compromised parser echoing document text) is
# replaced with the generic message.
_SAFE_PARSER_MESSAGES = {
    "Could not read the PDF file.",
    "Could not read the image file.",
    "Could not read the file.",
    "Encrypted PDFs are not supported.",
    "PDF page size is too large.",
    "PDF page image is too large.",
    "Image dimensions are too large.",
    "Image has too many pixels.",
    "Animated images are not supported.",
    "invalid",
}


def _safe_parser_message(message) -> str:
    if isinstance(message, str):
        if message in _SAFE_PARSER_MESSAGES:
            return message
        import re

        if re.fullmatch(r"PDF has too many pages \(maximum \d{1,3}\)\.",
                        message):
            return message
    return "Could not read the file."


def _env_int(name: str, default: int, minimum: int, maximum: int) -> int:
    try:
        return max(minimum, min(int(os.getenv(name, "")), maximum))
    except ValueError:
        return default


# Fixed PATH, never inherited: the render worker execs pdftoppm by
# name, so an inherited PATH with a writable directory first would let
# a planted binary run as the renderer. Only the extra keys below may
# be added by callers; nothing can override PATH/PYTHONPATH or smuggle
# loader/proxy/CA variables (LD_PRELOAD, HTTP_PROXY, SSL_CERT_FILE...)
# into a child that parses untrusted documents.
_CHILD_PATH = "/usr/local/bin:/usr/bin:/bin"
_CHILD_EXTRA_KEYS = {
    "PARSER_CPU_SECONDS", "PARSER_MEMORY_MB",
    "RENDER_CPU_SECONDS", "RENDER_MEMORY_MB",
}


def _child_env(extra: dict | None = None) -> dict:
    env = {
        "PATH": _CHILD_PATH,
        "PYTHONPATH": str(_REPO_ROOT),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
        "PYTHONSAFEPATH": "1",
        "LANG": "C.UTF-8",
        "HOME": "/tmp",
        "TMPDIR": "/tmp",
    }
    if extra:
        for key, value in extra.items():
            if key in _CHILD_EXTRA_KEYS:
                env[key] = value
    return env


def _terminate_and_reap(proc) -> None:
    """Kill the child's whole process group and reap it.

    Killing without wait() leaves a zombie per timed-out/oversized
    parse; killing only the direct child leaves grandchildren (a
    compromised parser that forked before RLIMIT_NPROC, or a renderer
    helper) running outside every cap. The child is started in its own
    session, so its process group is exactly its tree."""
    try:
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError, OSError):
                try:
                    proc.kill()
                except Exception:
                    pass
    except Exception:
        pass
    try:
        proc.wait(timeout=5)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass
        try:
            proc.wait(timeout=5)
        except Exception:
            pass
    for stream in (proc.stdin, proc.stdout):
        try:
            if stream is not None:
                stream.close()
        except Exception:
            pass


def run_capped(argv: list, payload: bytes, *, timeout: float,
               max_output: int, env: dict) -> bytes:
    """Run a subprocess feeding ``payload`` on stdin, capturing stdout
    with a hard byte cap and deadline. Kills (and reaps) the whole
    process group on either; no zombie is left on any path."""
    ensure_parent_non_dumpable()
    proc = subprocess.Popen(
        argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL, env=env, cwd=str(_REPO_ROOT),
        start_new_session=True, close_fds=True, umask=0o077,
    )
    deadline = time.monotonic() + max(0.1, timeout)
    out = bytearray()
    feeder = None
    try:
        # Payloads are bounded by the upload cap (<=64MB); write from a
        # helper thread so a child filling stdout cannot deadlock us.
        import threading

        def feed():
            try:
                proc.stdin.write(payload)
                proc.stdin.close()
            except (BrokenPipeError, OSError, ValueError):
                pass

        feeder = threading.Thread(target=feed, daemon=True)
        feeder.start()
        fd = proc.stdout.fileno()
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise ParserError("Could not read the file.",
                                  retryable=True)
            ready, _, _ = select.select([fd], [], [], min(remaining, 1.0))
            if ready:
                chunk = os.read(fd, 65536)
                if not chunk:
                    break
                out.extend(chunk)
                if len(out) > max_output:
                    raise ParserError("Could not read the file.")
            elif proc.poll() is not None:
                break
        try:
            proc.wait(timeout=max(0.1, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            # Deadline expiry is a resource failure, not a bad upload.
            raise ParserError("Could not read the file.",
                              retryable=True) from None
    except ParserError:
        _terminate_and_reap(proc)
        raise
    except Exception:
        # Spawn/IO failure on our side: retryable, never blamed on
        # the caller's file as a 400.
        _terminate_and_reap(proc)
        raise ParserError("Could not read the file.",
                          retryable=True) from None
    finally:
        if feeder is not None:
            feeder.join(timeout=1)
        for stream in (proc.stdin, proc.stdout):
            try:
                if stream is not None and not stream.closed:
                    stream.close()
            except Exception:
                pass
    if proc.returncode != 0:
        # Signal-killed (rlimit CPU/memory, crash) is a resource/
        # server failure the caller may retry; a clean non-zero exit
        # is the child refusing the input.
        raise ParserError("Could not read the file.",
                          retryable=proc.returncode < 0)
    return bytes(out)


def _sandbox_enabled() -> bool:
    if (os.getenv("PARSER_SUBPROCESS") or "").strip() == "0":
        from app.security import is_production

        return is_production()  # never disable isolation in production
    return True


def run_parser(operation: str, data: bytes, args: dict | None = None,
               timeout: float | None = None) -> dict:
    """Run one parser operation; returns its result dict or raises
    ParserError with a caller-safe message."""
    if timeout is None:
        timeout = float(_env_int("PARSER_TIMEOUT_SECONDS", 20, 2, 120))
    # The ambient provider/request budget deadline also bounds parsing.
    try:
        from app.services.provider import current_budget

        budget = current_budget()
        if budget is not None:
            budget.check_deadline()
            timeout = min(timeout, max(0.1, budget.remaining_seconds()))
    except ParserError:
        raise
    except Exception as exc:
        # Ambient budget deadline/cancellation: retryable, not a
        # verdict on the uploaded file.
        raise ParserError("Could not read the file.",
                          retryable=True) from None

    if not _sandbox_enabled():
        from app.utils import parser_worker

        try:
            return parser_worker._OPS[operation](data, args or {})
        except parser_worker.WorkerError as exc:
            raise ParserError(
                _safe_parser_message(str(exc)),
                retryable=bool(getattr(exc, "retryable", False)),
            ) from None
        except MemoryError:
            raise ParserError("Could not read the file.",
                              retryable=True) from None

    header = json.dumps({"op": operation, "args": args or {}}).encode()
    env = _child_env({
        "PARSER_CPU_SECONDS": str(int(timeout) + 5),
        # Hard ceiling 512MiB regardless of env: two concurrent parsers
        # (the concurrency cap) at a larger cap would break the joint
        # memory budget for a 1GiB instance (README "Instance sizing").
        "PARSER_MEMORY_MB": str(_env_int("PARSER_MEMORY_MB", 512, 256, 512)),
    })
    raw = run_capped(
        [sys.executable, "-m", "app.utils.parser_worker"],
        header + b"\n" + data,
        timeout=timeout,
        max_output=_OP_OUTPUT_CAPS.get(operation, _MAX_PARSER_OUTPUT),
        env=env,
    )
    try:
        reply = json.loads(raw.decode("utf-8"))
    except Exception:
        # Child produced no parseable reply (crash/bug): server-side
        # and retryable, not a 400 against the upload.
        raise ParserError("Could not read the file.",
                          retryable=True) from None
    if not isinstance(reply, dict):
        raise ParserError("Could not read the file.", retryable=True)
    if not reply.get("ok"):
        # The message is allowlisted; the retryable flag is honoured
        # only as a literal boolean from the child protocol.
        raise ParserError(
            _safe_parser_message(reply.get("error")),
            retryable=reply.get("retryable") is True)
    result = reply.get("result")
    if not isinstance(result, dict):
        raise ParserError("Could not read the file.", retryable=True)
    return result
