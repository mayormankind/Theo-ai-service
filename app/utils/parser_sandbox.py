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
import subprocess
import sys
import time
from pathlib import Path

logger = logging.getLogger("theograder.ai_service")

_REPO_ROOT = Path(__file__).resolve().parents[2]
_MAX_PARSER_OUTPUT = 40 * 1024 * 1024


class ParserError(ValueError):
    """Caller supplied a file we will not process. Message is safe."""


def _env_int(name: str, default: int, minimum: int, maximum: int) -> int:
    try:
        return max(minimum, min(int(os.getenv(name, "")), maximum))
    except ValueError:
        return default


def _child_env(extra: dict | None = None) -> dict:
    env = {
        "PATH": os.getenv("PATH", "/usr/local/bin:/usr/bin:/bin"),
        "PYTHONPATH": str(_REPO_ROOT),
        "PYTHONDONTWRITEBYTECODE": "1",
        "LANG": "C.UTF-8",
        "HOME": "/tmp",
        "TMPDIR": "/tmp",
    }
    if extra:
        env.update(extra)
    return env


def run_capped(argv: list, payload: bytes, *, timeout: float,
               max_output: int, env: dict) -> bytes:
    """Run a subprocess feeding ``payload`` on stdin, capturing stdout
    with a hard byte cap and deadline. Kills the child on either."""
    proc = subprocess.Popen(
        argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL, env=env, cwd=str(_REPO_ROOT),
    )
    deadline = time.monotonic() + max(0.1, timeout)
    out = bytearray()
    try:
        # Payloads are bounded by the upload cap (<=64MB); write from a
        # helper thread so a child filling stdout cannot deadlock us.
        import threading

        def feed():
            try:
                proc.stdin.write(payload)
                proc.stdin.close()
            except (BrokenPipeError, OSError):
                pass

        feeder = threading.Thread(target=feed, daemon=True)
        feeder.start()
        fd = proc.stdout.fileno()
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                proc.kill()
                raise ParserError("Could not read the file.")
            ready, _, _ = select.select([fd], [], [], min(remaining, 1.0))
            if ready:
                chunk = os.read(fd, 65536)
                if not chunk:
                    break
                out.extend(chunk)
                if len(out) > max_output:
                    proc.kill()
                    raise ParserError("Could not read the file.")
            elif proc.poll() is not None:
                break
        proc.wait(timeout=max(0.1, deadline - time.monotonic()))
    except ParserError:
        raise
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass
        raise ParserError("Could not read the file.") from None
    if proc.returncode != 0:
        raise ParserError("Could not read the file.")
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
        raise ParserError("Could not read the file.") from None

    if not _sandbox_enabled():
        from app.utils import parser_worker

        try:
            return parser_worker._OPS[operation](data, args or {})
        except parser_worker.WorkerError as exc:
            raise ParserError(str(exc)) from None

    header = json.dumps({"op": operation, "args": args or {}}).encode()
    env = _child_env({
        "PARSER_CPU_SECONDS": str(int(timeout) + 5),
        "PARSER_MEMORY_MB": str(_env_int("PARSER_MEMORY_MB", 1024, 256, 4096)),
    })
    raw = run_capped(
        [sys.executable, "-m", "app.utils.parser_worker"],
        header + b"\n" + data,
        timeout=timeout, max_output=_MAX_PARSER_OUTPUT, env=env,
    )
    try:
        reply = json.loads(raw.decode("utf-8"))
    except Exception:
        raise ParserError("Could not read the file.") from None
    if not reply.get("ok"):
        message = reply.get("error") or "Could not read the file."
        # Only our worker's fixed messages are relayed.
        if not isinstance(message, str) or len(message) > 200:
            message = "Could not read the file."
        raise ParserError(message)
    result = reply.get("result")
    if not isinstance(result, dict):
        raise ParserError("Could not read the file.")
    return result
