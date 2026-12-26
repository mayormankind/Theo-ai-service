"""Apply rlimits, then exec pdftoppm (poppler) for one PDF page.

Usage: python -m app.utils.render_worker <dpi> <page>
PDF bytes on stdin, PNG bytes on stdout. Limits are set in this small
wrapper because preexec_fn in a multithreaded parent is unsafe, and
pdftoppm itself offers no resource limits.
"""
from __future__ import annotations

import os
import sys


def _clamped_env_int(name: str, default: int, minimum: int, maximum: int) -> int:
    try:
        return max(minimum, min(int(os.getenv(name, "")), maximum))
    except ValueError:
        return default


def _apply_rlimits() -> None:
    try:
        os.umask(0o077)
    except Exception:
        pass
    # Same residual mitigations as the parser worker: non-dumpable,
    # no-new-privs, no core dumps, and RLIMIT_NPROC so a compromised
    # renderer cannot fork-bomb (pdftoppm itself needs no children).
    try:
        import ctypes

        libc = ctypes.CDLL(None, use_errno=True)
        libc.prctl(4, 0, 0, 0, 0)    # PR_SET_DUMPABLE
        libc.prctl(38, 1, 0, 0, 0)   # PR_SET_NO_NEW_PRIVS
    except Exception:
        pass
    try:
        import resource
    except ImportError:
        return
    cpu = _clamped_env_int("RENDER_CPU_SECONDS", 65, 1, 300)
    mem_mb = _clamped_env_int("RENDER_MEMORY_MB", 512, 128, 512)
    limits = [
        (resource.RLIMIT_CPU, (cpu, cpu + 5)),
        (resource.RLIMIT_AS, (mem_mb * 1024 * 1024,) * 2),
        (resource.RLIMIT_FSIZE, (0, 0)),
        (resource.RLIMIT_NOFILE, (64, 64)),
        (resource.RLIMIT_CORE, (0, 0)),
    ]
    if hasattr(resource, "RLIMIT_NPROC"):
        limits.append((resource.RLIMIT_NPROC, (64, 64)))
    for which, value in limits:
        try:
            resource.setrlimit(which, value)
        except (ValueError, OSError):
            pass


def main() -> int:
    dpi = max(36, min(int(sys.argv[1]), 600))
    page = max(1, min(int(sys.argv[2]), 1000))
    _apply_rlimits()
    # Fixed PATH and an absolute binary path: never resolve pdftoppm
    # through an inherited PATH a writable directory could shadow.
    os.environ["PATH"] = "/usr/local/bin:/usr/bin:/bin"
    for directory in ("/usr/bin", "/usr/local/bin", "/bin"):
        candidate = os.path.join(directory, "pdftoppm")
        if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            os.execv(candidate, [
                candidate, "-png", "-r", str(dpi),
                "-f", str(page), "-l", str(page), "-singlefile", "-",
            ])
    os.execvp("pdftoppm", [
        "pdftoppm", "-png", "-r", str(dpi),
        "-f", str(page), "-l", str(page), "-singlefile", "-",
    ])
    return 127  # exec failed


if __name__ == "__main__":
    raise SystemExit(main())
