"""Apply rlimits, then exec pdftoppm (poppler) for one PDF page.

Usage: python -m app.utils.render_worker <dpi> <page>
PDF bytes on stdin, PNG bytes on stdout. Limits are set in this small
wrapper because preexec_fn in a multithreaded parent is unsafe, and
pdftoppm itself offers no resource limits.
"""
from __future__ import annotations

import os
import sys


def main() -> int:
    dpi = max(36, min(int(sys.argv[1]), 600))
    page = max(1, min(int(sys.argv[2]), 1000))
    try:
        import resource

        cpu = int(os.getenv("RENDER_CPU_SECONDS", "65"))
        mem_mb = int(os.getenv("RENDER_MEMORY_MB", "1024"))
        for which, value in [
            (resource.RLIMIT_CPU, (cpu, cpu + 5)),
            (resource.RLIMIT_AS, (mem_mb * 1024 * 1024,) * 2),
            (resource.RLIMIT_FSIZE, (0, 0)),
            (resource.RLIMIT_NOFILE, (64, 64)),
        ]:
            try:
                resource.setrlimit(which, value)
            except (ValueError, OSError):
                pass
    except ImportError:
        pass
    os.execvp("pdftoppm", [
        "pdftoppm", "-png", "-r", str(dpi),
        "-f", str(page), "-l", str(page), "-singlefile", "-",
    ])
    return 127  # exec failed


if __name__ == "__main__":
    raise SystemExit(main())
