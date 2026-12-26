# Pinned to an exact patch release (not the floating 3.11 tag) so image
# rebuilds are reproducible. TODO(platform gate): pin by digest
# (python:3.11.11-slim-bookworm@sha256:...) once the digest can be
# resolved and verified in CI; a tag alone can be repointed upstream.
FROM python:3.11.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HOME=/tmp \
    XDG_CACHE_HOME=/tmp/.cache \
    TMPDIR=/tmp

# poppler-utils renders PDF pages for OCR (pdftoppm, run rlimited).
# No compiler/GL stack is needed.
# poppler-utils pinned to the bookworm release version; if Debian
# supersedes it, bump this pin deliberately rather than floating.
RUN apt-get update \
    && apt-get install -y --no-install-recommends poppler-utils=22.12.0-2+deb12u1 \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install the fully pinned, hash-checked dependency set first for layer
# caching. --require-hashes fails the build on any artifact mismatch.
COPY requirements.lock ./
RUN pip install --no-cache-dir --require-hashes -r requirements.lock

# Copy only the application package. Tests, docs, compose files, caches and
# any local env files never enter the image (see .dockerignore).
COPY app ./app

# Runtime user cannot write the application code: /app stays root-owned
# and read-only; the only writable area is /tmp (parser/render workers
# need no files, but libraries may want a cache dir). A read-only root
# filesystem is enforced in docker-compose; on Render it is a platform
# gate (see README).
RUN groupadd --system appuser \
    && useradd --system --gid appuser --home-dir /tmp appuser \
    && chown -R root:root /app \
    && chmod -R a-w /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import os,urllib.request; urllib.request.urlopen('http://127.0.0.1:'+os.getenv('PORT','8000')+'/health', timeout=4)"

# Single worker: rate limiting, concurrency, provider caps and the
# embedding cache are in-process controls and must stay authoritative.
# --no-proxy-headers: uvicorn must not rewrite the client address from
# X-Forwarded-For; app/security.py is the only proxy-header interpreter
# and only trusts it with explicit hops + CIDRs configured.
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1 --no-proxy-headers --no-server-header --limit-concurrency 32 --limit-max-requests 10000 --timeout-keep-alive 5 --timeout-graceful-shutdown 30 --h11-max-incomplete-event-size 32768 --no-access-log"]
