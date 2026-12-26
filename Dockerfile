# Pinned by digest (multi-arch index) as well as exact patch tag so
# rebuilds are reproducible and a repointed tag cannot change the
# base image. Digest resolved 2026-12-27 and cross-verified against
# both the Docker Hub tag API and the registry manifest HEAD
# (Docker-Content-Digest); bump tag and digest together deliberately.
FROM python:3.11.11-slim-bookworm@sha256:081075da77b2b55c23c088251026fb69a7b2bf92471e491ff5fd75c192fd38e5

# PORT is 8000 everywhere (EXPOSE, CMD default, healthcheck default,
# docker-compose mapping/environment, render.yaml, start.sh): a stray
# PORT in an env file must not make the container listen somewhere the
# published port and healthcheck are not looking. Thread/arena caps
# keep numpy/glibc from multiplying memory under the concurrency cap.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HOME=/tmp \
    XDG_CACHE_HOME=/tmp/.cache \
    TMPDIR=/tmp \
    PORT=8000 \
    MALLOC_ARENA_MAX=2 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1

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

# http.client directly, never urllib: urllib honours proxy env vars,
# so a stray HTTP_PROXY could route the loopback healthcheck (and its
# result) through an external proxy.
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import http.client,os; c=http.client.HTTPConnection('127.0.0.1', int(os.getenv('PORT','8000')), timeout=4); c.request('GET','/health'); r=c.getresponse(); r.read(); raise SystemExit(0 if r.status==200 else 1)"

# Single worker: rate limiting, concurrency, provider caps and the
# embedding cache are in-process controls and must stay authoritative.
# --no-proxy-headers: uvicorn must not rewrite the client address from
# X-Forwarded-For; app/security.py is the only proxy-header interpreter
# and only trusts it with explicit hops + CIDRs configured.
# Deliberately NO --limit-max-requests: it would let an unauthenticated
# flood force a worker restart and reset every in-process rate/provider
# window (see app/security.py restart behaviour).
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port \"${PORT:-8000}\" --workers 1 --no-proxy-headers --no-server-header --limit-concurrency 16 --timeout-keep-alive 5 --timeout-graceful-shutdown 30 --h11-max-incomplete-event-size 32768 --no-access-log"]
