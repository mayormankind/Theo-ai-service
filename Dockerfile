# Pinned to an exact patch release (not the floating 3.11 tag) so image
# rebuilds are reproducible. Bump deliberately with a rebuild + test run.
FROM python:3.11.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# poppler-utils renders PDF pages for OCR. No compiler/GL stack is needed:
# opencv and nltk were removed with the code that used them.
# poppler-utils pinned to the bookworm release version; if Debian
# supersedes it, bump this pin deliberately rather than floating.
RUN apt-get update \
    && apt-get install -y --no-install-recommends poppler-utils=22.12.0-2+deb12u1 \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install the fully pinned dependency set first for layer caching.
COPY requirements.lock ./
RUN pip install --no-cache-dir -r requirements.lock

# Copy only the application package. Tests, docs, compose files, caches and
# any local env files never enter the image (see .dockerignore).
COPY app ./app

RUN groupadd --system appuser \
    && useradd --system --gid appuser --home-dir /app appuser \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import os,urllib.request; urllib.request.urlopen('http://127.0.0.1:'+os.getenv('PORT','8000')+'/health', timeout=4)"

# Single worker: rate limiting, concurrency and the embedding cache are
# in-process controls and must stay authoritative for the instance.
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1 --timeout-keep-alive 5 --no-access-log"]
