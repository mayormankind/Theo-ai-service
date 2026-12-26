#!/bin/sh
# Single worker: in-process rate/concurrency/provider/cache controls stay
# authoritative. --no-proxy-headers: app/security.py alone interprets
# X-Forwarded-For, only with explicit hops + trusted CIDRs configured.
exec uvicorn app.main:app --host 0.0.0.0 --port "${PORT:-8000}" --workers 1 \
  --no-proxy-headers --no-server-header \
  --limit-concurrency 32 --limit-max-requests 10000 \
  --timeout-keep-alive 5 --timeout-graceful-shutdown 30 \
  --h11-max-incomplete-event-size 32768 --no-access-log
