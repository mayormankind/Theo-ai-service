#!/bin/sh
# Single worker: in-process rate/concurrency/cache controls stay authoritative.
exec uvicorn app.main:app --host 0.0.0.0 --port "${PORT:-8000}" --workers 1 --timeout-keep-alive 5 --no-access-log
