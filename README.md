# TheoGrader AI Service

FastAPI service for the OCR, answer segmentation, semantic scoring and rubric-extraction pipeline behind [TheoGrader](https://github.com/mayormankind/Theograder).

Handwritten scripts enter as scanned images or multi-page PDFs. The service returns rubric-aligned per-question scores, concept evidence, confidence values and segmentation warnings for lecturer review. It is stateless apart from a small bounded in-memory embedding cache (hashed keys, nothing persisted); the Next.js web app owns authentication, persistence, review state and final results.

**Web app:** [theograder.vercel.app](https://theograder.vercel.app)  
**Frontend repository:** [mayormankind/Theograder](https://github.com/mayormankind/Theograder)

> Final-year project: *Design and Development of an Intelligent Assessment System for Automated Grading of Theoretical Examination Scripts in Nigerian Universities.*

The service assists grading. It does not make the final academic decision: uncertain segmentation is flagged as `needs_review`, and the lecturer can inspect and override scores in TheoGrader.

## Where it fits

```mermaid
flowchart LR
    subgraph Web["TheoGrader web app — Vercel"]
        UI["Next.js UI / PWA"]
        API["API routes<br/>upload · process · results"]
        DB[("PostgreSQL<br/>Supabase")]
        ST[/"Supabase Storage<br/>uploads bucket"/]
    end

    subgraph SVC["Theo AI service — Render"]
        direction TB
        OCR["OCR<br/>GPT-4o-mini Vision"]
        SEG["Segmentation<br/>heading grammar + LLM fallback"]
        GRD["Grading<br/>embeddings + cosine similarity"]
        RUB["Rubric extraction<br/>GPT-4o-mini"]
        IDN["Identity<br/>matric parser"]
    end

    OAI["OpenAI API"]

    UI --> API
    API --> DB
    API --> ST
    API -- "POST /ocr · /segment · /grade<br/>/extract/* · /extract-identity · /similarity" --> SVC
    OCR --> OAI
    SEG --> OAI
    GRD --> OAI
    RUB --> OAI
```

## Pipeline

```mermaid
flowchart TD
    A["Script image/PDF or extracted text"] --> B{"Extracted text supplied?"}
    B -- "yes" --> C["Clean OCR artefacts"]
    B -- "no" --> D["Render PDF pages and run<br/>GPT-4o-mini Vision OCR"]
    D --> C
    C --> E["Parse matric number leniently"]
    E --> F["Segment answers using rubric labels<br/>and heading variants"]
    F --> G{"Usable segmentation?"}
    G -- "no" --> X["SegmentationError<br/>retryable HTTP 503, no fabricated zero"]
    G -- "yes" --> H["Embed answers and rubric points<br/>text-embedding-3-small"]
    H --> I["Cosine similarity per rubric point"]
    I --> J["Threshold bands and weighted marks"]
    J --> K["Per-question score, confidence,<br/>concepts and needs-review warnings"]
    H -. "provider failure" .-> Y["EmbeddingError<br/>retryable HTTP 503"]
```

### OCR

- PDF pages are rendered for vision OCR; image scripts are sent to GPT-4o-mini Vision.
- The OCR prompt asks for question headings to remain visible and separate from repeated page headers so segmentation has reliable boundaries.
- Repeated answer-book headers and page instructions are scrubbed during segmentation where they can be recognised safely.
- OCR is still fallible. Faint pencil, small handwriting, shadows, skewed photos, diagrams and calculations need lecturer review.

### Segmentation

Segmentation is rubric-aware. The frontend passes expected question labels, and the service recognises common heading forms such as `QUESTION 1`, `1A`, `(3B)`, `[AA3]`, word-number headings, markdown-style headings and separator variants.

Current safeguards include:

- Splitting an answer when a strong embedded heading for another question appears inside it.
- Appending duplicate-heading and subpart fragments to their own question instead of leaving them inside the previous answer.
- Dropping header-only fragments that contain no student answer.
- Judging fallback quality against the questions the student appears to have attempted, not against every label in a choose-3-of-5 exam.
- Preventing the LLM fallback from slicing a smaller number of attempted answers across unattempted rubric labels.
- Repairing LLM output deterministically when it still contains recognisable embedded headings or misplaced fragments.
- Returning scoped `needs_review` warnings only for uncertain labels, with reasons the frontend can show in plain language.
- Warning on every unnumbered heading individually: inferred assignments and each excess/unassigned heading (`unlabeled_heading_unassigned`) are flagged, never silently merged or dropped.
- Raising `SegmentationError` instead of returning an `Uncategorized` blob when no usable answers can be separated. The frontend treats this as retryable and preserves any previous result.

Segmentation warnings flag uncertainty; they do not by themselves move text, force an answer to count or change a score.

### Semantic scoring

Each rubric point is compared with the student's answer using cosine similarity over `text-embedding-3-small` embeddings. Similarity is mapped through two bands:

| Similarity | Credit multiplier |
|---|---:|
| `>= 0.75` | `1.0` |
| `0.50` to `< 0.75` | Linear interpolation from `0.5` to `1.0` |
| `< 0.50` | `0.0` |

```text
score(question) = sum((weight_i / total_weight) * question_max_score * band(similarity_i))
confidence      = mean(similarities)
```

Responses break rubric points into matched, partial and missing concepts so the lecturer can see why a score was proposed. Thresholds live in `app/config/constants.py`.

## Safety rules

These invariants are deliberate and should be preserved when changing the service:

| Rule | Behaviour |
|---|---|
| Never fabricate a zero on provider failure | OpenAI, embedding or segmentation failure returns a retryable error rather than an all-zero grade. |
| No `Uncategorized` grading blob | If answers cannot be separated reliably, raise `SegmentationError` instead of grading the whole script under a label that matches no rubric question. |
| Iterate the rubric | Every rubric question receives a result, including an explicit zero for a genuinely unanswered question. |
| Respect attempted questions | In a choose-3-of-5 exam, missing unattempted labels are not automatically a segmentation failure. |
| Flag, do not silently repair scores | Uncertain segmentation returns `needs_review` and `review_reason`; the lecturer decides. |
| Keep settings deterministic where supported | OCR and LLM fallback use low/zero temperature and seeds where the provider supports them. This reduces variation but does not guarantee identical OCR on every run. |
| Cache embeddings carefully | Rubric points repeat across scripts, so embeddings are cached by text with a size cap. Provider failures must not be cached as zero vectors. |
| Keep matric parsing lenient | Common OCR confusions are normalised where possible, with raw text retained as an editable fallback. |

The frontend adds a second layer of protection before persistence: it rejects Uncategorized or all-zero payloads for substantial text and protects a previous result from catastrophic replacement without explicit lecturer confirmation.

## Pilot evidence and limits

The wider TheoGrader pilot used five real FUTA scripts and reported MAE 4.05 marks on 20-mark questions, 79.75% agreement/accuracy against lecturer marks, mean signed error +2.77 and average similarity 64.42%. That is a small feasibility result, not proof that the service is ready for unsupervised high-stakes grading.

Current limits include English theoretical answers, handwriting and scan quality, unclear headings, page-order problems, calculations and diagrams. Upload compression happens neither in this service nor in the frontend yet; files are processed as uploaded, subject to this service's 20 MB file cap, 30-page PDF cap and image dimension caps (10000 px per side / 12 megapixels).

## API endpoints

| Method | Path | Input | Purpose |
|---|---|---|---|
| `GET` | `/` | — | Minimal health response |
| `GET`, `HEAD` | `/health` | — | Render health check. This does not prove OpenAI access. |
| `POST` | `/ocr` | Multipart `file` | Transcribe an image or PDF |
| `POST` | `/segment` | JSON `{raw_text, expected_labels?, include_warnings?}` | Split OCR text into labelled answers (bare dict by default; warnings shape on opt-in, see below) |
| `POST` | `/grade` | Form `rubric_str` plus `file` or `extracted_text` | Run segmentation and semantic grading |
| `POST` | `/similarity` | JSON `{student_answer, rubric[]}` | Standalone similarity check |
| `POST` | `/extract/from-document` | Multipart `file` | Parse a marking scheme into structured rubric JSON |
| `POST` | `/extract/from-text` | Form `text` | Parse pasted marking-scheme text |
| `POST` | `/extract-identity` | Multipart `file` | OCR the first page and parse a matric number |

Every `POST` endpoint above requires the shared-secret header described under
[Security and coordinated rollout](#security-and-coordinated-rollout). Only the
minimal `/` and `/health` responses are unauthenticated. Interactive docs and
OpenAPI are disabled unless `ENABLE_API_DOCS=1` is set outside production.

### Grading response shape

Field names below are illustrative of the current response model; use `app/models/response_models.py` as the exact contract.

```json
{
  "student_id": "IFS/24/9279",
  "questions": [
    {
      "question": "1",
      "answer": "The student's extracted answer...",
      "score": 14.5,
      "confidence": 0.78,
      "breakdown": [0.81, 0.66, 0.42],
      "matched_concepts": ["..."],
      "partial_concepts": ["..."],
      "missing_concepts": ["..."],
      "attempted": true,
      "answer_found": true,
      "needs_review": false,
      "review_reason": null
    }
  ],
  "segmentation_warnings": [],
  "ocr_warnings": [],
  "needs_review": false
}
```

Retryable provider or segmentation failures return an error response rather than a successful all-zero grade. Invalid rubric input should be treated as a client/input error, not retried blindly.

### Segmentation response contract

`POST /segment` returns the bare `{label: answer}` dict by default, for existing consumers. Send `include_warnings: true` to get `{segments, segmentation_warnings, needs_review}` instead: `segments` is the same dict, `segmentation_warnings` carries every guardrail warning (`{code, question, suspected_merged_into, reason, occurrence?}`), and `needs_review` is true whenever the list is non-empty. `/grade` always returns `segmentation_warnings` plus top-level and per-question `needs_review`. Every unnumbered heading (`QUESTION`/`QTN`/`ANSWER` with no number) produces its own warning, numbered by `occurrence` in document order: `unlabeled_heading_inferred` when it was assigned a remaining question by document order, and `unlabeled_heading_unassigned` (`question: null`, whole-script needs-review) for each excess heading with no question left -- excess headings are never silently merged into the previous answer or dropped. A bare-dict `/segment` response is not proof the split was clean; callers that persist results must request warnings (or use `/grade`) and merge any warnings they detected locally regardless of what this service echoes. Supplied `ocr_warnings` on `/grade` are allowlisted to the codes this service emits (`ocr_page_failed`, `ocr_page_truncated`, `ocr_page_incomplete`, `ocr_low_quality`, `ocr_text_truncated`) and re-issued with canonical server reasons; unknown codes are a 422, never silently dropped or echoed.

OCR truncation (any non-`stop` provider `finish_reason` -- `length`, `content_filter`, `tool_calls`, missing or unknown -- or the per-page/total char caps), a failed page, and `[illegible]` passages are returned in `ocr_warnings` (and as whole-script `segmentation_warnings`), set `needs_review` on **every** question and on the top-level response, because the page-to-question mapping is unknown: a partially transcribed script is never a silent clean grade. The `/ocr` response carries the same `warnings`, `needs_review` and `truncated` fields; a caller that OCRs first should pass those warnings back to `/grade` as the optional `ocr_warnings` form field (JSON list) so they survive to the grade response. Rubric extraction and the segmentation fallback likewise reject any non-`stop` finish reason instead of accepting partial output, and identity extraction returns no matric from a truncated page. An answer longer than the 6000-char embedding cap is scored on its prefix only and flagged `embedding_input_truncated` with `needs_review`; `/similarity` reports `truncated_inputs`/`needs_review` likewise.

Unnumbered headings are recognised alone on a line, with dots/dashes, and same-line in ALL-CAPS form (`ANSWER: ...`, `QTN - ...`, `QN. ...`, `QUESTION: ...`, including markdown `**ANSWER**`, `**QTN:** ...` and `## ANSWER`). Title/lowercase same-line forms (`Answer: ...`, `question: ...`) are deliberately warning-only, never split points: they are also ordinary prose inside an answer, so after answer content they raise `unlabeled_heading_unassigned` for lecturer review without moving text or changing scores; an `Answer:` intro immediately under its labelled heading is not flagged.

Rubric extraction (`/extract/*`) returns HTTP 503 for retryable failures (provider unavailable, parser/resource upload errors) so callers can retry; non-retryable document/model problems keep the `success: false` body. Extracted rubrics are rejected when the title or a question text is blank, a content-bearing part carries zero marks, or `totalMarks` does not equal the sum of question maxima.

### Known remaining lows (documented, final code round)

- Extreme-aspect images (very wide/short or tall/narrow, within the dimension/pixel caps) tile into more than the flat 6-tile reserve in `estimate_image_cost`, so that one call is under-reserved against the cost caps. Call sites receive image bytes only, not dimensions; a dimension-aware reserve needs sanitise/render to return geometry. Per-request/global caps and the provider-side spend limit remain the backstop; normal exam-page aspects are reserved honestly.
- Rubric part marks are not required to sum to their question's `maxScore` (bonus/choice allocations can legitimately differ); only the total-vs-maxima equality above is enforced.
- Generic rubric-extraction failures (including invalid model output) still return `success: false` with HTTP 200; only the retryable classes above are 503.

## Tech stack

| Layer | Choice |
|---|---|
| Runtime | Python 3.11, FastAPI, Uvicorn |
| OCR | GPT-4o-mini Vision, `pdf2image` and Poppler for PDF rendering |
| Embeddings | `text-embedding-3-small`, NumPy cosine similarity, bounded hashed in-memory cache |
| LLM fallback and extraction | `gpt-4o-mini` |
| Image handling | Pillow (magic-byte sniffing, dimension caps) |
| Deployment | Docker on Render |

## Getting started

### Prerequisites

- Python 3.11 or newer
- A dedicated OpenAI API key for TheoGrader with access to `gpt-4o-mini` and `text-embedding-3-small`
- Poppler for local PDF OCR. The Docker image installs `poppler-utils`; on Windows, install Poppler and add its `bin/` directory to `PATH`.

### Local setup

```bash
python -m venv venv
# Windows: venv\Scripts\activate
# macOS/Linux: source venv/bin/activate

pip install -r requirements-dev.txt
```

Create `.env` in the repository root:

```env
ENVIRONMENT=development
OPENAI_API_KEY=
AI_SERVICE_SHARED_SECRET=
PORT=8000
```

Never commit a real key, paste it into an issue or pull request, or reuse a key that has been revoked for another project. If a key is rotated, update Render and redeploy before grading.

Run the service:

```bash
uvicorn app.main:app --reload --port 8000
```

Open [http://127.0.0.1:8000/health](http://127.0.0.1:8000/health) for the health endpoint. Local Swagger UI needs `ENABLE_API_DOCS=1` with `ENVIRONMENT=development`, then `/docs`. A healthy response only proves the web service is up; it does not test the OpenAI key, quota or model access.

### Docker

```bash
docker build -t theo-ai-service .
docker run --rm -p 127.0.0.1:8000:8000 --env-file .env theo-ai-service theo-ai-service
```

Or use `docker compose up` with the environment configured as described in `docker-compose.yml`.

## Tests

Segmentation guardrail, merged-answer and security-blocker tests live in `tests/` (provider calls are mocked; no live OpenAI calls):

```bash
python -m unittest discover -s tests -v
```

The tests use synthetic heading and segmentation fixtures based on production failure shapes. They should not contain copied student script text or real matric numbers.

When changing segmentation or scoring, also run a one-script canary through the deployed frontend after Render redeploys. Check that answers are separated into the right questions, needs-review warnings are scoped sensibly, and the total is not a fabricated zero before regrading a full set.

## Deployment on Render

`render.yaml` defines a Docker web service named `ai-service` with:

- Health check path: `/health`
- `autoDeploy: false` until the coordinated rollout below is complete
- `PORT=8000`
- `OPENAI_API_KEY` and `AI_SERVICE_SHARED_SECRET` supplied through the Render dashboard with `sync: false` (never committed)

Deployment checklist:

1. Create a dedicated OpenAI key for TheoGrader in a project with billing/quota and the required model access.
2. Set `OPENAI_API_KEY` in the Render service environment. Check for accidental spaces, quotes or a trailing newline.
3. Confirm Render has deployed the intended commit after a merge or environment change.
4. Check `/health`, then grade one canary script through TheoGrader. Health alone does not verify OpenAI.
5. If grading returns a segmentation/provider error, inspect Render logs for OCR or segmentation fallback errors and OpenAI status codes such as `401` or `429`. Do not paste the key into logs, chat or GitHub while debugging.
6. Set the frontend's Vercel `AI_SERVICE_URL` to this service's HTTPS URL for both Preview and Production scopes as needed.

Render free-tier services can spin down after inactivity, so the first request after idle time may be slow. The frontend AI client retries transient failures, but a revoked key, exhausted quota or missing model access will keep failing until the provider configuration is fixed.

## Security and coordinated rollout

This service is **server-to-server only**. The TheoGrader Next.js server is
the sole caller; browsers must never call it directly and must never see the
shared secret.

- Every non-health endpoint requires header `x-theograder-ai-secret`
  matching `AI_SERVICE_SHARED_SECRET` (minimum 32 characters, constant-time
  comparison, exactly one header — duplicates are rejected). Length alone
  is not accepted: repeated-character, short-period, placeholder, word
  phrase and keyboard-walk secrets also fail closed. In production a
  missing/weak secret fails closed with 503; a wrong secret gets 401.
  Local development may omit it only outside a container/platform, with
  `ENVIRONMENT=development` **and** `ALLOW_DEV_AUTH_BYPASS=1` explicitly
  set. `ENVIRONMENT=development` alone no longer bypasses anything, and
  the shipped `docker-compose.yml` sets `ENVIRONMENT=production`.
  Generate the secret randomly (`openssl rand -hex 32`).
- No CORS by default. Setting `FRONTEND_ORIGIN` to one exact HTTPS origin
  enables CORS for that origin only, without credentials. Preflight is
  answered inside the security middleware under the unauthenticated rate
  limit; it never authenticates the actual request.
- No endpoint fetches a caller-supplied URL. `POST /ocr-from-url` was
  removed and `POST /extract-identity` now takes a multipart `file`
  instead of JSON `{url}` (and no longer returns a `raw_text` excerpt).
  Callers send bytes they already hold, so private/loopback/metadata
  addresses and redirect chains are unreachable through this service.
- Uploads are capped (20 MB file / 21 MB request by default), sniffed by
  magic bytes (PDF/JPEG/PNG/WebP), PDFs are limited to 30 pages and images
  to 10000 px per side / 12 megapixels. Request bodies (including chunked
  bodies without `Content-Length`) are counted and rejected with 413
  **before** the application runs, so truncated data is never processed.
  PDFs are rendered and OCR'd one page at a time under per-page and total
  pixel budgets, per-page render deadlines and a cumulative render
  budget. PDF/image parsing (including the Pillow PNG-to-JPEG conversion
  of poppler-rendered pages) runs in a subprocess with
  CPU/memory/file/process-count (`RLIMIT_NPROC`) rlimits, no core dumps,
  no-new-privs and no secrets in its environment; the parent process is
  marked non-dumpable (`PR_SET_DUMPABLE=0`) so a same-UID parser child
  cannot ptrace it or read its `/proc/<pid>/mem`/`environ`. PDF
  MediaBox **and** CropBox geometry are finite-checked and
  pixel-budgeted in the sandbox (a NaN box is a 400, never a 500), and
  timed-out/oversized parser process groups are killed and reaped, not
  left as zombies. PDF content-stream size is
  bounded before text extraction expands it. Uploaded images are
  rebuilt from decoded pixels only before reaching the provider:
  saving the decoded image object carried `img.info` into the encoder
  (a JPEG comment and a PNG ICC profile survived), so the sanitiser
  constructs a new image from the raw pixel buffer with empty info
  and explicit empty EXIF/ICC/comment/XMP encoder arguments. Tests
  prove comment/ICC/EXIF/text/XMP markers are absent for JPEG, PNG
  and WebP. Text, rubric, question, batch and label counts are
  bounded; question labels must match a strict grammar
  (`1`, `2a`, `3.b`) and travel to the model as JSON data, never inside
  the system prompt.
- Unauthenticated, authenticated and health traffic have **separate**
  per-IP rate buckets and **separate global caps** (including an
  unauthenticated global cap, so a distributed failed-secret flood
  under every per-IP limit is still bounded), so an unauthenticated
  flood from a shared egress address cannot lock out the
  secret-holding frontend. Rate/provider windows are in-process and
  reset on restart; that is bounded by running uvicorn without
  `--limit-max-requests` (no attacker-forced restart), the single
  worker, and the provider-side spend cap below. Rate-limiter memory is hard-bounded (LRU buckets with TTL
  pruning). The concurrency slot is acquired **before** the body is read,
  the body has its own read deadline, the overall deadline runs from
  request start, and a timed-out request keeps its slot until its worker
  threads actually finish. `X-Forwarded-For` is **ignored by default**
  and uvicorn runs with `--no-proxy-headers`. Trusting it requires
  **both** `TRUST_PROXY_HEADERS` (number of trusted appending hops) and
  `TRUSTED_PROXY_CIDRS` (peer ranges allowed to speak for clients);
  empty CIDRs never trust forwarded headers. Set them only after
  verifying live that the platform edge appends the real client IP —
  the address is then taken that many entries from the right across all
  `X-Forwarded-For` headers, never the spoofable first entry. Tune with
  the env vars in `.env.example` if a legitimate batch hits them.
- Every request carries a provider budget: call cap
  (`PROVIDER_MAX_CALLS_PER_REQUEST`, default 100), estimated cost cap
  (`PROVIDER_MAX_COST_UNITS_PER_REQUEST`, default 2000000, ~tokens
  including output caps and honest high-detail image tokens --
  2833 base + 5667/tile for gpt-4o-mini, ~36835 per page; sized for
  the legitimate maximum of 30-page OCR with retries + segmentation
  fallback + a 50-question/500-point rubric, ~91 calls / ~1.91M units)
  and a deadline anchored at request start. A process-wide rolling
  hourly cap (`PROVIDER_GLOBAL_COST_UNITS_PER_HOUR` /
  `PROVIDER_GLOBAL_CALLS_PER_HOUR`) bounds total spend across callers.
  OCR retries are capped at two attempts per page and 40 provider calls
  per pipeline. This complements, and does not replace, the hard OpenAI
  project budget in the rollout checklist.
- Errors are generic and logs never contain student text, rubric text,
  model output, provider messages, caller-controlled paths or tracebacks;
  auth-failure logging is rate-limited. The embedding cache is in-memory
  only, keyed by per-process keyed hashes, size-bounded with a TTL.
  Model output is strictly validated (single JSON object, no duplicate
  keys, typed bounded fields) before use.
- Untrusted document/script text is wrapped in a per-request nonce
  delimiter in prompts and the model is told to treat it as data, never
  instructions. Identity extraction returns only a canonical matric
  number or `null`, never a raw line fragment. Embedding responses are
  validated for dimension, index and finite values before use. This
  reduces prompt injection risk; it does not make model output
  trustworthy, so lecturer review remains the control for scores.

### Instance sizing (joint memory budget)

Peak memory is a joint product, not a per-cap property: concurrency
multiplies everything a heavy request holds. The caps are therefore
sized together for a **1 GiB minimum instance** (the compose
`mem_limit`); a 512 MiB instance does not fit the worst case and the
plan/host choice is a separate platform gate (see `render.yaml`).

| Term | Allowance |
|---|---:|
| Parent baseline (interpreter, FastAPI/OpenAI/numpy, embedding cache ≤512 entries, rate buckets ≤2000/stage) | ~210 MiB |
| Per heavy request, parent transient (21 MiB body + file copy + chunk join + ≤16 MiB sanitised image + base64/parser-JSON copies, partially overlapping) | ~120 MiB |
| Per heavy request, one parser/render child RSS (12 MP image rebuild ~3 pixel copies, or 8 MP page raster; child `RLIMIT_AS` ceiling 512 MiB is a virtual cap, not RSS) | ~210 MiB |
| Concurrency (hard cap, env cannot raise it) | 2 |
| **Worst-case total** | **210 + 2 × (120 + 210) ≈ 870 MiB < 1 GiB** |

Supporting caps: image ≤12 MP / sanitised ≤16 MiB, PDF page raster
≤8 MP (A4 at 200 dpi is 3.74 MP, A3 7.48 MP; larger pages render at
reduced dpi), render PNG ≤32 MiB, parser output ≤24 MiB, request body
≤22 MiB ceiling, uvicorn `--limit-concurrency 16` (waiting connections
do not buffer bodies in the app; the heavy slot is taken before the
body is read). These are allowances with headroom, not a measured
guarantee: canary the worst case (two concurrent maximum uploads) on
the target instance before calling sizing done.

### Parser sandbox residual (read before claiming isolation)

The parser/render subprocesses are **resource containment, not a
security boundary**. They run as the **same UID** as the parent, in the
same network namespace, with no seccomp filter. A compromised parser
(pypdf/Pillow/poppler bug) therefore can still: open network connections
(no egress restriction), signal same-UID processes, read any
world-readable file, and attack the kernel. What the current controls
do buy: no secrets in the child environment, a non-dumpable parent (so
ptrace and `/proc/<parent>/mem`/`environ` reads are refused by the
kernel despite the shared UID), CPU/memory/file/process-count rlimits,
a hard deadline with process-group kill and reaping, and capped output.
True isolation needs a platform change this repo cannot make alone: a
separate UID (or user namespace), a network namespace with no egress,
and ideally seccomp, per parser invocation. Until then, do not describe
the sandbox as isolating untrusted documents from the host.

### Pillow CVE-2026-137940: time-boxed exception

Checked 26 December 2026 (and re-checked in round 5 the same day):
Pillow 13.1.0 is named as the fix in the advisory but is **not
available** on PyPI (latest is the pinned 13.0.0, no 13.1.0 release
files), so there is no fixed release to bump to yet. The vulnerable `ImageMath` path is not reachable here: `ImageMath`
is never imported or used anywhere in `app/` (grep-verified, and a
regression test asserts it), and all Pillow decoding of untrusted bytes
runs in the rlimited parser subprocess above. This exception expires
**31 January 2027**, or immediately when a fixed Pillow release is
published, whichever is sooner: then bump `requirements.txt`, relock
`requirements.lock` with hashes, and re-run the full suite before
deploying. Do not extend the exception silently.

### Provider endpoint and data retention

Student script images/text and rubric text are sent to OpenAI for OCR,
segmentation fallback, rubric extraction and embeddings. The endpoint is
pinned in code to `https://api.openai.com/v1`: `OPENAI_BASE_URL`, if set,
must be exactly that value, and `OPENAI_ORG_ID`/`OPENAI_PROJECT_ID` must
be unset, or the provider fails closed. The HTTP transport is built
with `trust_env=False`, certificate verification on and redirects
off, so proxy/CA environment variables (`HTTP_PROXY`,
`HTTPS_PROXY`, `ALL_PROXY`, `SSL_CERT_FILE`, ...) are ignored and
cannot route the key or student data through a proxy with a custom
CA despite the pinned host. That stops env-based redirection
of the key and student data to another host or project; it does not
change OpenAI-side retention. Before processing real scripts, the
operator must confirm in the OpenAI dashboard, for the dedicated
TheoGrader project: the data-retention setting that applies (default API
retention vs zero-data-retention eligibility), data-residency/region,
and that the project budget cap and alerts are set. Record what was
confirmed and when; do not assume ZDR applies because the code sends
nothing extra.

### Rollout checklist (do not merge/deploy one side alone)

1. Generate **separate** random secrets (32+ characters) for Preview and
   Production. Never reuse one value across scopes or commit it.
2. Render (each service/scope): set `ENVIRONMENT=production`,
   `OPENAI_API_KEY`, and that scope's `AI_SERVICE_SHARED_SECRET` in the
   dashboard. Leave `FRONTEND_ORIGIN` unset unless browser CORS is truly
   required. Keep `autoDeploy` off until step 5.
3. OpenAI: use a dedicated TheoGrader project/key with a hard monthly
   budget cap and usage alerts configured in the OpenAI dashboard, and
   confirm the key can access only the models this service needs.
4. Frontend (matching Vercel scope): set server-side
   `AI_SERVICE_SHARED_SECRET` to the same value as Render for that scope
   (never `NEXT_PUBLIC_*`), send `x-theograder-ai-secret` on **every** AI
   service call (`/ocr`, `/segment`, `/grade`, `/similarity`,
   `/extract/from-document`, `/extract/from-text`, `/extract-identity`),
   change identity extraction to multipart `file` upload, and remove any
   `/ocr-from-url` or AI-service-URL disclosure to browsers.
5. Deploy the frontend change and this service together per scope
   (Preview first), verify `/health`, then run one synthetic canary script
   end to end. Confirm unauthenticated calls return 401.
6. Only then re-enable Render `autoDeploy` if desired, and watch OpenAI
   usage/alerts and Render logs (status codes only) for the first batch.
7. Platform gates before calling this done: verify Render proxy
   behaviour live before setting `TRUST_PROXY_HEADERS` +
   `TRUSTED_PROXY_CIDRS`; the Docker base image is digest-pinned
   (verify the build in CI/platform preview before merge); keep the
   OpenAI project spend cap set (the
   in-process global cap is per-instance); CI workflow changes need a
   token with workflow scope.


## Project layout

```text
Theo-ai-service/
├── app/
│   ├── main.py                    # FastAPI app, health and segment routes
│   ├── security.py                # Shared-secret auth, rate/concurrency/timeout caps
│   ├── config/
│   │   └── constants.py           # Similarity thresholds
│   ├── models/
│   │   ├── request_models.py      # Similarity and segment requests
│   │   └── response_models.py     # Grade and question responses
│   ├── routes/
│   │   ├── ocr.py                 # OCR endpoints
│   │   ├── grading.py             # Full grading pipeline
│   │   ├── similarity.py          # Similarity endpoint
│   │   ├── rubric_extraction.py   # Marking-scheme extraction
│   │   └── identity.py            # Matric extraction
│   ├── services/
│   │   ├── ocr_service.py         # Vision OCR and PDF rendering
│   │   ├── segmentation_service.py# Heading grammar, repair and LLM fallback
│   │   ├── embeddings.py          # Embedding client, cache and errors
│   │   ├── embedding_service.py   # Embedding helper layer
│   │   └── scoring_service.py     # Cosine bands and weighted marks
│   └── utils/
│       └── text_preprocessing.py  # OCR cleanup and matric parsing
├── tests/
│   ├── test_segmentation_guardrails.py
│   └── test_segmentation_merged_answers.py
├── Dockerfile
├── docker-compose.yml
├── render.yaml
├── requirements.txt               # Direct dependencies, pinned
├── requirements.lock              # Full pinned set installed by Docker
├── requirements-dev.txt           # + test client
└── start.sh
```

## Related documentation

- [TheoGrader frontend README](https://github.com/mayormankind/Theograder)
- [TheoGrader system architecture](https://github.com/mayormankind/Theograder/blob/main/System_ARCHITECTURE.md)
- [Public TheoGrader demo](https://theograder.vercel.app/demo)
