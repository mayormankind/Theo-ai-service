# TheoGrader AI Service

FastAPI service for the OCR, answer segmentation, semantic scoring and rubric-extraction pipeline behind [TheoGrader](https://github.com/mayormankind/Theograder).

Handwritten scripts enter as scanned images or multi-page PDFs. The service returns rubric-aligned per-question scores, concept evidence, confidence values and segmentation warnings for lecturer review. It is stateless apart from a small on-disk embedding cache; the Next.js web app owns authentication, persistence, review state and final results.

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

Current limits include English theoretical answers, handwriting and scan quality, unclear headings, page-order problems, calculations and diagrams. Upload compression happens neither in this service nor in the frontend yet; files are processed as uploaded, subject to the frontend's 20 MB limit.

## API endpoints

| Method | Path | Input | Purpose |
|---|---|---|---|
| `GET` | `/` | — | Service information |
| `GET`, `HEAD` | `/health` | — | Render health check. This does not prove OpenAI access. |
| `POST` | `/ocr` | Multipart `file` | Transcribe an image or PDF |
| `POST` | `/ocr-from-url` | JSON `{url}` | Download and OCR a remote file |
| `POST` | `/segment` | JSON `{raw_text, expected_labels?}` | Split OCR text into labelled answers with warnings |
| `POST` | `/grade` | Form `rubric_str` plus `file` or `extracted_text` | Run segmentation and semantic grading |
| `POST` | `/similarity` | JSON `{student_answer, rubric[]}` | Standalone similarity check |
| `POST` | `/extract/from-document` | Multipart `file` | Parse a marking scheme into structured rubric JSON |
| `POST` | `/extract/from-text` | Form `text` | Parse pasted marking-scheme text |
| `GET` | `/extract/health` | — | Rubric-extraction health |
| `POST` | `/extract-identity` | JSON `{url}` | OCR the first page and parse a matric number |

Interactive Swagger documentation is available at `/docs` when the service is running.

### Grading response shape

Field names below are illustrative of the current response model; use `/docs` or `app/models/response_models.py` as the exact contract.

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
  "segmentation_warnings": []
}
```

Retryable provider or segmentation failures return an error response rather than a successful all-zero grade. Invalid rubric input should be treated as a client/input error, not retried blindly.

## Tech stack

| Layer | Choice |
|---|---|
| Runtime | Python 3.11, FastAPI, Uvicorn |
| OCR | GPT-4o-mini Vision, `pdf2image` and Poppler for PDF rendering |
| Embeddings | `text-embedding-3-small`, NumPy cosine similarity, JSON disk cache |
| LLM fallback and extraction | `gpt-4o-mini` |
| Image handling | Pillow, OpenCV headless |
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

pip install -r requirements.txt
```

Create `.env` in the repository root:

```env
OPENAI_API_KEY="replace-with-your-dedicated-theograder-key"
PORT=8000
```

Never commit a real key, paste it into an issue or pull request, or reuse a key that has been revoked for another project. If a key is rotated, update Render and redeploy before grading.

Run the service:

```bash
uvicorn app.main:app --reload --port 8000
```

Open [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs) for Swagger UI or [http://127.0.0.1:8000/health](http://127.0.0.1:8000/health) for the health endpoint. A healthy response only proves the web service is up; it does not test the OpenAI key, quota or model access.

### Docker

```bash
docker build -t theo-ai-service .
docker run --rm -p 8000:8000 -e OPENAI_API_KEY="..." theo-ai-service
```

Or use `docker compose up` with the environment configured as described in `docker-compose.yml`.

## Tests

Segmentation guardrail and merged-answer tests live in `tests/`:

```bash
python -m unittest discover -s tests -v
```

The tests use synthetic heading and segmentation fixtures based on production failure shapes. They should not contain copied student script text or real matric numbers.

When changing segmentation or scoring, also run a one-script canary through the deployed frontend after Render redeploys. Check that answers are separated into the right questions, needs-review warnings are scoped sensibly, and the total is not a fabricated zero before regrading a full set.

## Deployment on Render

`render.yaml` defines a Docker web service named `ai-service` with:

- Health check path: `/health`
- `autoDeploy: true`
- `PORT=8000`
- `OPENAI_API_KEY` supplied through the Render dashboard with `sync: false`

Deployment checklist:

1. Create a dedicated OpenAI key for TheoGrader in a project with billing/quota and the required model access.
2. Set `OPENAI_API_KEY` in the Render service environment. Check for accidental spaces, quotes or a trailing newline.
3. Confirm Render has deployed the intended commit after a merge or environment change.
4. Check `/health`, then grade one canary script through TheoGrader. Health alone does not verify OpenAI.
5. If grading returns a segmentation/provider error, inspect Render logs for OCR or segmentation fallback errors and OpenAI status codes such as `401` or `429`. Do not paste the key into logs, chat or GitHub while debugging.
6. Set the frontend's Vercel `AI_SERVICE_URL` to this service's HTTPS URL for both Preview and Production scopes as needed.

Render free-tier services can spin down after inactivity, so the first request after idle time may be slow. The frontend AI client retries transient failures, but a revoked key, exhausted quota or missing model access will keep failing until the provider configuration is fixed.

## Project layout

```text
Theo-ai-service/
├── app/
│   ├── main.py                    # FastAPI app, CORS, health and segment routes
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
├── embedding_cache.json
├── render.yaml
├── requirements.txt
└── start.sh
```

## Related documentation

- [TheoGrader frontend README](https://github.com/mayormankind/Theograder)
- [TheoGrader system architecture](https://github.com/mayormankind/Theograder/blob/main/System_ARCHITECTURE.md)
- [Public TheoGrader demo](https://theograder.vercel.app/demo)
