# AI Ticket Triage & Resolution System

A FastAPI backend that classifies incoming support tickets, retrieves relevant documentation
with a RAG pipeline (LangChain + Sentence Transformers + pgvector), drafts a resolution, and
puts every draft in front of a human agent who approves, edits or rejects it.

It runs fully locally. With an OpenAI-compatible API key it uses an LLM; without one it runs in
a deterministic **fallback mode**, so the whole workflow can still be demonstrated.

> There is no authentication or user management: reviewer names are taken from the request
> body. Put the API behind your own auth before exposing it beyond a local machine.

## Contents

- [Architecture](#architecture)
- [Technology stack](#technology-stack)
- [Core workflow](#core-workflow)
- [Database schema](#database-schema)
- [Configuration](#configuration)
- [Run with Docker Compose](#run-with-docker-compose)
- [Run with local Python](#run-with-local-python)
- [API reference](#api-reference)
- [Sample requests](#sample-requests)
- [Ingesting documents](#ingesting-documents)
- [How RAG works here](#how-rag-works-here)
- [Configuring an LLM](#configuring-an-llm)
- [Fallback mode](#fallback-mode)
- [Tests](#tests)
- [What was verified, and what was not](#what-was-verified-and-what-was-not)

## Architecture

```text
                 HTTP (FastAPI, /docs)
                        |
      RequestIDMiddleware + central exception handlers
                        |
   api/routes:  tickets | ai | review | knowledge | analytics
                        |
   services:    ticket_service        CRUD, assignment, reopen, history
                triage_service        the workflow (runs in BackgroundTasks)
                classification_service  LLM -> validated Pydantic, else rules
                rag_service           parse -> split -> embed -> store / retrieve
                embedding_service     Sentence Transformers (or hash) via LangChain Embeddings
                resolution_service    grounded LLM draft, else labelled fallback
                review_service        approve / reject / resolve + audit trail
                llm                   ChatOpenAI + PydanticOutputParser
                        |
   repositories: ticket_repository | knowledge_repository (pgvector `<=>` search)
                        |
                PostgreSQL 16 + pgvector
```

Project layout:

```text
app/
  main.py                 app factory, lifespan (seeding, model warm-up), /health
  api/routes/             tickets.py, ai.py, review.py, knowledge.py, analytics.py
  core/                   config.py, enums.py, exceptions.py, logging.py
  db/                     database.py (engine/sessions), models.py (7 tables)
  schemas/                Pydantic v2 request/response and LLM output models
  services/               business logic (see above)
  repositories/           all SQL
  middleware/request_id.py
  utils/document_parser.py
alembic/                  migrations (0001_initial_schema)
knowledge_base/           six sample support documents
tests/                    pytest suite
Dockerfile, docker-compose.yml, .env.example, requirements.txt
```

## Technology stack

Python 3.11+ (tested on 3.13), FastAPI, Pydantic v2, SQLAlchemy 2.x, Alembic, PostgreSQL 16 with
pgvector, psycopg 3, LangChain (`langchain-core`, `langchain-openai`, `langchain-text-splitters`),
Sentence Transformers (`all-MiniLM-L6-v2`, 384 dimensions), pypdf, Docker Compose, pytest.

LangChain is used for: the chat model (`ChatOpenAI`), prompts (`ChatPromptTemplate`), structured
output (`PydanticOutputParser`), text splitting, the `Embeddings` interface and a custom
`BaseRetriever` on top of pgvector. Only the three LangChain packages that are actually needed
are installed.

## Core workflow

```text
POST /tickets ──> OPEN ──(background)──> AI classification
                                            | category + priority assigned
                                            v
                                        AI_ANALYZED
                                            | top-5 chunks retrieved (pgvector)
                                            | resolution drafted (LLM or fallback)
                                            v
                                      PENDING_REVIEW
                                       /           \
                        POST /reject  /             \  POST /approve (optionally edited)
                                     v               v
                                 REJECTED         APPROVED
                                     |               | POST /resolve
              POST /analyze (rework) |               v
                 back to AI_ANALYZED ┘           RESOLVED
```

Status rules, enforced in the services and covered by tests:

| Action | Allowed from | Result |
| --- | --- | --- |
| AI analysis (`POST /tickets`, `POST /analyze`) | OPEN, AI_ANALYZED, PENDING_REVIEW, REJECTED | PENDING_REVIEW |
| `POST /approve` | PENDING_REVIEW | APPROVED |
| `POST /reject` | PENDING_REVIEW | REJECTED |
| `POST /resolve` | APPROVED only | RESOLVED |
| `PATCH` with `"status": "OPEN"` (reopen) | any status | OPEN |

Anything else returns `409 invalid_status_transition`. Further rules:

- An AI suggestion is never approved automatically; a ticket only becomes RESOLVED after a human
  approved a response.
- `PATCH` cannot set APPROVED, RESOLVED or any pipeline status; it can only reopen.
- Re-analysis marks the previous pending suggestion `SUPERSEDED`, so at most one is pending.
- On rework after a rejection, the reviewer's rejection comment is passed to the LLM.
- A suggestion with `grounded: false` (no documentation found) cannot be approved as written:
  the reviewer has to supply their own `final_response`.
- The AI assigns `category` and `priority`; an agent can override them afterwards with `PATCH`.
  A later re-analysis assigns them again.

Ticket creation returns immediately with status `OPEN`; analysis runs in FastAPI
`BackgroundTasks` (no Celery/Kafka). LLM and embedding calls run without database locks; the
ticket row is locked and its status re-checked just before each write, so a review that happens
during analysis is not overwritten. Run a single API worker, as the Docker image does.

## Database schema

| Table | Purpose |
| --- | --- |
| `tickets` | Ticket, current category/priority/status, assigned agent, `ai_classification` (JSONB snapshot), `final_resolution`, `resolved_at` |
| `ticket_classifications` | Every classification run: category, priority, underlying issue, explanation, confidence, source (`llm`/`fallback`), model, JSONB metadata |
| `ai_suggestions` | Every drafted resolution: text, steps (JSONB), sources (JSONB), `is_fallback`, `grounded`, status |
| `knowledge_documents` | Uploaded documents: filename, type, size, SHA-256 (unique), chunk count, embedding model |
| `knowledge_chunks` | Chunk text + `embedding vector(384)`, HNSW cosine index |
| `review_actions` | Audit trail: reviewer, decision, comments, AI response, final response, whether it was edited, timestamp |
| `ticket_history` | Every event on a ticket with actor and status transition |

UUID primary keys, foreign keys with `ON DELETE CASCADE`/`SET NULL`, CHECK constraints for every
enumerated column and for `confidence` (0..1), indexes on the filter and join columns, and
`created_at`/`updated_at` timestamps.

Migrations:

```bash
alembic upgrade head        # create/upgrade the schema (also enables the vector extension)
alembic downgrade base      # drop it
alembic check               # verify the models and migrations agree
```

The Docker image runs `alembic upgrade head` on every start. The embedding size (384) is fixed
in the migration; a model with another size needs a new migration and re-ingestion.

## Configuration

All settings are environment variables (or a `.env` file). See `.env.example`.

| Variable | Default | Meaning |
| --- | --- | --- |
| `DATABASE_URL` | `postgresql+psycopg://triage:triage@localhost:5432/triage` | SQLAlchemy URL |
| `LLM_API_KEY` (or `OPENAI_API_KEY`) | empty | Empty = fallback mode |
| `LLM_MODEL` | `gpt-4o-mini` | Model name sent to the provider |
| `LLM_BASE_URL` | empty | Base URL of an OpenAI-compatible API |
| `LLM_TIMEOUT_SECONDS` | `30` | Per-request timeout |
| `EMBEDDING_PROVIDER` | `sentence-transformers` | or `hash` (no model, test/demo only) |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Local model |
| `EMBEDDING_DIMENSION` | `384` | Must match model and migration |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `800` / `120` | Characters |
| `RETRIEVAL_TOP_K` | `5` | Chunks retrieved per ticket |
| `RETRIEVAL_MIN_SIMILARITY` | `0.25` | Weaker matches are dropped |
| `SEED_KNOWLEDGE_BASE` | `true` | Ingest `knowledge_base/` when empty |
| `MAX_UPLOAD_BYTES` | `10485760` | Upload size limit |
| `LOG_LEVEL` | `INFO` | |

## Run with Docker Compose

```bash
cp .env.example .env          # optionally set LLM_API_KEY
docker compose up --build
```

This starts PostgreSQL with pgvector (persistent `pgdata` volume, health check) and the API,
which waits for the database, applies the migrations, ingests the sample knowledge base and
listens on <http://localhost:8000>. Swagger UI: <http://localhost:8000/docs>.

The first build downloads PyTorch (CPU) and the embedding model, so it takes a few minutes. The
model is stored in the image, so it is not downloaded again when the container starts.

```bash
docker compose down           # stop
docker compose down -v        # stop and delete the database volume
```

## Run with local Python

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # optional, smaller install
pip install -r requirements.txt

docker compose up -d db                 # or any PostgreSQL 16 with the pgvector extension
cp .env.example .env
alembic upgrade head
uvicorn app.main:app --reload
```

The embedding model (about 90 MB) is downloaded from Hugging Face on first start.

## API reference

Interactive documentation: `/docs` (Swagger) and `/redoc`.

| Method | Path | Description |
| --- | --- | --- |
| GET | `/health` | Database reachability, AI mode, embedding model |
| POST | `/api/v1/tickets` | Create a ticket (201); analysis starts in the background |
| GET | `/api/v1/tickets` | List; filters `status`, `category`, `priority`, `assigned_agent`, `limit`, `offset` |
| GET | `/api/v1/tickets/{id}` | Ticket with latest classification and suggestion |
| PATCH | `/api/v1/tickets/{id}` | Update fields, assign (`assigned_agent`), reopen (`status: OPEN`) |
| GET | `/api/v1/tickets/{id}/history` | Event history |
| POST | `/api/v1/tickets/{id}/analyze` | Re-run the AI workflow; 202, or 200 with the result when `?wait=true` |
| GET | `/api/v1/tickets/{id}/ai-suggestion` | Latest classification and suggestion with sources |
| POST | `/api/v1/tickets/{id}/approve` | `{reviewer, comments?, final_response?}` |
| POST | `/api/v1/tickets/{id}/reject` | `{reviewer, comments}` |
| POST | `/api/v1/tickets/{id}/resolve` | `{reviewer, comments?, final_response?}` |
| POST | `/api/v1/knowledge/upload` | Multipart `file` (PDF, TXT, MD) |
| GET | `/api/v1/knowledge/documents` | List ingested documents |
| DELETE | `/api/v1/knowledge/documents/{id}` | Delete a document and its chunks |
| GET | `/api/v1/analytics/overview` | Totals, statuses, AI sources, approval rate, resolution time |
| GET | `/api/v1/analytics/categories` | Tickets per category |
| GET | `/api/v1/analytics/priorities` | Tickets per priority |

Errors always have this shape, and every response carries an `X-Request-ID` header (a valid
incoming `X-Request-ID` is reused):

```json
{"error": {"code": "invalid_status_transition", "message": "...", "details": {}, "request_id": "..."}}
```

| Status | Codes |
| --- | --- |
| 404 | `not_found` |
| 409 | `invalid_status_transition`, `conflict`, `database_conflict` |
| 413 / 415 | `payload_too_large`, `unsupported_document_type` |
| 422 | `validation_error`, `invalid_request`, `document_processing_error` |
| 500 / 503 | `internal_error`, `database_error`, `database_unavailable`, `embedding_error`, `vector_retrieval_error` |

## Sample requests

```bash
BASE=http://localhost:8000

# Create a ticket
curl -s -X POST $BASE/api/v1/tickets -H 'Content-Type: application/json' -d '{
  "title": "Charged twice for the same payment",
  "description": "My credit card was charged twice at checkout for one order. Please refund the duplicate."
}'
TICKET_ID=<id from the response>

# A moment later: the classification and the suggestion
curl -s $BASE/api/v1/tickets/$TICKET_ID
curl -s $BASE/api/v1/tickets/$TICKET_ID/ai-suggestion

# Assign an agent
curl -s -X PATCH $BASE/api/v1/tickets/$TICKET_ID -H 'Content-Type: application/json' \
  -d '{"assigned_agent": "alice", "updated_by": "team-lead"}'

# Approve unchanged ...
curl -s -X POST $BASE/api/v1/tickets/$TICKET_ID/approve -H 'Content-Type: application/json' \
  -d '{"reviewer": "alice", "comments": "Matches the duplicate-charge procedure"}'
# ... or approve an edited response
curl -s -X POST $BASE/api/v1/tickets/$TICKET_ID/approve -H 'Content-Type: application/json' \
  -d '{"reviewer": "alice", "final_response": "One of the charges is a pending authorisation and will be released within 7 business days."}'

# Or reject, then rework
curl -s -X POST $BASE/api/v1/tickets/$TICKET_ID/reject -H 'Content-Type: application/json' \
  -d '{"reviewer": "alice", "comments": "Both charges were captured, a refund is needed"}'
curl -s -X POST "$BASE/api/v1/tickets/$TICKET_ID/analyze?wait=true"

# Resolve (only works once approved)
curl -s -X POST $BASE/api/v1/tickets/$TICKET_ID/resolve -H 'Content-Type: application/json' \
  -d '{"reviewer": "alice", "comments": "Sent to customer"}'

# History, lists and analytics
curl -s $BASE/api/v1/tickets/$TICKET_ID/history
curl -s "$BASE/api/v1/tickets?status=PENDING_REVIEW&priority=HIGH&limit=20"
curl -s $BASE/api/v1/analytics/overview
curl -s $BASE/api/v1/analytics/categories
curl -s $BASE/api/v1/analytics/priorities
```

## Ingesting documents

Six sample documents in `knowledge_base/` (authentication, banking services, payments, API
errors, account management, general troubleshooting) are ingested automatically on first start.

```bash
curl -s -X POST $BASE/api/v1/knowledge/upload -F "file=@./my_runbook.pdf"
curl -s $BASE/api/v1/knowledge/documents
curl -s -X DELETE $BASE/api/v1/knowledge/documents/<document id>
```

Supported: `.pdf` (text PDFs; scanned PDFs without a text layer and encrypted PDFs are refused),
`.txt`, `.md`. The same file content cannot be ingested twice (409). Already analysed tickets are
not re-analysed when documents change; call `POST /analyze` for that.

## How RAG works here

1. **Extract** text (`pypdf` for PDF, UTF-8/UTF-16 for text and Markdown).
2. **Split** into chunks of about 800 characters with 120 overlap (LangChain
   `MarkdownTextSplitter` for Markdown, `RecursiveCharacterTextSplitter` otherwise).
3. **Embed** each chunk locally with Sentence Transformers (normalised 384-dimension vectors).
4. **Store** chunk text, metadata and vector in `knowledge_chunks` (`vector(384)`, HNSW index).
5. **Retrieve**: the ticket title and description are embedded and the 5 nearest chunks by cosine
   distance (`embedding <=> query`) are returned through a LangChain retriever. Chunks below
   `RETRIEVAL_MIN_SIMILARITY` are dropped.
6. **Generate**: the chunks are numbered and passed to the LLM with the instruction to use only
   that text and to cite the snippet numbers it used.

Guards against unsupported answers:

- No chunk retrieved: the LLM is not called; the suggestion is a notice with `grounded: false`.
- The LLM says the documentation does not cover the problem: same notice.
- The LLM answers without citing any provided snippet: the answer is discarded and the fallback is
  used instead.
- Citations that point to snippets that do not exist are ignored.
- Every suggestion stores the retrieved sources (document, section, similarity, excerpt, cited).

These guards reduce unsupported answers but cannot prove that every sentence the model writes is
in the documentation. That is what the human review step is for.

## Configuring an LLM

Any OpenAI-compatible chat completions API works:

```bash
# OpenAI
LLM_API_KEY=sk-...
LLM_MODEL=gpt-4o-mini

# Another compatible provider or a local server (Ollama, vLLM, LM Studio, ...)
LLM_API_KEY=anything-non-empty
LLM_MODEL=llama3.1
LLM_BASE_URL=http://localhost:11434/v1     # from Docker use http://host.docker.internal:11434/v1
```

The model is asked for JSON matching a Pydantic schema (`ClassificationResult`,
`ResolutionDraft`). The reply is parsed and validated before anything is written: unknown
categories or priorities, a confidence outside 0..1, missing fields or non-JSON text are rejected
and the fallback is used, with the reason stored in `ai_metadata.fallback_reason`
(`llm_invalid_output`, `llm_timeout`, `llm_error`). Plain JSON prompting is used instead of
provider-specific JSON-schema modes so that non-OpenAI servers work too. The API key is held as a
secret value and is redacted from logs.

## Fallback mode

Active when `LLM_API_KEY` is empty, and per request when an LLM call fails.

- **Classification**: a deterministic keyword scorer picks the category (title matches count
  double) and priority (CRITICAL/HIGH/LOW keyword lists, default MEDIUM). `source` is `fallback`
  and the explanation lists the matched keywords.
- **Resolution**: the text starts with `[FALLBACK MODE - generated without an LLM]`, quotes the
  best-matching documentation passage and lists the numbered steps found in that passage.
  `is_fallback` is `true`.

Retrieval is unchanged in fallback mode: embeddings are always computed locally. The keyword
classifier is a demo aid; it is far less accurate than an LLM on tickets that do not use the
expected words.

## Tests

```bash
pytest
```

The suite (85 tests) needs no PostgreSQL, no model download and no API key: it uses a temporary
SQLite database, the deterministic `hash` embedder and a scripted fake chat model
(`FakeListChatModel`) in place of the LLM. It covers ticket creation, retrieval, updates and
history, classification and priority rules, invalid and timed-out LLM responses, document
ingestion (MD, TXT, PDF), embedding generation, similarity retrieval, RAG context, resolution
generation, approval, rejection, rework, status transitions, invalid requests, error handling,
log redaction and analytics.

Optional runs:

```bash
# Same suite against PostgreSQL, exercising the real pgvector `<=>` search
TEST_DATABASE_URL=postgresql+psycopg://triage:triage@localhost:5432/triage_test pytest

# Also download and test the real Sentence Transformers model
RUN_MODEL_TESTS=1 pytest tests/test_rag.py -k sentence_transformer
```

On SQLite the vector column is stored as JSON and similarity is computed in Python; on PostgreSQL
it is a `vector(384)` column searched with pgvector.

## What was verified, and what was not

Verified while building this project (Python 3.13):

- `pytest`: 85 passed, 1 skipped (the opt-in model test) on SQLite, and the same on PostgreSQL 16
  with pgvector 0.8.
- `alembic upgrade head` on PostgreSQL 16 + pgvector, and `alembic check` reporting no difference
  between the migration and the models.
- The opt-in model test with the real `all-MiniLM-L6-v2` model.
- The running application (uvicorn) against PostgreSQL + pgvector with real embeddings: startup,
  seeding (6 documents, 26 chunks, 384-dimension vectors), `/health`, `/docs`, ticket creation,
  background analysis in fallback mode, document upload, approve, resolve and history.
- The LLM path over HTTP against a local stand-in for an OpenAI-compatible
  `/chat/completions` endpoint: base URL, bearer key, model name, prompts with the retrieved
  context, parsing and persistence of the structured result; the key did not appear in the logs.
- The pinned requirements resolve for Python 3.11 and 3.12 (dependency resolution only).

Not verified:

- `docker compose up --build` was not run (no Docker available in the build environment). The
  Dockerfile and compose file were written and syntax-checked only.
- No real LLM provider was called, so the quality of real model output for these prompts is
  untested.
- The application was not executed on Python 3.11 or 3.12.
