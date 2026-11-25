# AI Job Lens

An AI-powered job search assistant. Scrapes job listings, indexes them (and your resume) into Milvus with hybrid dense + sparse search, and lets you chat with an assistant that searches jobs, finds the ones that fit your resume and answers job-market questions.

## Features

- **Job scraping** — fetch listings from job boards via [JobSpy](https://github.com/speedyapply/JobSpy) into MySQL, then index only new or changed postings into Milvus
- **Multi-user accounts** — email/password registration and login (JWT), or use the app anonymously as a guest
- **Resume ingestion** — upload a PDF/DOCX resume; it is parsed to Markdown by [MinerU](https://mineru.net) in the background, chunked and indexed. The previous resume keeps serving chat until the new one is ready
- **Intent-routed chat** — an explicit LangGraph `StateGraph` classifies each message as job search, resume match, resume lookup or market analysis and runs a fixed retrieval path for it; chat history is persisted per user
- **Hybrid retrieval** — BGE-M3 dense + sparse vectors in Milvus, fused with per-intent weights chosen on evaluation sets (`eval/RESULTS.md`)
- **Market statistics** — counts, top skills, salary and trend questions are answered by deterministic pandas functions; the LLM only picks the operation

> **Note**: When a guest registers or logs in, their chat history and active resume move to the account. If the account already has an active resume, the account's resume is kept and the guest's is discarded.

## Tech Stack

- **Backend**: FastAPI, LangChain, LangGraph, OpenAI
- **Retrieval**: Milvus 2.6 (hybrid search), BGE-M3 embeddings (FlagEmbedding, Apple MPS)
- **Storage**: MySQL (SQLAlchemy, async), MinIO (resume files)
- **Resume parsing**: MinerU cloud API
- **Frontend**: Static HTML/JS (`frontend/`)
- **Tooling**: uv, Docker Compose

## Project Structure

```
api/         # FastAPI routes & request/response schemas
core/        # graph/ (chat StateGraph), ingest/ (job sections, MinerU, resume chunking),
             # rag/ (job & resume indexers), market/ (statistics), vectorstore/ (Milvus)
db/          # SQLAlchemy models, session, CRUD
config/      # retrieval.yaml: hybrid weights and top-k per intent
eval/        # evaluation sets, scripts and RESULTS.md
scripts/     # smoke test, manual indexing, one-off migrations
frontend/    # Static chat/jobs/resume UI
main.py      # App entrypoint
```

## Getting Started

Storage runs in Docker; the FastAPI app (and the BGE-M3 model) runs on the host, because Docker on macOS cannot use the Apple GPU.

### Prerequisites

- Python 3.11+ and [uv](https://docs.astral.sh/uv/)
- Docker
- MySQL (running on the host)
- OpenAI API key

### Setup

```bash
git clone <repo-url>
cd my_project
cp .env.example .env     # fill in OPENAI_API_KEY, MYSQL_URL, JWT_SECRET
uv sync
```

`MINERU_API_TOKEN` is optional: without it, resumes go through MinerU's token-free API (rate-limited, files up to 10 MB / 20 pages).

### Run

```bash
docker compose up -d                 # etcd + MinIO + Milvus
uv run uvicorn main:app --reload     # keep a single worker: BGE-M3 is loaded once per process
```

On startup the app creates the MySQL tables and Milvus collections if missing and loads BGE-M3. Visit `http://localhost:8000` (redirects to the chat UI). API docs at `http://localhost:8000/docs`.

To check Milvus and the embedder on their own: `uv run python scripts/smoke_milvus.py`.

### Run everything in Docker

```bash
docker compose --profile app up -d --build
```

This also starts MySQL and the app in containers. BGE-M3 then runs on CPU.

### Tests and evaluation

```bash
uv run pytest                              # unit tests, no services needed
uv sync --group eval                       # extra deps for eval/ (ragas, PDF/DOCX rendering)
uv run python -m eval.run_job_search       # needs Milvus running
```

## API Overview

Most endpoints require an identity: either `Authorization: Bearer <token>` (logged in) or `X-Anon-Id: <uuid>` (guest). `GET /jobs` is fully public.

| Endpoint | Method | Description |
|---|---|---|
| `/auth/register` | POST | Register a new account |
| `/auth/login` | POST | Log in and receive a JWT |
| `/auth/me` | GET | Get the current user's profile |
| `/auth/logout` | POST | Log out |
| `/auth/check-email` | POST | Check whether an email is already registered |
| `/chat` | POST | Send a message to the AI assistant |
| `/chat/sessions` | GET | List chat sessions for the current identity |
| `/chat/sessions` | DELETE | Clear all sessions for the current identity |
| `/chat/{session_id}/history` | GET | Get session history |
| `/chat/{session_id}` | DELETE | Clear a session |
| `/jobs/fetch` | POST | Scrape jobs and index new or changed ones |
| `/jobs` | GET | List jobs (paginated, filterable) |
| `/resume/upload` | POST | Upload a resume; processed in the background (returns 202) |
| `/resume/status` | GET | Latest upload status and the resume chat is currently using |

