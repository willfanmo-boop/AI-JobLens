# AI Job Lens

An AI-powered job search assistant. Scrapes job listings, indexes them (and your resume) into a vector store, and lets you chat with an agent that can answer questions and recommend jobs using RAG.

## Features

- **Job scraping** — fetch listings from job boards via [JobSpy](https://github.com/speedyapply/JobSpy) and store them in MySQL
- **Multi-user accounts** — email/password registration and login (JWT), or use the app anonymously as a guest
- **Resume parsing** — upload a PDF/DOCX resume, extract and chunk it for retrieval; each user's (or guest's) resume is indexed and retrieved in isolation
- **RAG-powered chat** — LangChain/LangGraph agent (Chroma vector store) with persistent, per-user chat history
- **REST API** — FastAPI backend with a lightweight static frontend

> **Note**: Guest data (chat history, resume) is tied to a browser-local anonymous ID and is **not** migrated into your account when you register or log in — it's kept isolated by design, not merged.

## Tech Stack

- **Backend**: FastAPI, LangChain, LangGraph, OpenAI
- **Storage**: MySQL (SQLAlchemy, async), ChromaDB (vector store)
- **Frontend**: Static HTML/JS (`frontend/`)
- **Deployment**: Docker / Docker Compose

## Project Structure

```
api/         # FastAPI routes & request/response schemas
core/        # Agent, job fetcher, RAG indexers (resume/job)
db/          # SQLAlchemy models, session, CRUD
frontend/    # Static chat/jobs/resume UI
vector_db/   # Chroma persistence (gitignored)
main.py      # App entrypoint
```

## Getting Started

### Prerequisites

- Python 3.11+
- MySQL
- OpenAI API key

### Setup

```bash
git clone <repo-url>
cd my_project
pip install -r requirements.txt
```

Create a `.env` file:

```env
OPENAI_API_KEY=your_key_here
MYSQL_URL=mysql+asyncmy://user:password@localhost/dbname
MYSQL_ROOT_PASSWORD=your_password
MYSQL_DATABASE=your_db
JWT_SECRET=your_jwt_secret_here
```

### Run

```bash
uvicorn main:app --reload
```

Visit `http://localhost:8000` (redirects to the chat UI). API docs at `http://localhost:8000/docs`.

### Run with Docker

```bash
docker compose up --build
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
| `/jobs/fetch` | POST | Scrape and index jobs |
| `/jobs` | GET | List jobs (paginated, filterable) |
| `/resume/upload` | POST | Upload and index a resume for the current identity |
| `/resume/status` | GET | Get indexed resume status for the current identity |

