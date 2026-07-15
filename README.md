# AI Job Platform

An AI-powered job search assistant. Scrapes job listings, indexes them (and your resume) into a vector store, and lets you chat with an agent that can answer questions and recommend jobs using RAG.

## Features

- **Job scraping** — fetch listings from job boards via [JobSpy](https://github.com/speedyapply/JobSpy) and store them in MySQL
- **Resume parsing** — upload a PDF/DOCX resume, extract and chunk it for retrieval
- **RAG-powered chat** — LangChain/LangGraph agent (Chroma vector store) with persistent chat history
- **REST API** — FastAPI backend with a lightweight static frontend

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

| Endpoint | Method | Description |
|---|---|---|
| `/chat` | POST | Send a message to the AI assistant |
| `/chat/sessions` | GET | List chat sessions |
| `/chat/{session_id}/history` | GET | Get session history |
| `/chat/{session_id}` | DELETE | Clear a session |
| `/jobs/fetch` | POST | Scrape and index jobs |
| `/jobs` | GET | List jobs (paginated, filterable) |
| `/resume/upload` | POST | Upload and index a resume |
| `/resume/status` | GET | Get indexed resume status |

