# AI Job Lens

A chat assistant for job seekers: it scrapes Job Postings, reads your Resume, and answers "which jobs fit me?", "find remote data engineering roles in Toronto" and "what skills are most in demand?" from real, retrieved data instead of the LLM's memory.

## Demo

One message can hold several questions. Each one becomes a Task with its own Intent, they are retrieved in parallel, and one reply answers them all (illustrative exchange, abbreviated):

```text
You:  Find remote data engineering jobs in Canada, and which of them fit my resume best?
      Also, what are the most common skills in data engineering postings?

AI:   1. Job Search: remote data engineering in Canada
         [1] Senior Data Engineer · Shopify · Remote (Canada) · https://...
         [2] Data Engineer, Platform · Wealthsimple · Remote · https://...
      2. Resume Match: data engineering roles that fit your Resume
         [3] Data Engineer · RBC · Toronto · fits your Spark + Airflow pipeline work ...
      3. Market Analysis: top skills across 214 non-expired data engineering postings
         SQL 81% · Python 77% · Spark 43% · AWS 39% ...

You:  Tell me more about the second one.      ← resolves to [2] from the last reply
```

The chat graph each message runs through (`scripts/langgraph_graph.py` regenerates it):

<img src="scripts/langgraph_graph.png" alt="Chat graph: classify_intent fans out to job_search, market_analysis, resume_lookup and resume_match, which all feed generate" width="560">

## Highlights

- **Intent-routed chat, not a ReAct agent.** An explicit LangGraph `StateGraph` splits each message into Tasks and routes each to one of four fixed retrieval paths: Job Search, Resume Match, Resume Lookup, Market Analysis. The LLM only classifies and writes the answer ([ADR 0001](docs/adr/0001-explicit-intent-graph-over-react-agent.md), [ADR 0005](docs/adr/0005-independent-tasks-fan-out-dependent-parts-unanswered.md)).
- **Hybrid retrieval, tuned on Evaluation Sets.** BGE-M3 dense + sparse vectors in Milvus with per-Intent weights. On the Job Search set, MRR@10 rose from 0.44 (OpenAI embeddings + Chroma) to 0.82 and Hit@10 from 0.58 to 0.94 ([eval/RESULTS.md](eval/RESULTS.md)).
- **Your Resume is the query.** Resume Match embeds the Active Resume itself. A Target Role ("data engineering") first narrows the candidate pool, so you never get well-matched jobs in a direction you didn't ask for ([ADR 0004](docs/adr/0004-target-role-as-candidate-pool-for-resume-match.md)).
- **Statistics are computed, not generated.** Market Analysis questions run deterministic pandas functions; the LLM only picks the operation.
- **Zero-downtime Resume updates.** PDF/DOCX uploads are parsed by [MinerU](https://mineru.net) in the background; the previous Active Resume keeps serving chat until the new one is fully indexed.
- **Guests welcome.** Use it anonymously, then register. Your chat history and Active Resume move to the account (Identity Merge).

## Quick Start

Storage runs in Docker; the app and the BGE-M3 model run on the host, because Docker on macOS cannot use the Apple GPU.

**Prerequisites:** Python 3.11+, [uv](https://docs.astral.sh/uv/) 0.12, Docker, MySQL running on the host, an OpenAI API key.

```bash
git clone https://github.com/willfanmo-boop/AI-JobLens.git
cd AI-JobLens
cp .env.example .env              # fill in OPENAI_API_KEY, MYSQL_URL, JWT_SECRET
uv sync

docker compose up -d              # etcd + MinIO + Milvus
uv run uvicorn main:app --reload  # keep one worker: BGE-M3 loads once per process
```

On startup the app creates the MySQL tables and Milvus collections and loads BGE-M3 (the first run downloads about 2 GB).

**Automatic Fetch Runs.** While the app runs, it keeps the Job Postings current by itself in small, frequent Fetch Runs ([ADR 0006](docs/adr/0006-small-frequent-fetch-runs-from-the-own-ip.md)): right after startup and then every 30 minutes, it fetches the few Watched Searches that are due on each job board, then indexes what they returned. A Watched Search is due on a job board 12 hours after it was last tried there, whether or not that succeeded. Each Fetch Run takes the ones that waited longest, at most 1 on LinkedIn and 4 on Indeed, so LinkedIn never sees a burst of requests. Each fetch looks back to its Covered-Up-To point (see `GLOSSARY.md`) plus 12 hours, at most 30 days, so a machine that slept fills the gap when it wakes up. After a 429 from a job board, no Watched Search is fetched on it for a Board Pause of 2 hours, then 6, 12 and 24 hours while it keeps blocking, 24 hours from then on; the other job board carries on. A fetch without a 429 starts that over. A warning in the log says when a job board has been blocking long enough that another IP (phone hotspot, router restart) is worth trying. All of this is derived from the Fetch Run records, so restarting the app (e.g. with `--reload`) changes nothing. A scheduled Fetch Run is recorded with trigger `scheduled`; one that comes while a manual Fetch Run is running is skipped, so the two never overlap. Only new or changed Job Postings are embedded.

**Upgrading a database made before #41:** run `uv run python -m scripts.migrate_covered_up_to` once before starting the app. It adds the truncation, Covered-Up-To and block columns to `fetch_run_pairs` and fills them in from the Fetch Runs already recorded.

**Upgrading a database made before #42:** run `uv run python -m scripts.migrate_description_backfill` once before starting the app. It adds the Job Description backfill columns to `fetch_runs`.

**Admins.** Only an Admin can start a Fetch Run by hand, so anonymous visitors and ordinary users cannot spend the job boards' request budget. Register an account (in the UI or with `/auth/register`), then make it an admin by email:

```bash
uv run python -m scripts.grant_admin you@example.com   # exits non-zero if no user has that email
```

The jobs page shows **Run Fetch Run now** only to an admin. To everyone it shows, per job board, when that board last succeeded, with a warning when that is more than 24 hours ago (or it never has): JobSpy does not raise when a board blocks it, so a blocked board would otherwise go stale silently.

To run the next Fetch Run now instead of at the next tick, and then ask something (a manual Fetch Run takes the same due Watched Searches under the same per-board limits and Board Pauses, so with nothing due it fetches nothing):

```bash
# log in as an admin, then run a manual Fetch Run in the background
# (202; 409 if one is already running; 403 for a guest or a non-admin user; 401 with no or a bad token)
TOKEN=$(curl -s -X POST localhost:8000/auth/login -H 'Content-Type: application/json' \
  -d '{"email": "you@example.com", "password": "..."}' | jq -r .access_token)
curl -X POST localhost:8000/jobs/fetch -H "Authorization: Bearer $TOKEN"

# chat as a guest
curl -X POST localhost:8000/chat -H 'Content-Type: application/json' \
  -H "X-Anon-Id: $(uuidgen)" -d '{"message": "remote data engineering jobs in Canada"}'
```

Or open **http://localhost:8000** for the chat, jobs and resume UI. Interactive API docs are at `/docs`.

**Everything in Docker instead** (MySQL and the app too; BGE-M3 then runs on CPU):

```bash
docker compose --profile app up -d --build
```

## Usage

### Configuration

| Where | What |
|---|---|
| `.env` (from `.env.example`) | Service addresses and secrets. `MINERU_API_TOKEN` is optional: without it Resumes go through MinerU's token-free API (rate-limited, files ≤ 10 MB / 20 pages). `BGE_M3_DEVICE` empty = auto (mps > cuda > cpu). `LOG_LEVEL` (default INFO) sets the level for our code; third-party libraries stay at WARNING. |
| `config/retrieval.yaml` | Per-Intent hybrid weights (`dense` / `sparse`), result count `k`, the Target Role pool size, and the answer step's `batch_size` / `task_limit`. Change a tuned value only with new evidence in `eval/RESULTS.md`. |
| `config/watched_searches.yaml` | The Watched Searches Fetch Runs go over (search term, location, job boards; grouped by role family in comments), the daily quota, the per-board caps, the pause between two Watched Searches on one board, and per board the refresh interval, the most Watched Searches per Fetch Run and the pause after a block. Validated at startup: an invalid file stops the app. |

**Logging.** Each line logged while handling a request carries that request's id, which is also returned as the `X-Request-ID` response header. `grep` for the id to follow one chat, Resume upload or Job fetch from start to finish. Unexpected exceptions are logged with their traceback. Expected outcomes are not logged as errors: a wrong password or an invalid token is simply answered with 401. `LOG_LEVEL=DEBUG` also logs user messages and Task Search Queries in full (INFO truncates them), plus the retrieved Job Postings and market statistics. The log never holds LLM prompts or responses. To see those, turn on LangSmith tracing in `.env` (see `.env.example`) with `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY=<key>`. Every LangChain/LangGraph call is then traced with its full prompt, response and token counts.

### API

Most endpoints need an Identity: `Authorization: Bearer <token>` (registered user) or `X-Anon-Id: <uuid>` (guest). `GET /jobs` is public; `POST /jobs/fetch` needs an admin (see **Admins** above).

| Endpoint | Method | Description |
|---|---|---|
| `/auth/register` | POST | Register a new account |
| `/auth/login` | POST | Log in and receive a JWT |
| `/auth/me` | GET | Current user's profile, including `role` (`user` or `admin`) |
| `/auth/logout` | POST | Log out |
| `/auth/check-email` | POST | Whether an email is already registered |
| `/chat` | POST | Send a message; body `{"message", "session_id"?}` |
| `/chat/sessions` | GET | List chat sessions for the current Identity |
| `/chat/sessions` | DELETE | Delete all sessions for the current Identity |
| `/chat/{session_id}/history` | GET | Session history |
| `/chat/{session_id}` | DELETE | Delete one session |
| `/jobs/fetch` | POST | Start a manual Fetch Run in the background: scrape the Watched Searches in `config/watched_searches.yaml` that are due on each job board, longest-waiting first (at most 1 LinkedIn, 4 Indeed; none on a job board in a Board Pause) with [JobSpy](https://github.com/speedyapply/JobSpy) and index new or changed Job Postings. No body; admin only (403 otherwise); 202, or 409 "Fetch Run in progress" while one runs (not queued) |
| `/jobs/boards` | GET | Per job board, the start of its last successful Fetch Run (`last_success`, null if never) and whether that is more than 24 h ago (`stale`), the start and length of its current streak of Fetch Runs answered 429 (`blocked_since`, `blocked_fetch_runs`) and, in a Board Pause, when it ends and how long it is (`paused_until`, `board_pause_hours`), plus whether a Fetch Run is in progress (`in_progress`) |
| `/jobs` | GET | List Job Postings (paginated, filterable) |
| `/resume/upload` | POST | Upload a Resume File; processed in the background (202) |
| `/resume/status` | GET | Latest upload status and the Active Resume chat is using |

### Tests and evaluation

```bash
uv run pytest                           # the whole CI; no services needed
uv sync --group eval                    # extra deps for eval/ (ragas, PDF/DOCX rendering)
uv run python -m eval.run_job_search    # needs Milvus; other eval.run_* scripts cover each Intent
```

### Further reading

- [GLOSSARY.md](GLOSSARY.md): what Task, Intent, Active Resume, Target Role… mean exactly
- [docs/adr/](docs/adr/): why the system is built this way
- [eval/RESULTS.md](eval/RESULTS.md): every retrieval setting and the evidence behind it

## Architecture

```mermaid
flowchart LR
    UI["frontend/ (static HTML/JS)"] --> API["FastAPI · api/routes"]
    API -->|/chat| G["Chat graph · core/graph"]
    API -->|/jobs/fetch| JF["Fetch Run · core/fetch_run"]
    API -->|/resume/upload| RI["MinerU parse + chunk · core/ingest"]

    JF --> MySQL[(MySQL)]
    JF -->|Job Sections, new/changed only| IDX["Indexers · core/rag"]
    RI --> MinIO[(MinIO: Resume Files)]
    RI --> IDX
    IDX -->|BGE-M3 dense + sparse| MV[(Milvus)]

    G -->|Job Search / Resume Match / Resume Lookup| MV
    G -->|Market Analysis| ST["pandas stats · core/market"] --> MySQL
    G -->|classify + answer| LLM["OpenAI"]
```

```text
api/          FastAPI routes and request/response schemas; /chat enters at api/routes/chat.py
core/
  graph/      chat StateGraph: classify_intent → per-Intent retrieval → generate
  ingest/     Job Section extraction, MinerU client, Resume chunking
  rag/        Job Posting and Resume indexers
  market/     Market Analysis planner and statistics
  vectorstore/ Milvus collections and hybrid search
  embedding.py, auth.py, storage.py, identity_merge.py, job_posting_store.py, fetch_run.py
db/           SQLAlchemy models, async session, CRUD
config/       retrieval.yaml, watched_searches.yaml
eval/         Evaluation Sets, run_* scripts, RESULTS.md
tests/        pytest suite; tests/graph/ holds chat graph tests grouped by behaviour
scripts/      Milvus smoke test, manual indexing, graph diagram, one-off migrations, grant-admin
frontend/     chat / jobs / resume pages
docs/         ADRs (docs/adr/) and agent guides (docs/agents/)
main.py       app entrypoint: creates tables and collections, loads BGE-M3, compiles the graph
```

**Tech stack:** FastAPI · LangGraph / LangChain · OpenAI · Milvus 2.6 · BGE-M3 (FlagEmbedding) · MySQL (async SQLAlchemy) · MinIO · MinerU · uv · Docker Compose
