# AI Job Lens

Job search assistant: scraped Job Postings and the user's Resume are indexed in Milvus (BGE-M3 hybrid search) and answered by an intent-routed LangGraph chat graph. Setup, run commands and the API table live in `README.md`.

## Every task

- Name domain concepts with the capitalised terms in `GLOSSARY.md` (Job Posting, Task, Intent, Active Resume…) in code, tests, commits and issues.
- Each module's docstring is its design note; read it before editing the module. A chat request enters at `api/routes/chat.py` and runs `core/graph/graph.py`.
- `uv run ruff check .` and `uv run pytest` stay green with no services running: together they are the whole of CI.

## Read before working on

- **Design changes, chat graph, retrieval, resume ingest** → `docs/agents/domain.md` (glossary + ADRs in `docs/adr/`).
- **Retrieval settings (`config/retrieval.yaml`), anything in `eval/`** → `docs/agents/evaluation.md`.
- **Tests, dependencies** → `docs/agents/testing.md`.
- **Issues, specs, sub-issues, blocking** → `docs/agents/issue-tracker.md` (GitHub Issues in willfanmo-boop/AI-JobLens via `gh`).

## Commits

Subject states the behaviour now true, in glossary terms, issue number last: `Dependent parts become Unanswered Parts (#11)`. Omit `Co-Authored-By` lines. A new ADR is committed with the change that implements it.
