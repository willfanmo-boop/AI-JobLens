# Tests and dependencies

## Tests run offline

CI is `uv sync --locked`, `uv run ruff check .` (rules in `pyproject.toml`), then `uv run pytest`, with no Milvus, MySQL, MinIO or OpenAI. Code reaches those through injected collaborators (graph dependencies at compile time, per-request ones in `ChatContext`), so a test passes fakes in their place. Extend the fakes already in `tests/graph/fakes.py` (`FakeClassifier` and its siblings, and `_run`, which drives one turn) before writing new ones; a fake only one module uses stays in that module.

Chat graph tests live in `tests/graph/`, one module per Intent (job search, resume match, resume lookup, market analysis) and per behaviour that spans Intents (Active Resume, Target Role, compound messages, answer batching, conversation history), and all drive the graph through `build_chat_graph` rather than calling single nodes.

- A test that needs local-only data from `eval/data/` is guarded with `skipif` on the file's absence (pattern: `tests/test_frozen_baseline.py`).
- Evaluation scoring is tested on fixed inputs by importing the scoring functions from the runner (`tests/test_target_role_eval.py`), never by calling a model.
- A test module opens with a docstring naming what it pins and the ADR or issue behind it.

## Dependencies

Add with `uv add` (or `uv add --group eval` for eval-only packages) and commit `uv.lock` with it: CI installs `--locked` and fails on a stale lock. `pyproject.toml` pins uv to `>=0.12.6,<0.13`.
