# Evaluation and retrieval settings

## Every number in `config/retrieval.yaml` carries its evidence

A setting is either **tuned** (its comment gives the date, the Evaluation Set, the winning score and the runner-up, and points at `eval/RESULTS.md`) or marked **UNVALIDATED**. Changing a tuned value, or promoting an UNVALIDATED one, is done when all three hold:

1. the matching runner has been re-run (each section of `eval/RESULTS.md` ends in a `复现` block naming its commands);
2. `eval/RESULTS.md` has the new section or updated table;
3. the YAML comment is rewritten with the new evidence.

## Reading results

- Numbers compare configurations; they are not absolute accuracy (one labelled answer per query, LLM-generated queries).
- A difference inside the paired-bootstrap 95% CI is **within noise**: pick the best point estimate and say it is within noise, as the existing sections do.
- `eval/RESULTS.md` is written in Chinese. New sections follow its shape: 评估集 / 指标 / table / bootstrap / 结论 / 局限 / 复现.

## Environment

- Runners need Milvus (`docker compose up -d`) and `uv sync --group eval`; those that generate queries or judge with an LLM also need `OPENAI_API_KEY`.
- Job Search evaluation runs on the frozen snapshot collection `eval_job_postings`, never on live `job_postings`.
- `eval/data/` (Evaluation Sets, run outputs, judgment caches) is gitignored by the `data/` rule: a fresh clone has none, and LLM judgments are cached there, so re-runs are cheap only on this machine.

## Baselines

Read `eval/baselines/README.md` before touching a baseline. The Chroma top-k baseline can no longer run; it replays frozen rankings that are valid only for the current `eval/data/job_search.jsonl` (regenerate that set → run with `--no-baseline`). The single-Intent classifier is a regression floor for `eval.run_compound_messages` (#14).
