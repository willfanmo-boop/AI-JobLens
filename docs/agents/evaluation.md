# Evaluation and retrieval settings

The evaluation framework in `eval/` is being redesigned. Runner names, Evaluation Sets, baselines and the layout of `eval/RESULTS.md` may change: read the code before trusting any detail of them. The rules below hold whatever the framework becomes.

## Every number in `config/retrieval.yaml` carries its evidence

A setting is either **tuned** (its comment gives the date, the Evaluation Set, the winning score and the runner-up, and points at the recorded results) or marked **UNVALIDATED**. Changing a tuned value, or promoting an UNVALIDATED one, needs a re-run, the recorded results updated, and the YAML comment rewritten with the new evidence.

## Reading results

- Numbers compare configurations; they are not absolute accuracy.
- A difference inside the paired-bootstrap 95% CI is **within noise**: pick the best point estimate and say it is within noise.

## Environment

- Job Search evaluation runs on a frozen snapshot collection, never on live `job_postings`.
- `eval/data/` is gitignored: a fresh clone has no Evaluation Sets, run outputs or LLM judgment caches.
