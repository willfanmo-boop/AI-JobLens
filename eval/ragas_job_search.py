"""Ragas evaluation of Job Search (complements eval/run_job_search.py).

run_job_search.py scores rankings by job id: only the source posting counts as
relevant. Ragas asks an LLM judge instead, so a different but equally suitable
posting also gets credit. Same 50 queries, same rankings (eval/data/job_search_runs.json),
top k=5 contexts (what the chat LLM would actually see).

Every system's retrieved job ids are mapped to the SAME text (the denoised Chunk from
the frozen eval_job_postings snapshot), so the judge compares rankings, not text formats.

Answers. Faithfulness and answer correctness need a response, so for each query and
config we simulate the chat's final step: gpt-4o-mini answers from the top-5 contexts
(ANSWER_PROMPT). The reference answer is the SAME prompt given only the source posting's
Chunk, i.e. "what the assistant would say if retrieval were perfect".

Metrics (ragas.metrics.collections, judge = gpt-4o-mini):
  retrieval
    context_relevance   query vs top-5 only, no reference: "are these results relevant at all?"
    context_precision   per context "is this useful for reaching the reference?", rank-weighted
    context_recall      share of the reference Chunk's claims supported by the top-5
  generation
    faithfulness        share of the answer's claims supported by the top-5 (hallucination check)
    answer_correctness  answer vs reference answer: 0.75 factual F1 + 0.25 embedding similarity

    uv run python -m eval.run_job_search --build-raw   # produces the rankings first
    uv run python -m eval.ragas_job_search [--configs ...] [--metrics ...] [--limit N]
LLM responses (judge and generated answers) are cached on disk in eval/.ragas_cache,
so re-runs and added configs only pay for what is new.
"""
import argparse
import asyncio
import hashlib
import json
import math
import random
import sys
import types
from pathlib import Path

from eval.common import DATA_DIR, JOB_SEARCH_SET, read_jsonl


def _patch_ragas_import() -> None:
    """ragas 0.4.3 imports langchain_community.chat_models.vertexai, which
    langchain-community 0.4 removed. Ragas only uses it for isinstance checks."""
    name = "langchain_community.chat_models.vertexai"
    try:
        __import__(name)
    except ModuleNotFoundError:
        mod = types.ModuleType(name)
        mod.ChatVertexAI = type("ChatVertexAI", (), {})
        sys.modules[name] = mod


_patch_ragas_import()

from openai import AsyncOpenAI  # noqa: E402
from ragas.cache import DiskCacheBackend  # noqa: E402
from ragas.embeddings import embedding_factory  # noqa: E402
from ragas.llms import llm_factory  # noqa: E402
from ragas.metrics.collections import (  # noqa: E402
    AnswerCorrectness,
    ContextPrecisionWithReference,
    ContextRecall,
    ContextRelevance,
    Faithfulness,
)

from core.vectorstore.milvus import get_client  # noqa: E402
from eval.baselines.chroma_topk import CONFIG_LABEL as BASELINE  # noqa: E402
from eval.run_job_search import GRID, SNAPSHOT_COLLECTION  # noqa: E402

RUNS = DATA_DIR / "job_search_runs.json"
CACHE_DIR = Path(__file__).resolve().parent / ".ragas_cache"
ANSWER_CACHE = CACHE_DIR / "answers.json"
K = 5
GEN_MODEL = "gpt-4o-mini"
DEFAULT_CONFIGS = [
    BASELINE,
    "dense only",
    "sparse only",
    *(f"hybrid {d}/{s}" for d, s in GRID),
    "raw-hybrid 0.6/0.4 (no denoising)",
]
METRICS = ("context_relevance", "context_precision", "context_recall", "faithfulness", "answer_correctness")
BEST = "hybrid 0.6/0.4"

ANSWER_PROMPT = """You are a job-search assistant. Answer the user's message using ONLY the job
postings below. Recommend the postings that fit (title and company), and for each give
1-2 sentences on why it matches, citing concrete responsibilities or requirements.
If none of them fit, say so. Do not invent details that are not in the postings.

User: {query}

Job postings:
{contexts}
"""


class AnswerCache:
    """Generated answers keyed by a hash of the prompt (identical top-5 across configs
    share one answer)."""

    def __init__(self, path: Path):
        self.path = path
        self.data = json.loads(path.read_text()) if path.exists() else {}

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.data, indent=0))


def load_chunk_texts() -> dict[int, str]:
    client = get_client()
    client.load_collection(SNAPSHOT_COLLECTION)
    it = client.query_iterator(SNAPSHOT_COLLECTION, filter="", output_fields=["job_id", "text"], batch_size=500)
    texts = {}
    while batch := it.next():
        texts.update({int(r["job_id"]): r["text"] for r in batch})
    it.close()
    client.close()
    return texts


def bootstrap_diff(a: list[float], b: list[float], n: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Paired bootstrap of mean(a - b): (mean, 2.5%, 97.5%)."""
    d = [x - y for x, y in zip(a, b) if not (math.isnan(x) or math.isnan(y))]
    rng = random.Random(seed)
    means = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(n))
    return sum(d) / len(d), means[int(0.025 * n)], means[int(0.975 * n)]


async def main(configs: list[str], metric_names: list[str], limit: int | None, concurrency: int) -> None:
    queries = read_jsonl(JOB_SEARCH_SET)[:limit]
    runs = json.loads(RUNS.read_text())
    missing = [c for c in configs if c not in runs[queries[0]["qid"]]]
    if missing:
        raise SystemExit(
            f"no rankings for {missing} in {RUNS}; run eval.run_job_search (with --build-raw for raw-hybrid)"
        )
    texts = load_chunk_texts()

    client = AsyncOpenAI()
    cache = DiskCacheBackend(str(CACHE_DIR))
    llm = llm_factory("gpt-4o-mini", client=client, cache=cache, temperature=0, max_tokens=4096)
    embeddings = embedding_factory("openai", model="text-embedding-3-small", client=client, interface="modern")
    all_metrics = {
        "context_relevance": ContextRelevance(llm=llm),
        "context_precision": ContextPrecisionWithReference(llm=llm),
        "context_recall": ContextRecall(llm=llm),
        "faithfulness": Faithfulness(llm=llm),
        "answer_correctness": AnswerCorrectness(llm=llm, embeddings=embeddings),
    }
    metrics = {m: all_metrics[m] for m in metric_names}
    sem = asyncio.Semaphore(concurrency)
    answers = AnswerCache(ANSWER_CACHE)

    async def answer(query: str, contexts: list[str]) -> str:
        blocks = "\n\n".join(f"[{i + 1}]\n{c}" for i, c in enumerate(contexts))
        prompt = ANSWER_PROMPT.format(query=query, contexts=blocks)
        key = hashlib.sha256(f"{GEN_MODEL}\n{prompt}".encode()).hexdigest()
        if key not in answers.data:
            async with sem:
                r = await client.chat.completions.create(
                    model=GEN_MODEL, temperature=0, messages=[{"role": "user", "content": prompt}])
            answers.data[key] = r.choices[0].message.content.strip()
        return answers.data[key]

    async def score(metric: str, q: dict, contexts: list[str], response: str, ref_answer: str) -> float:
        kwargs = {
            "context_relevance": {"user_input": q["query"], "retrieved_contexts": contexts},
            "context_precision": {"user_input": q["query"], "retrieved_contexts": contexts,
                                  "reference": texts[q["source_job_id"]]},
            "context_recall": {"user_input": q["query"], "retrieved_contexts": contexts,
                               "reference": texts[q["source_job_id"]]},
            "faithfulness": {"user_input": q["query"], "retrieved_contexts": contexts, "response": response},
            "answer_correctness": {"user_input": q["query"], "response": response, "reference": ref_answer},
        }[metric]
        async with sem:
            try:
                return float((await metrics[metric].ascore(**kwargs)).value)
            except Exception as e:  # one bad judge call should not sink the run
                print(f"  ! {metric} {q['qid']}: {type(e).__name__}: {str(e)[:120]}")
                return float("nan")

    needs_answers = {"faithfulness", "answer_correctness"} & set(metrics)
    ref_answers: dict[str, str] = {}
    if needs_answers:
        refs = await asyncio.gather(*(answer(q["query"], [texts[q["source_job_id"]]]) for q in queries))
        ref_answers = {q["qid"]: a for q, a in zip(queries, refs)}
        answers.save()

    async def one(cfg: str, q: dict) -> dict:
        contexts = [texts[j] for j in runs[q["qid"]][cfg][:K] if j in texts]
        response = await answer(q["query"], contexts) if needs_answers else ""
        vals = await asyncio.gather(*(score(m, q, contexts, response, ref_answers.get(q["qid"], ""))
                                      for m in metrics))
        return {"config": cfg, "qid": q["qid"], **dict(zip(metrics, vals))}

    rows = []
    for cfg in configs:
        rows += await asyncio.gather(*(one(cfg, q) for q in queries))
        answers.save()
        print(f"  scored {cfg}", flush=True)

    out = DATA_DIR / "ragas_scores.jsonl"
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    (DATA_DIR / "ragas_reference_answers.json").write_text(json.dumps(ref_answers, indent=1, ensure_ascii=False))

    names = list(metrics)
    by_cfg = {c: [r for r in rows if r["config"] == c] for c in configs}

    def mean(c, m):
        v = [r[m] for r in by_cfg[c] if not math.isnan(r[m])]
        return sum(v) / len(v) if v else float("nan")

    table = [f"| Configuration | {' | '.join(names)} |", "|---|" + "---|" * len(names)]
    for c in configs:
        table.append(f"| {c} | " + " | ".join(f"{mean(c, m):.3f}" for m in names) + " |")

    diffs = []
    if BEST in by_cfg:
        diffs = [f"\nPaired bootstrap, {BEST} minus other (mean [95% CI]):\n",
                 f"| vs | {' | '.join(names)} |", "|---|" + "---|" * len(names)]
        for c in configs:
            if c == BEST:
                continue
            cells = []
            for m in names:
                mu, lo, hi = bootstrap_diff([r[m] for r in by_cfg[BEST]], [r[m] for r in by_cfg[c]])
                cells.append(f"{mu:+.3f} [{lo:+.3f}, {hi:+.3f}]")
            diffs.append(f"| {c} | " + " | ".join(cells) + " |")

    n_nan = sum(math.isnan(r[m]) for r in rows for m in names)
    report = (f"Ragas on the Job Search Evaluation Set: {len(queries)} queries, top {K} contexts, "
              f"judge + generator gpt-4o-mini, {n_nan}/{len(rows) * len(names)} judge calls failed (NaN)\n\n"
              + "\n".join(table) + "\n" + "\n".join(diffs))
    print(report)
    (DATA_DIR / "ragas_table.md").write_text(report + "\n")
    print(f"\nper-query scores -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=DEFAULT_CONFIGS)
    ap.add_argument("--metrics", nargs="+", default=list(METRICS), choices=METRICS)
    ap.add_argument("--limit", type=int, help="only the first N queries (smoke test)")
    ap.add_argument("--concurrency", type=int, default=8)
    a = ap.parse_args()
    asyncio.run(main(a.configs, a.metrics, a.limit, a.concurrency))
