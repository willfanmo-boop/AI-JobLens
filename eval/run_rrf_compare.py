"""WeightedRanker vs RRFRanker on the Job Search Evaluation Set.

Same frozen snapshot, same 50 queries, same per-leg candidate limit as
eval.run_job_search; only the fusion step differs.

    uv run python -m eval.run_rrf_compare
"""
# =============================================================================
# 中文说明：对比两种融合方式
#   WeightedRanker：把 dense / sparse 两路的分数各自 arctan 归一化后按权重加权求和
#                   —— 用的是“分数大小”，分差大的结果影响更大
#   RRFRanker     ：只看每路里的“排名”，score = Σ 1 / (k + rank)
#                   —— 不看分数，k 越小越偏向两路各自排第一的结果，k 越大越平均
# 输出：Hit@5 / Hit@10 / MRR@10、相对线上配置的 MRR 配对 bootstrap，
#      以及 top-5 和线上配置的重合度（聊天时真正交给 LLM 的就是 top-5）
# =============================================================================
import json
import random

from pymilvus import RRFRanker, WeightedRanker

from core.embedding import BGEM3Embedder
from core.retrieval_config import load_retrieval_config
from core.vectorstore.milvus import get_client, hybrid_search
from eval.common import DATA_DIR, JOB_SEARCH_SET, read_jsonl
from eval.run_job_search import SNAPSHOT_COLLECTION, K, score

RRF_KS = [10, 30, 60, 100]
# 与 hybrid_search 的默认值一致：max(limit * 4, 20)，两种融合拿到的候选集完全相同
CANDIDATES = max(K * 4, 20)


def bootstrap_diff(a: list[float], b: list[float], n: int = 5000, seed: int = 0) -> tuple[float, float, float]:
    """Paired bootstrap of mean(a - b): (mean, 2.5%, 97.5%)."""
    d = [x - y for x, y in zip(a, b)]
    rng = random.Random(seed)
    means = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(n))
    return sum(d) / len(d), means[int(0.025 * n)], means[int(0.975 * n)]


def main() -> None:
    queries = read_jsonl(JOB_SEARCH_SET)
    client = get_client()
    client.load_collection(SNAPSHOT_COLLECTION)
    embedder = BGEM3Embedder()
    q_emb = dict(zip([q["qid"] for q in queries], embedder.embed([q["query"] for q in queries])))

    w = load_retrieval_config()["job_search"].weights
    prod = f"weighted {w[0]}/{w[1]} (prod)"
    rankers = {prod: WeightedRanker(w[0], w[1], norm_score=True)}
    rankers.update({f"rrf k={k}": RRFRanker(k) for k in RRF_KS})

    runs: dict[str, dict[str, list[int]]] = {}
    rr: dict[str, list[float]] = {}
    rows = {}
    for name, ranker in rankers.items():
        runs[name], rr[name] = {}, []
        h5 = h10 = 0
        for q in queries:
            ranked = [int(h.id) for h in hybrid_search(client, SNAPSHOT_COLLECTION, q_emb[q["qid"]], w, limit=K,
                                                       output_fields=[], candidate_limit=CANDIDATES, ranker=ranker)]
            runs[name][q["qid"]] = ranked
            a, b, r = score(ranked, set(q["relevant_job_ids"]))
            h5, h10 = h5 + a, h10 + b
            rr[name].append(r)
        n = len(queries)
        rows[name] = (h5 / n, h10 / n, sum(rr[name]) / n)

    lines = [f"Job Search Evaluation Set: {len(queries)} queries, {K=}, {CANDIDATES} candidates per leg\n",
             "| Configuration | Hit@5 | Hit@10 | MRR@10 | MRR Δ vs prod [95% CI] "
             "| top-5 overlap with prod | same top-1 |",
             "|---|---|---|---|---|---|---|"]
    for name, (h5, h10, mrr) in rows.items():
        if name == prod:
            delta, overlap, top1 = "–", "–", "–"
        else:
            mu, lo, hi = bootstrap_diff(rr[name], rr[prod])
            delta = f"{mu:+.3f} [{lo:+.3f}, {hi:+.3f}]"
            ov = [len(set(runs[name][q][:5]) & set(runs[prod][q][:5])) / 5 for q in runs[prod]]
            overlap = f"{sum(ov) / len(ov):.2f}"
            top1 = f"{sum(runs[name][q][0] == runs[prod][q][0] for q in runs[prod]) / len(queries):.2f}"
        lines.append(f"| {name} | {h5:.2f} | {h10:.2f} | {mrr:.3f} | {delta} | {overlap} | {top1} |")

    # 哪些问题上两者的正确职位排名不同：方便看 bad case
    rank_of = lambda ranked, rel: next((i + 1 for i, j in enumerate(ranked) if j in rel), None)
    best_rrf = max((k for k in rows if k.startswith("rrf")), key=lambda k: rows[k][2])
    changed = []
    for q in queries:
        rel = set(q["relevant_job_ids"])
        a, b = rank_of(runs[prod][q["qid"]], rel), rank_of(runs[best_rrf][q["qid"]], rel)
        if a != b:
            changed.append(f"- {q['qid']}: prod rank {a or '>10'} → {best_rrf} rank {b or '>10'}  ({q['query'][:80]})")
    lines += [f"\nQueries where the relevant job's rank differs ({prod} vs {best_rrf}): {len(changed)}/{len(queries)}",
              *changed]

    report = "\n".join(lines)
    print(report)
    (DATA_DIR / "rrf_compare_runs.json").write_text(json.dumps(runs, indent=1))
    (DATA_DIR / "rrf_compare_table.md").write_text(report + "\n")


if __name__ == "__main__":
    main()
