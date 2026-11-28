"""Phase 2.6: Resume Match weights, by pooling + LLM relevance judgments + nDCG@10.

Query = the whole Synthetic Resume as MinerU parsed it, contact details stripped
(what Resume Match will send, ADR 0001). Searched over the frozen eval_job_postings
snapshot (797 Job Postings), one ranking per configuration.

Pooling: the union of every configuration's top 10 per resume is judged once by an
LLM on a 0/1/2 scale; a posting outside the pool counts as 0 (standard TREC pooling,
which slightly favours the pooled systems, i.e. all of them equally).

  2  strong fit: the candidate could credibly apply (role family, seniority and core skills match)
  1  partial: related role or overlapping skills, but clearly different focus or seniority
  0  not a fit

Judgments are cached in eval/data/resume_match_judgments.jsonl; a 20-pair sample for
manual review goes to eval/data/resume_match_review.md.

    uv run python -m eval.run_resume_match
"""
import asyncio
import json
import math
import random

from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from core.embedding import BGEM3Embedder
from core.ingest.resume_markdown import strip_contact
from core.vectorstore.milvus import get_client
from eval.common import DATA_DIR, read_jsonl
from eval.gen_resumes import RESUME_DIR
from eval.run_job_search import GRID, SNAPSHOT_COLLECTION, _hybrid, _single_leg

K = 10
# whole-resume queries are long, so the dense-heavy end of the grid is extended
RM_GRID = GRID + [(0.8, 0.2), (0.9, 0.1)]
JUDGE_MODEL = "gpt-4o-mini"
JUDGMENTS = DATA_DIR / "resume_match_judgments.jsonl"

JUDGE_PROMPT = """You are screening job postings for a candidate. Rate how well the posting fits
the candidate's resume.

2 = strong fit: the candidate could credibly apply (same role family, seniority within
    about one level, most core skills match)
1 = partial fit: related role or clearly overlapping skills, but a different focus,
    domain or seniority
0 = not a fit

Resume:
{resume}

Job posting:
{job}
"""


class Judgment(BaseModel):
    reason: str = Field(description="one sentence")
    score: int = Field(description="0, 1 or 2")


def ndcg(ranked: list[str], rel: dict[str, int], k: int = K) -> float:
    dcg = sum((2 ** rel.get(j, 0) - 1) / math.log2(i + 2) for i, j in enumerate(ranked[:k]))
    ideal = sorted(rel.values(), reverse=True)[:k]
    idcg = sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(ideal))
    return dcg / idcg if idcg else 0.0


def bootstrap(a: list[float], b: list[float], n: int = 4000, seed: int = 0) -> tuple[float, float, float]:
    d = [x - y for x, y in zip(a, b)]
    rng = random.Random(seed)
    means = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(n))
    return sum(d) / len(d), means[int(0.025 * n)], means[int(0.975 * n)]


async def main() -> None:
    resumes = []
    for p in sorted(RESUME_DIR.glob("*.json")):
        t = json.loads(p.read_text())
        md = (RESUME_DIR / f"{t['id']}.mineru.md").read_text()  # from validate_resume_parsing
        resumes.append({"id": t["id"], "persona": t["persona"], "query": strip_contact(md)})

    client = get_client()
    client.load_collection(SNAPSHOT_COLLECTION)
    embedder = BGEM3Embedder()
    q_emb = dict(zip([r["id"] for r in resumes], embedder.embed([r["query"] for r in resumes])))

    configs = {"dense only": lambda e: _single_leg(client, SNAPSHOT_COLLECTION, e, "dense", K),
               "sparse only": lambda e: _single_leg(client, SNAPSHOT_COLLECTION, e, "sparse", K)}
    for w in RM_GRID:
        configs[f"hybrid {w[0]}/{w[1]}"] = (lambda w: lambda e: _hybrid(client, SNAPSHOT_COLLECTION, e, w, K))(w)
    runs = {rid: {name: [str(j) for j in fn(q_emb[rid])] for name, fn in configs.items()} for rid in q_emb}

    texts = {}
    pool_ids = sorted({j for r in runs.values() for ranking in r.values() for j in ranking}, key=int)
    for row in client.query(SNAPSHOT_COLLECTION, filter="job_id in {ids}", filter_params={"ids": pool_ids},
                            output_fields=["job_id", "text"]):
        texts[row["job_id"]] = row["text"]

    cached = {(j["resume"], j["job_id"]): j for j in (read_jsonl(JUDGMENTS) if JUDGMENTS.exists() else [])}
    todo = sorted({(rid, j) for rid, r in runs.items() for ranking in r.values() for j in ranking} - set(cached))
    print(f"pool: {len(cached) + len(todo)} (resume, job) pairs, {len(todo)} to judge")
    llm = ChatOpenAI(model=JUDGE_MODEL, temperature=0).with_structured_output(Judgment)
    sem = asyncio.Semaphore(8)
    by_id = {r["id"]: r for r in resumes}

    async def judge(rid, jid):
        async with sem:
            out = await llm.ainvoke(JUDGE_PROMPT.format(resume=by_id[rid]["query"][:6000], job=texts[jid][:4000]))
        return {"resume": rid, "job_id": jid, "score": max(0, min(2, out.score)), "reason": out.reason}

    new = await asyncio.gather(*(judge(rid, jid) for rid, jid in todo))
    cached.update({(j["resume"], j["job_id"]): j for j in new})
    JUDGMENTS.write_text("".join(json.dumps(j) + "\n" for j in cached.values()))

    rel = {rid: {jid: j["score"] for (r, jid), j in cached.items() if r == rid} for rid in runs}
    scores = {name: [ndcg(runs[rid][name], rel[rid]) for rid in runs] for name in configs}
    p10 = {name: [sum(rel[rid].get(j, 0) >= 1 for j in runs[rid][name]) / K for rid in runs] for name in configs}
    strong = {name: [sum(rel[rid].get(j, 0) == 2 for j in runs[rid][name][:5]) for rid in runs] for name in configs}

    best = max(configs, key=lambda n: sum(scores[n]))
    lines = [f"Resume Match: {len(runs)} Synthetic Resumes, pool of {len(cached)} judged pairs, judge {JUDGE_MODEL}", "",
             "| Configuration | nDCG@10 | P@10 (score≥1) | strong fits in top 5 |", "|---|---|---|---|"]
    for n in configs:
        mark = " **← best**" if n == best else ""
        lines.append(f"| {n}{mark} | {sum(scores[n]) / len(runs):.3f} | {sum(p10[n]) / len(runs):.2f} | "
                     f"{sum(strong[n]) / len(runs):.1f} |")
    lines += ["", f"Paired bootstrap of nDCG@10, {best} minus other (mean [95% CI]):", "",
              "| vs | Δ nDCG@10 |", "|---|---|"]
    for n in configs:
        if n != best:
            mu, lo, hi = bootstrap(scores[best], scores[n])
            lines.append(f"| {n} | {mu:+.3f} [{lo:+.3f}, {hi:+.3f}] |")
    lines += ["", "Per resume (nDCG@10 of the best configuration, judged pairs with score 2 / 1 / 0):", ""]
    for i, rid in enumerate(runs):
        c = [sum(v == s for v in rel[rid].values()) for s in (2, 1, 0)]
        lines.append(f"- {rid}: {scores[best][i]:.3f}  ({c[0]} / {c[1]} / {c[2]})")
    report = "\n".join(lines)
    print(report)
    (DATA_DIR / "resume_match_table.md").write_text(report + "\n")
    (DATA_DIR / "resume_match_runs.json").write_text(json.dumps(runs, indent=1))

    sample = random.Random(0).sample(sorted(cached.values(), key=lambda j: (j["resume"], int(j["job_id"]))), k=20)
    review = ["# Resume Match judgments: manual review sample", "",
              "Tick if you agree with the score (2 strong / 1 partial / 0 not a fit).", ""]
    for j in sample:
        title = texts[j["job_id"]].splitlines()[0]
        review.append(f"- [ ] **{j['resume']}** × job {j['job_id']} ({title}) → **{j['score']}**: {j['reason']}")
    (DATA_DIR / "resume_match_review.md").write_text("\n".join(review) + "\n")
    client.close()


if __name__ == "__main__":
    asyncio.run(main())
