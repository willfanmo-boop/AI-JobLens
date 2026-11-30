"""#8: Target Role conformance in Resume Match, and the candidate pool size N (ADR 0004).

Each Synthetic Resume is paired with two Target Role questions (gpt-4o-mini, cached in
eval/data/target_role_questions.jsonl): one for its own role family and one for a
plausible adjacent role. Every question is run on the frozen eval_job_postings snapshot
the way Resume Match runs it (core/graph/graph.py), for each N:

  pool   hybrid search on the Target Role text, Job Search weights, top N ids
  rank   whole-Resume hybrid search, Resume Match weights, k = 10, restricted to the pool
         by the production filter builder (`job_id in {job_ids}`)

plus "no pool", Resume Match without a Target Role, as the reference. Measures:

  Role conformance  share of the top 10 that an LLM judge says belongs to the Target Role
                    (cached in eval/data/target_role_judgments.jsonl)
  nDCG@10           from the 0/1/2 Resume fit judgments of eval/run_resume_match.py; every
                    newly retrieved posting is judged with the same prompt and added to that
                    cache. The ideal ranking is the question's judging set: every posting in
                    the top 10 of any of its configurations.
  nDCG@10 in role   the same, but a posting outside the Target Role gains 0: fit to the
                    Resume among the results the Target Role allows

A ranked posting without a judgment raises Unjudged instead of counting as 0. Writes
eval/data/target_role_table.md and _runs.json; hand-review samples go to
eval/data/target_role_review.md.

    uv run python -m eval.run_target_role [--regen-questions]
"""
import argparse
import asyncio
import json
import random

from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from core.embedding import BGEM3Embedder
from core.graph.filters import JobFilters, to_milvus_filter
from core.ingest.resume_markdown import resume_match_query, strip_contact
from core.retrieval_config import load_retrieval_config
from core.vectorstore.milvus import get_client, hybrid_search
from eval.common import DATA_DIR, read_jsonl, write_jsonl
from eval.gen_resumes import RESUME_DIR
from eval.run_job_search import SNAPSHOT_COLLECTION
from eval.run_resume_match import JUDGE_MODEL, JUDGE_PROMPT, JUDGMENTS, K, Judgment, bootstrap, ndcg

POOL_SIZES = (30, 50, 100)
NO_POOL = "no pool"
QUESTIONS = DATA_DIR / "target_role_questions.jsonl"
ROLE_JUDGMENTS = DATA_DIR / "target_role_judgments.jsonl"

QUESTION_PROMPT = """Here is a candidate's resume. Write two chat questions this candidate could
send to a job assistant, each asking for jobs that match their resume within one kind of role
(a Target Role):

1. "own": the role family the resume itself is in.
2. "adjacent": a different but plausible role for this background, one they could credibly
   move into (e.g. a backend engineer asking for platform engineering, a data analyst asking for
   data engineering).

The Target Role is a short kind of role such as "data engineering" or "mobile development":
not a skill list, not a seniority level, not a location. The question must name it and ask to
match the resume, e.g. "Can you find data engineering jobs that fit my resume?". Do not add
locations, remote or seniority constraints.

Resume:
{resume}
"""

ROLE_PROMPT = """Does this job posting belong to the Target Role "{role}"?

It belongs when the main work of the job is that kind of role, whatever its title says (for
"data engineering", an Analytics Engineer or ETL Developer posting belongs). Seniority does not
matter. A posting whose main work is a different kind of role does not belong, even if it uses
some of the same tools.

Job posting:
{job}
"""


class TargetRoleQuestion(BaseModel):
    kind: str = Field(description='"own" or "adjacent"')
    question: str
    target_role: str = Field(description="the Target Role the question names, a few words")


class QuestionPair(BaseModel):
    questions: list[TargetRoleQuestion]


class RoleJudgment(BaseModel):
    reason: str = Field(description="one sentence")
    belongs: bool


class Unjudged(Exception):
    """A ranked posting has no judgment; scoring it 0 would bias the measure low."""


def _require_judged(ranked: list[str], judged: dict, k: int) -> None:
    if missing := [j for j in ranked[:k] if j not in judged]:
        raise Unjudged(f"unjudged postings in the top {k}: {missing}")


def role_conformance(ranked: list[str], belongs: dict[str, bool], k: int = K) -> float:
    """Share of the top k that the judge says belongs to the Target Role."""
    _require_judged(ranked, belongs, k)
    top = ranked[:k]
    return sum(belongs[j] for j in top) / len(top) if top else 0.0


def strict_ndcg(ranked: list[str], rel: dict[str, int], k: int = K) -> float:
    """nDCG@k over the 0/1/2 Resume fit judgments; the ideal ranking is every judged
    posting in `rel`."""
    _require_judged(ranked, rel, k)
    return ndcg(ranked, rel, k)


async def _questions(resumes: dict[str, dict], regen: bool) -> list[dict]:
    if QUESTIONS.exists() and not regen:
        return read_jsonl(QUESTIONS)
    llm = ChatOpenAI(model=JUDGE_MODEL, temperature=0).with_structured_output(QuestionPair)
    outs = await asyncio.gather(*(llm.ainvoke(QUESTION_PROMPT.format(resume=r["judge_text"][:6000]))
                                  for r in resumes.values()))
    rows = []
    for rid, out in zip(resumes, outs):
        for q in out.questions[:2]:
            rows.append({"qid": f"{rid}/{q.kind}", "resume": rid, "kind": q.kind,
                         "question": q.question, "target_role": q.target_role.strip().lower()})
    write_jsonl(QUESTIONS, rows)
    return rows


async def _judge_all(todo, prompt_for, schema, to_row, cache: dict, path) -> None:
    """Judge each key in `todo` once with gpt-4o-mini and append it to the JSONL cache."""
    if not todo:
        return
    llm = ChatOpenAI(model=JUDGE_MODEL, temperature=0).with_structured_output(schema)
    sem = asyncio.Semaphore(8)

    async def one(key):
        async with sem:
            return key, await llm.ainvoke(prompt_for(key))

    for key, out in await asyncio.gather(*(one(k) for k in todo)):
        cache[key] = to_row(key, out)
    write_jsonl(path, list(cache.values()))


async def main(regen_questions: bool) -> None:
    resumes = {}
    for p in sorted(RESUME_DIR.glob("*.json")):
        rid = json.loads(p.read_text())["id"]
        md = (RESUME_DIR / f"{rid}.mineru.md").read_text()  # from validate_resume_parsing
        # judge_text is what run_resume_match judged fit against, so its cache stays valid
        resumes[rid] = {"query": resume_match_query(md), "judge_text": strip_contact(md)}
    questions = await _questions(resumes, regen_questions)
    print(f"{len(questions)} Target Role questions over {len(resumes)} Synthetic Resumes")

    cfg = load_retrieval_config()
    pool_w, rm = cfg["job_search"].weights, cfg["resume_match"]
    client = get_client()
    client.load_collection(SNAPSHOT_COLLECTION)
    embedder = BGEM3Embedder()
    resume_emb = dict(zip(resumes, embedder.embed([r["query"] for r in resumes.values()])))
    roles = sorted({q["target_role"] for q in questions})
    role_emb = dict(zip(roles, embedder.embed(roles)))

    def rank(rid: str, pool: list[str] | None) -> list[str]:
        expr, params = to_milvus_filter(JobFilters(), 0, pool) if pool else (None, None)
        return [str(h.id) for h in hybrid_search(client, SNAPSHOT_COLLECTION, resume_emb[rid], rm.weights,
                                                 K, [], expr, params)]

    configs = [NO_POOL] + [f"N={n}" for n in POOL_SIZES]
    runs = {}
    for q in questions:
        runs[q["qid"]] = {NO_POOL: rank(q["resume"], None)}
        for n in POOL_SIZES:
            # a separate top-n search, as the graph makes it, not a prefix of the top 100
            pool = [str(h.id) for h in hybrid_search(client, SNAPSHOT_COLLECTION, role_emb[q["target_role"]],
                                                     pool_w, n, [])]
            runs[q["qid"]][f"N={n}"] = rank(q["resume"], pool)

    by_qid = {q["qid"]: q for q in questions}
    ranked_ids = sorted({j for r in runs.values() for ranking in r.values() for j in ranking}, key=int)
    texts = {row["job_id"]: row["text"] for row in client.query(
        SNAPSHOT_COLLECTION, filter="job_id in {ids}", filter_params={"ids": ranked_ids},
        output_fields=["job_id", "text"])}
    client.close()

    fit = {(j["resume"], j["job_id"]): j for j in (read_jsonl(JUDGMENTS) if JUDGMENTS.exists() else [])}
    fit_todo = sorted({(by_qid[qid]["resume"], j) for qid, r in runs.items() for ranking in r.values()
                       for j in ranking} - set(fit))
    role = {(j["target_role"], j["job_id"]): j
            for j in (read_jsonl(ROLE_JUDGMENTS) if ROLE_JUDGMENTS.exists() else [])}
    role_todo = sorted({(by_qid[qid]["target_role"], j) for qid, r in runs.items() for ranking in r.values()
                        for j in ranking} - set(role))
    print(f"to judge: {len(fit_todo)} Resume fit, {len(role_todo)} Role conformance")
    await _judge_all(
        fit_todo, lambda k: JUDGE_PROMPT.format(resume=resumes[k[0]]["judge_text"][:6000], job=texts[k[1]][:4000]),
        Judgment, lambda k, o: {"resume": k[0], "job_id": k[1], "score": max(0, min(2, o.score)),
                                "reason": o.reason}, fit, JUDGMENTS)
    await _judge_all(
        role_todo, lambda k: ROLE_PROMPT.format(role=k[0], job=texts[k[1]][:4000]),
        RoleJudgment, lambda k, o: {"target_role": k[0], "job_id": k[1], "belongs": o.belongs,
                                    "reason": o.reason}, role, ROLE_JUDGMENTS)

    conf, nd, nd_in = ({c: [] for c in configs} for _ in range(3))
    for qid, r in runs.items():
        q = by_qid[qid]
        # TREC-style judging set of this question (not the Target Role candidate pool)
        judged = {j for ranking in r.values() for j in ranking}
        rel = {j: fit[(q["resume"], j)]["score"] for j in judged}
        belongs = {j: role[(q["target_role"], j)]["belongs"] for j in judged}
        for c in configs:
            conf[c].append(role_conformance(r[c], belongs))
            nd[c].append(strict_ndcg(r[c], rel))
            nd_in[c].append(strict_ndcg(r[c], {j: g if belongs[j] else 0 for j, g in rel.items()}))

    n_q = len(questions)
    mean = lambda xs: sum(xs) / len(xs)
    lines = [f"Target Role in Resume Match: {n_q} questions over {len(resumes)} Synthetic Resumes, "
             f"judge {JUDGE_MODEL}, pool weights {pool_w[0]}/{pool_w[1]}, rank weights "
             f"{rm.weights[0]}/{rm.weights[1]}", "",
             "| Configuration | Role conformance | nDCG@10 | nDCG@10 in role | results shown |", "|---|---|---|---|---|"]
    for c in configs:
        shown = mean([len(runs[qid][c]) for qid in runs])
        lines.append(f"| {c} | {mean(conf[c]):.3f} | {mean(nd[c]):.3f} | {mean(nd_in[c]):.3f} | {shown:.1f} |")
    pool_cfgs = configs[1:]
    pairs = [(b, a) for i, a in enumerate(pool_cfgs) for b in pool_cfgs[i + 1:]] + [(c, NO_POOL) for c in pool_cfgs]
    lines += ["", "Paired bootstrap over questions, first minus second (mean [95% CI]):", "",
              "| Comparison | Δ Role conformance | Δ nDCG@10 | Δ nDCG@10 in role |", "|---|---|---|---|"]
    ci = lambda a, b: "{:+.3f} [{:+.3f}, {:+.3f}]".format(*bootstrap(a, b))
    for a, b in pairs:
        lines.append(f"| {a} − {b} | {ci(conf[a], conf[b])} | {ci(nd[a], nd[b])} | {ci(nd_in[a], nd_in[b])} |")
    lines += ["", "Per question (Role conformance / nDCG@10 for " + ", ".join(configs) + "):", ""]
    for i, qid in enumerate(runs):
        cells = "; ".join(f"{conf[c][i]:.1f} / {nd[c][i]:.2f}" for c in configs)
        lines.append(f"- {qid} ({by_qid[qid]['target_role']}): {cells}")
    report = "\n".join(lines)
    print(report)
    (DATA_DIR / "target_role_table.md").write_text(report + "\n")
    (DATA_DIR / "target_role_runs.json").write_text(json.dumps(runs, indent=1))

    review = ["# Target Role evaluation: manual review", "",
              "## Questions (all of them)", "", "Tick if the Target Role is a kind of role this question asks for "
              "and a plausible one for the resume.", ""]
    review += [f"- [ ] **{q['qid']}** → *{q['target_role']}*: {q['question']}" for q in questions]
    sample = random.Random(0).sample(sorted(role.values(), key=lambda j: (j["target_role"], int(j["job_id"]))),
                                     k=min(20, len(role)))
    review += ["", "## Role conformance judgments (20-pair sample)", "",
               "Tick if you agree whether the posting belongs to the Target Role.", ""]
    title = lambda jid: (texts.get(jid) or "?").splitlines()[0]
    review += [f"- [ ] *{j['target_role']}* × job {j['job_id']} ({title(j['job_id'])})"
               f" → **{'belongs' if j['belongs'] else 'does not belong'}**: {j['reason']}" for j in sample]
    (DATA_DIR / "target_role_review.md").write_text("\n".join(review) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--regen-questions", action="store_true", help="regenerate the cached question set")
    asyncio.run(main(ap.parse_args().regen_questions))
