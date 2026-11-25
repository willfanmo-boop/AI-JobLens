"""Generate the Job Search Evaluation Set.

One query per sampled Job Posting, written by an LLM from the RAW Job Description
(not the denoised Chunk, which would favour the new pipeline). The prompt asks for
job-seeker phrasing so the set does not over-reward exact keyword (sparse) matches.
Relevant = the source posting plus any posting with the same title + company.

    uv run python -m eval.gen_job_queries --n 50
Then hand-review ~20% (eval/data/job_search_review.md) and delete bad lines from
eval/data/job_search.jsonl.
"""
# =============================================================================
# 中文说明：生成「职位搜索评测集」(Job Search Evaluation Set)
#
# 【为什么需要它】
#   要比较不同检索方案（老的 Chroma、新的 Milvus dense / sparse / hybrid）谁更好，
#   需要一批“查询 -> 正确答案”的标注数据。手工标注太慢，所以用 LLM 自动生成。
#
# 【生成思路】（反向构造）
#   1. 从数据库随机抽 N 个职位；
#   2. 让 LLM 扮演求职者，读这个职位描述，写一句“我会怎么搜这种工作”；
#   3. 这个职位本身（以及同标题+同公司的重复帖）就是这条查询的“正确答案”。
#
# 【几个刻意的设计】
#   - 用「原始」职位描述生成查询，而不是新流水线去噪后的 Chunk：
#     否则查询会天然更像新流水线的数据，评测结果会偏向新方案（不公平）。
#   - Prompt 要求“用自己的话描述”，不要照抄原文：
#     否则查询和原文关键词高度重合，会过度奖励关键词匹配（sparse 检索）。
#   - 生成后需要人工抽查约 20%，把质量差的查询从 jsonl 里删掉。
#
# 【运行方式】
#   uv run python -m eval.gen_job_queries --n 50
# =============================================================================
import argparse
import asyncio
import random

from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from eval.common import DATA_DIR, JOB_SEARCH_SET, load_jobs_async, norm_key, write_jsonl

# 发给 LLM 的提示词模板。{title} 和 {description} 会被替换成真实职位的标题和描述。
# 规则要点：
#   - 8~20 个词，口语化，像真人打字；
#   - 提到职位类型 + 1~3 个有区分度的点（技能、领域、级别、工作类型）；
#   - 技术名词保留原样（Python、Kubernetes），其它内容必须换种说法；
#   - 不能提公司名、地点、薪资（这些交给过滤器，不是语义检索要测的）。
PROMPT = """You are a job seeker using a job-search chat assistant. Below is a job posting.
Write the message you would type to find THIS kind of job.

Rules:
- 8 to 20 words, natural and casual, like a real person typing.
- Mention the type of role and 1-3 concrete things that make this posting distinctive
  (key skills, domain, seniority, kind of work).
- Keep technology / tool names as they are (people type "Python", "Kubernetes"),
  but describe everything else IN YOUR OWN WORDS. Do not copy phrases from the posting.
- Do NOT mention the company name, the location, or salary.

Job posting:
Title: {title}
{description}
"""


# LLM 结构化输出的格式：只有一个字段 query（求职者会输入的那句话）。
# 配合 with_structured_output 使用，保证 LLM 返回的一定是这个格式，不用自己解析文本。
# 注意：这里故意用 # 注释而不是 docstring —— pydantic 会把类的 docstring 当作
#      JSON Schema 的 description 发给 LLM，写成 docstring 会改变 LLM 的输入。
class _Query(BaseModel):
    query: str = Field(description="The job seeker's message.")


async def generate(n: int, seed: int) -> None:
    """生成 n 条查询并写入 eval/data/job_search.jsonl，同时生成人工抽查清单。
    seed 是随机种子：相同的 seed 每次抽到同样的职位，保证结果可复现。"""
    # ---- 1. 准备数据 -----------------------------------------------------------
    df = await load_jobs_async()
    # 只保留描述长度 > 300 字符的职位：描述太短，LLM 写不出有区分度的查询
    df = df[df.description.str.len() > 300].copy()
    # 给每行计算去重 key（规范化后的 标题+公司）
    df["key"] = [norm_key(t, c) for t, c in zip(df.title, df.company)]

    # one candidate per distinct job, sampled with a fixed seed
    # 每个“不同的职位”只保留一条作为候选，再用固定种子随机抽样 n 条
    # （如果总数不足 n，就全取）
    distinct = df.drop_duplicates("key")
    sample = distinct.sample(n=min(n, len(distinct)), random_state=seed)

    # groups：key -> 该 key 下所有职位 id 的排序列表
    # 例如 ("backend engineer", "acme") -> [12, 87]（同一职位在两个网站各发了一次）
    # 这就是每条查询的“正确答案集合”（relevant_job_ids）
    groups = df.groupby("key").id.apply(lambda s: sorted(int(x) for x in s)).to_dict()

    # ---- 2. 调用 LLM 生成查询 ---------------------------------------------------
    # temperature=0.7：让措辞有一定多样性，更像不同真人的说法
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.7).with_structured_output(_Query)
    # 信号量：最多同时 8 个请求并发，避免触发 OpenAI 的限流
    sem = asyncio.Semaphore(8)

    async def one(row):
        """为单个职位生成一条评测记录。"""
        async with sem:
            # 描述截断到前 6000 字符，控制 token 消耗
            out = await llm.ainvoke(PROMPT.format(title=row.title, description=row.description[:6000]))
        return {
            "qid": f"js-{int(row.id)}",            # 查询 id，js = job search
            "query": out.query.strip(),             # LLM 生成的查询文本
            "source_job_id": int(row.id),           # 生成这条查询所依据的职位 id
            "relevant_job_ids": groups[row.key],    # 正确答案：源职位 + 所有重复帖
            "title": row.title,                     # 以下两项仅供人工查看，评测不用
            "company": row.company,
        }

    # 并发执行所有职位的生成任务（受上面信号量限制，实际最多 8 个同时跑）
    rows = await asyncio.gather(*(one(r) for r in sample.itertuples()))
    write_jsonl(JOB_SEARCH_SET, rows)

    # ---- 3. 生成人工抽查清单 ----------------------------------------------------
    # 随机抽约 20%（至少 1 条）写成 Markdown 复选框清单，方便人工逐条检查。
    # 用 random.Random(seed) 而不是全局 random：同样保证可复现，且不影响全局随机状态。
    review = random.Random(seed).sample(rows, k=max(1, len(rows) // 5))
    lines = ["# Job Search Evaluation Set: manual review sample (~20%)", "",
             "For each query: would a job seeker typing this reasonably expect this posting?",
             "Delete the line from job_search.jsonl if not (too vague, copies the posting, wrong role).", ""]
    for r in review:
        lines += [f"- [ ] `{r['qid']}` **{r['query']}**", f"  - source: {r['title']} @ {r['company']}"]
    (DATA_DIR / "job_search_review.md").write_text("\n".join(lines) + "\n")
    print(f"wrote {len(rows)} queries to {JOB_SEARCH_SET}; review sample of {len(review)}")


if __name__ == "__main__":
    # 命令行参数：
    #   --n     要生成多少条查询（默认 50）
    #   --seed  随机种子（默认 42），改它会抽到不同的职位
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    asyncio.run(generate(a.n, a.seed))
