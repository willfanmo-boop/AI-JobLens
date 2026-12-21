"""市场分析链路：用户问题 -> 固定统计 -> 文本结果，再交给回答模型组织语言。

规划模型只负责填写 MarketQuery（统计操作和参数），不直接编写 Pandas 代码；
实际数字由 core/market/stats.py 的确定性函数计算。若问题无法映射到固定操作，
才回退到旧的 Pandas DataFrame Agent（它会生成并执行代码）。
"""
from __future__ import annotations

import asyncio
import logging
import time
from datetime import date
from typing import Literal

import pandas as pd
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from core.logging_config import truncate
from core.market import skills as skill_vocab
from core.market.stats import EXPIRY_DAYS, BreakdownField, JobFilter, Operation, prepare, run

logger = logging.getLogger(__name__)

PLANNER_MODEL = "gpt-4o-mini"


class _Op(BaseModel):
    # op 决定后续使用哪一个确定性统计函数；unsupported 才会走 Pandas fallback。
    op: Operation | Literal["unsupported"] = Field(description=(
        "count: how many postings match. "
        "top_skills: most frequently mentioned skills (set compare_by to compare groups). "
        "skill_share: how many / what share of postings mention specific skills (put them in measure_skills). "
        "breakdown: postings per city / company / level / remote / job type / source. "
        "trend: postings over time. "
        "salary: salary ranges. "
        "unsupported: none of the above can answer the question."))


class MarketQuery(JobFilter, _Op):
    """LLM 输出的完整统计请求：统计操作和职位过滤条件放在同一层。"""
    measure_skills: list[str] = Field(default_factory=list, description="skill_share only: the skills to measure")
    by: BreakdownField | None = Field(None, description="breakdown only: what to group postings by")
    compare_by: BreakdownField | None = Field(None, description="top_skills only: compare skills across groups")
    n: int = Field(10, description="top_skills / breakdown: how many rows")
    category: Literal[tuple(skill_vocab.CATEGORIES)] | None = Field(  # type: ignore[valid-type]
        None, description="top_skills only: restrict to one skill category")
    freq: Literal["week", "month"] = Field("month", description="trend only: 'week' if the user says weekly / per week")

    def job_filter(self) -> JobFilter:
        # 只提取 JobFilter 定义的字段，避免统计专用字段传入过滤器。
        return JobFilter(**self.model_dump(include=set(JobFilter.model_fields)))


PLANNER_PROMPT = f"""Turn the user's job-market question into ONE statistics query over the job postings.

Filter fields narrow WHICH postings are counted, for EVERY op (skill_share and breakdown too).
Always set them when the question names a role, level, location, remote status, company or job type:
- a role or kind of job, including when it is only an adjective ("SRE postings", "mobile roles",
  "QA ads") -> title_keywords, with synonyms:
  "ML jobs" -> ["machine learning", "ml ", "ai engineer"], "backend developers" -> ["backend", "back-end", "back end"]
- "in Toronto" -> location="Toronto"; "remote" -> is_remote=true; "onsite" -> is_remote=false
- require_skills keeps only postings that mention those skills ("what else do Python jobs ask for").
  To MEASURE how common skills are, use op=skill_share with measure_skills instead.
- op=skill_share ONLY when the user names the specific skills to measure. Open questions
  ("what skills / tools / tech does X need", "what else do they ask for") are op=top_skills.
- include_expired=true ONLY if the user asks about history, trends, all-time, total ever or past postings.
  By default only postings from the last {EXPIRY_DAYS} days count.

Examples:
- "How many jobs need Python?" -> op=skill_share, measure_skills=["Python"]
- "Top skills for data engineers" -> op=top_skills, title_keywords=["data engineer"]
- "Which cloud platforms do ML jobs in Toronto mention?" -> op=top_skills, category="cloud",
  title_keywords=["machine learning", "ml ", "ai engineer"], location="Toronto"
- "Do remote jobs ask for different skills than onsite ones?" -> op=top_skills, compare_by="is_remote"
- "How many jobs have we seen in total, all time?" -> op=count, include_expired=true
- "Which companies hire the most juniors?" -> op=breakdown, by="company", level="entry"
- "Is Go or Rust more common in senior roles?" -> op=skill_share, measure_skills=["Go", "Rust"], level="senior"
- "Where are most of the jobs?" -> op=breakdown, by="city"
Any "which X has the most / top X / most common X" over cities, companies, levels, job types or
sources is a breakdown, not a count. "Which skill / language / framework / cloud / tool / database ..."
is top_skills (with category), never a breakdown.

Skill categories (top_skills `category`):
{chr(10).join(f"- {k}: {v}" for k, v in skill_vocab.CATEGORY_HELP.items())}
Use op=unsupported only if no operation can compute the answer (e.g. summaries of text, specific listings).

Question: {{question}}"""


class _Cache:
    """缓存预处理后的职位 DataFrame，最多每 TTL 秒重新加载一次。"""
    TTL = 300

    def __init__(self):
        self.df: pd.DataFrame | None = None
        self.loaded = 0.0

    async def get(self) -> pd.DataFrame:
        # 技能抽取是准备数据中较慢的步骤，因此在短时间内复用同一份 DataFrame。
        if self.df is None or time.monotonic() - self.loaded > self.TTL or self.df.attrs["as_of"] != date.today():
            from db.crud import jobs_to_dataframe
            raw = await jobs_to_dataframe()
            self.df = await asyncio.to_thread(prepare, raw) if not raw.empty else raw
            self.loaded = time.monotonic()
        return self.df


_cache = _Cache()


async def plan(question: str) -> MarketQuery:
    # temperature=0 让相同问题尽量得到稳定的操作和过滤参数。
    llm = ChatOpenAI(model=PLANNER_MODEL, temperature=0).with_structured_output(MarketQuery, method="function_calling")
    return await llm.ainvoke(PLANNER_PROMPT.format(question=question))


async def answer_market_question(question: str) -> str:
    # 这是 pandas_job_retriever 的入口：先准备数据，再规划操作，最后执行统计。
    df = await _cache.get()
    if df.empty:
        return "No job data available. Use POST /jobs/fetch to load jobs first."
    q = await plan(question)
    # 记录规划结果，方便排查“问题理解错误”与“统计执行错误”的区别。
    logger.info("market query: %s", q.model_dump_json(exclude_defaults=True))
    if q.op == "unsupported":
        # 固定统计覆盖不了开放式问题时，才允许使用可执行 Pandas Agent。
        return await _pandas_fallback(df, question)
    result = run(df, q.op, q.job_filter(), n=q.n, category=q.category, skills=q.measure_skills, by=q.by,
                 compare_by=q.compare_by, freq=q.freq)
    return (f"Computed by fixed statistic `{q.op}`. When answering, state the scope below "
            f"(number of postings and whether expired postings are included).\n\n{result.to_text()}")


async def _pandas_fallback(df: pd.DataFrame, question: str) -> str:
    # fallback 只接收当前职位表的分析视图，并隐藏技能抽取等内部字段。
    from langchain_experimental.agents.agent_toolkits import create_pandas_dataframe_agent

    logger.info("market question not covered by fixed statistics, using pandas agent: %r", truncate(question))
    logger.debug("market question in full: %r", question)
    view = df.drop(columns=["skills", "chunk_text", "index_error", "index_status", "indexed_at",
                            "extraction_method"], errors="ignore")
    prefix = ("You answer ONLY from this DataFrame of scraped job postings: always run pandas code on `df` "
              "and base every statement on its output; never answer from general knowledge. If the data "
              "cannot answer the question, say so. "
              f"Rows with is_expired=True are postings older than {EXPIRY_DAYS} days. Exclude them unless "
              "the question asks about history or trends, and say which postings were counted.")
    # 该 Agent 可以生成并执行 Pandas 代码，因此 prompt 明确要求所有结论必须来自 df。
    agent = create_pandas_dataframe_agent(
        ChatOpenAI(temperature=0, model=PLANNER_MODEL), view, prefix=prefix,
        verbose=False, agent_type="openai-tools", allow_dangerous_code=True,
    )
    response = await asyncio.to_thread(agent.invoke, question)
    return "Computed by the pandas agent fallback (no fixed statistic covers this question).\n\n" + response["output"]
