"""市场分析使用的固定统计实现。

这里使用确定性的 Pandas 代码处理职位表：LLM 只选择操作并填写参数，
不会直接生成代码。每个结果都会说明统计范围（职位数量、是否包含过期职位和过滤条件）。

Operations:
  count        how many postings match
  top_skills   most frequently mentioned skills (share of postings), optionally per group
  skill_share  how many postings mention given skills
  breakdown    postings per city / company / level / remote / job type / source
  trend        postings per week or month (includes expired postings)
  salary       salary range, when the boards provided one
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Literal

import pandas as pd
from pydantic import BaseModel, Field

from core.market import skills as skill_vocab
from core.rag.job_indexer import EXPIRY_DAYS

Operation = Literal["count", "top_skills", "skill_share", "breakdown", "trend", "salary"]
BreakdownField = Literal["city", "company", "level", "is_remote", "job_type", "source"]


class JobFilter(BaseModel):
    """定义统计范围；所有过滤条件为空时，默认统计全部未过期职位。"""
    title_keywords: list[str] = Field(default_factory=list,
                                      description="Postings whose title contains ANY of these, e.g. ['data engineer']")
    require_skills: list[str] = Field(default_factory=list,
                                      description="Keep only postings that mention ALL of these skills")
    level: Literal["entry", "mid", "senior"] | None = None
    is_remote: bool | None = None
    location: str | None = Field(None, description="City or region substring, e.g. 'Toronto'")
    company: str | None = Field(None, description="Company name substring")
    job_type: Literal["fulltime", "parttime", "contract", "internship", "temporary"] | None = None
    source: Literal["linkedin", "indeed"] | None = None
    posted_within_days: int | None = Field(None, description="Only postings from the last N days")
    include_expired: bool = Field(False, description="True ONLY when the user asks about history, "
                                                     f"trends or all-time numbers (postings older than {EXPIRY_DAYS} days)")

    def describe(self) -> str:
        # 将结构化过滤条件转换成可读文本，附加到结果中，说明数字的统计范围。
        parts = []
        if self.title_keywords:
            parts.append("title contains " + " or ".join(f"'{k}'" for k in self.title_keywords))
        if self.require_skills:
            parts.append("mentions " + " and ".join(self.require_skills))
        for name in ("level", "location", "company", "job_type", "source"):
            if (v := getattr(self, name)) is not None:
                parts.append(f"{name.replace('_', ' ')} = {v}")
        if self.is_remote is not None:
            parts.append("remote" if self.is_remote else "not remote")
        if self.posted_within_days:
            parts.append(f"posted in the last {self.posted_within_days} days")
        return ", ".join(parts) or "no filters"


@dataclass
class StatsResult:
    """固定统计的统一结果格式，供回答 Agent 转换成自然语言。"""
    op: str
    scope: str
    rows: list[dict] = field(default_factory=list)
    note: str = ""

    def to_text(self) -> str:
        # 用 Markdown 表格输出，既方便模型阅读，也方便接口直接返回。
        lines = [f"Scope: {self.scope}"]
        if self.rows:
            cols = list(self.rows[0])
            lines += ["", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
            lines += ["| " + " | ".join(_fmt(r[c]) for c in cols) + " |" for r in self.rows]
        if self.note:
            lines += ["", f"Note: {self.note}"]
        return "\n".join(lines)


def _fmt(v) -> str:
    if isinstance(v, float):
        return f"{v:.1%}" if 0 <= v <= 1 else f"{v:,.0f}"
    return str(v)


# ---------------------------------------------------------------- preparation

_skill_cache: dict[str, frozenset[str]] = {}


def _skills_for(text: str) -> frozenset[str]:
    # 以文本哈希作为缓存键；相同职位文本无需重复执行正则匹配。
    key = hashlib.md5(text.encode()).hexdigest()
    if key not in _skill_cache:
        _skill_cache[key] = frozenset(skill_vocab.skills_in(text))
    return _skill_cache[key]


def _city(location: str | None) -> str | None:
    # JobSpy 的地点通常是“城市, 省/州”，这里只保留第一个逗号前的城市名。
    if not location:
        return None
    return location.split(",")[0].strip() or None


def prepare(df: pd.DataFrame, as_of: date | None = None) -> pd.DataFrame:
    """为原始职位表增加统计需要的派生列。"""
    as_of = as_of or date.today()
    df = df.copy()
    # 复制后再增加列，避免修改数据库查询结果或调用方传入的原始 DataFrame。
    created = pd.to_datetime(df["created_at"]).dt.date
    df["posted"] = [d if isinstance(d, date) else c for d, c in zip(df["date_posted"], created)]
    df["is_expired"] = [(as_of - p).days > EXPIRY_DAYS for p in df["posted"]]
    df["city"] = df["location"].map(_city)
    df["level"] = df["job_level"]
    texts = [c if isinstance(c, str) and c else (d or "") for c, d in zip(df["chunk_text"], df["description"])]
    df["skills"] = [_skills_for(t) for t in texts]
    df.attrs["as_of"] = as_of
    return df


def apply_filter(df: pd.DataFrame, f: JobFilter) -> tuple[pd.DataFrame, str, str]:
    """应用统一过滤条件，并返回（子集、范围说明、提示信息）。"""
    as_of: date = df.attrs.get("as_of", date.today())
    # 先从“全部保留”开始，再按每个条件逐步收窄职位集合。
    m = pd.Series(True, index=df.index)
    if not f.include_expired:
        m &= ~df["is_expired"]
    if f.title_keywords:
        pat = "|".join(map(_escape, f.title_keywords))
        m &= df["title"].str.contains(pat, case=False, regex=True, na=False)
    unknown = []
    for s in f.require_skills:
        canon = skill_vocab.resolve(s)
        if canon:
            # require_skills 表示职位必须同时包含这些技能。
            m &= df["skills"].map(lambda ss, c=canon: c in ss)
        else:
            unknown.append(s)
    if f.level:
        m &= df["level"] == f.level
    if f.is_remote is not None:
        m &= df["is_remote"] == f.is_remote
    if f.location:
        m &= df["location"].str.contains(_escape(f.location), case=False, regex=True, na=False)
    if f.company:
        m &= df["company"].str.contains(_escape(f.company), case=False, regex=True, na=False)
    if f.job_type:
        m &= df["job_type"].str.contains(f.job_type, case=False, na=False)
    if f.source:
        m &= df["source"] == f.source
    if f.posted_within_days:
        cutoff = as_of - timedelta(days=f.posted_within_days)
        m &= df["posted"].map(lambda p: p >= cutoff)

    sub = df[m]
    window = ("all postings, including expired" if f.include_expired
              else f"active postings (posted in the {EXPIRY_DAYS} days before {as_of})")
    scope = f"{len(sub)} {window}; filters: {f.describe()}"
    notes = []
    if unknown:
        notes.append(f"unrecognised skill filter(s) ignored: {', '.join(unknown)}")
    if not f.include_expired and len(sub) == 0:
        n_exp = int((df["is_expired"] & _without_expiry(df, f)).sum())
        if n_exp:
            notes.append(f"no active postings match, but {n_exp} expired postings do; "
                         "ask about history/all-time to include them, or fetch new jobs")
    return sub, scope, "; ".join(notes)


def _without_expiry(df: pd.DataFrame, f: JobFilter) -> pd.Series:
    # 重新执行一次过滤但暂时包含过期职位，用于给用户解释“为什么没有结果”。
    sub, _, _ = apply_filter(df, f.model_copy(update={"include_expired": True}))
    return df.index.isin(sub.index)


def _escape(s: str) -> str:
    import re
    return re.escape(s.strip())


# ---------------------------------------------------------------- operations

def count(df: pd.DataFrame, f: JobFilter) -> StatsResult:
    """统计满足过滤条件的职位数量。"""
    sub, scope, note = apply_filter(df, f)
    return StatsResult("count", scope, [{"postings": len(sub)}], note)


def top_skills(df: pd.DataFrame, f: JobFilter, n: int = 10, category: str | None = None,
               compare_by: BreakdownField | None = None) -> StatsResult:
    """统计最常见技能；可按类别筛选，也可比较不同分组之间的技能占比。"""
    sub, scope, note = apply_filter(df, f)

    def counts_of(frame: pd.DataFrame) -> dict[str, int]:
        # 一个职位对同一技能只计数一次，统计的是“职位数”而不是出现次数。
        c: dict[str, int] = {}
        for ss in frame["skills"]:
            for s in ss:
                if category is None or skill_vocab.SKILLS[s][0] == category:
                    c[s] = c.get(s, 0) + 1
        return c

    def top(c: dict[str, int]) -> list[tuple[str, int]]:
        # 先按出现职位数降序，再按技能名称排序，保证结果稳定。
        return sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))[:n]

    if category:
        scope += f"; skill category: {category}"
    if len(sub) and not counts_of(sub):
        note = "; ".join(filter(None, [note, "none of these postings mention a skill from the vocabulary"
                                             + (f" in category {category}" if category else "")]))
    if compare_by is None:
        rows = [{"skill": s, "postings": c, "share": c / len(sub)} for s, c in top(counts_of(sub))]
        return StatsResult("top_skills", scope, rows, note)

    labels = _group_labels(sub, compare_by)
    groups = labels.value_counts().head(4)
    per_group = {g: (counts_of(sub[labels == g]), int(size)) for g, size in groups.items()}
    union = list(dict.fromkeys(s for c, _ in per_group.values() for s, _ in top(c)))
    rows = [{"skill": s, **{f"{g} (n={size})": c.get(s, 0) / size for g, (c, size) in per_group.items()}}
            for s in union]
    rows.sort(key=lambda r: -max(v for k, v in r.items() if k != "skill"))
    return StatsResult("top_skills", scope + f"; compared by {compare_by}", rows, note)


def _group_labels(sub: pd.DataFrame, by: BreakdownField) -> pd.Series:
    # 缺失值统一标记为 unknown，避免分组统计时丢失这些职位。
    col = sub[by].map(lambda v: "unknown" if v is None or (isinstance(v, float) and pd.isna(v)) else v)
    if by == "is_remote":
        col = sub[by].map({True: "remote", False: "not remote"}).fillna("unknown")
    return col


def skill_share(df: pd.DataFrame, f: JobFilter, skills: list[str]) -> StatsResult:
    """统计指定技能出现于多少条职位，以及占筛选结果的比例。"""
    sub, scope, note = apply_filter(df, f)
    rows, unknown = [], []
    for s in skills:
        canon = skill_vocab.resolve(s)
        if not canon:
            # 不认识的技能不会静默算成 0，而是通过 note 明确告诉用户。
            unknown.append(s)
            continue
        c = int(sub["skills"].map(lambda ss: canon in ss).sum())
        rows.append({"skill": canon, "postings": c, "share": c / len(sub) if len(sub) else 0.0})
    if unknown:
        note = "; ".join(filter(None, [note, f"not in the skill vocabulary: {', '.join(unknown)}"]))
    return StatsResult("skill_share", scope, rows, note)


def breakdown(df: pd.DataFrame, f: JobFilter, by: BreakdownField, n: int = 10) -> StatsResult:
    """按城市、公司、级别、远程状态等字段统计职位分布。"""
    sub, scope, note = apply_filter(df, f)
    vc = _group_labels(sub, by).value_counts()
    rows = [{by: k, "postings": int(v), "share": v / len(sub)} for k, v in vc.head(n).items()]
    if len(vc) > n:
        rest = int(vc.iloc[n:].sum())
        rows.append({by: f"({len(vc) - n} others)", "postings": rest, "share": rest / len(sub)})
    return StatsResult("breakdown", scope, rows, note)


def trend(df: pd.DataFrame, f: JobFilter, freq: Literal["week", "month"] = "month") -> StatsResult:
    """按周或月统计职位发布时间趋势；趋势天然需要包含历史职位。"""
    f = f.model_copy(update={"include_expired": True})  # a trend is about history by definition
    sub, scope, note = apply_filter(df, f)
    period = pd.to_datetime(sub["posted"]).dt.to_period("W" if freq == "week" else "M")
    vc = period.value_counts().sort_index()
    rows = [{freq: str(p), "postings": int(v)} for p, v in vc.items()]
    note = "; ".join(filter(None, [note, "posting date falls back to scrape date when the board gave none; "
                                         "counts reflect what was scraped, not the whole market"]))
    return StatsResult("trend", scope, rows, note)


def salary(df: pd.DataFrame, f: JobFilter) -> StatsResult:
    """统计职位中已提供薪资的最小值、中位数和最大值。"""
    sub, scope, note = apply_filter(df, f)
    lo = pd.to_numeric(sub["min_amount"], errors="coerce")
    hi = pd.to_numeric(sub["max_amount"], errors="coerce")
    # 优先使用区间中点；只有一端存在时才使用已有的最小或最大值。
    mid = ((lo + hi) / 2).fillna(lo).fillna(hi).dropna()
    if mid.empty:
        return StatsResult("salary", scope, [], "; ".join(filter(None, [
            note, f"none of the {len(sub)} postings list a salary, so no salary statistics are possible"])))
    rows = [{"postings with salary": len(mid), "min": float(mid.min()), "median": float(mid.median()),
             "max": float(mid.max())}]
    return StatsResult("salary", scope, rows, "; ".join(filter(None, [
        note, "midpoint of the posted range; mixes hourly and yearly amounts if boards do"])))


def run(df: pd.DataFrame, op: Operation, f: JobFilter, *, n: int = 10, category: str | None = None,
        skills: list[str] | None = None, by: BreakdownField | None = None,
        compare_by: BreakdownField | None = None,
        freq: Literal["week", "month"] = "month") -> StatsResult:
    # 统一限制返回行数，避免用户输入过大导致模型上下文和响应失控。
    n = max(1, min(n, 50))
    if op == "count":
        return count(df, f)
    if op == "top_skills":
        return top_skills(df, f, n, category, compare_by)
    if op == "skill_share":
        if not skills:  # "how many ask for Python?" -> measure Python, don't filter on it (would be 100%)
            skills, f = f.require_skills, f.model_copy(update={"require_skills": []})
        return skill_share(df, f, skills)
    if op == "breakdown":
        return breakdown(df, f, by or "city", n)
    if op == "trend":
        return trend(df, f, freq)
    if op == "salary":
        return salary(df, f)
    raise ValueError(f"unknown operation {op!r}")
