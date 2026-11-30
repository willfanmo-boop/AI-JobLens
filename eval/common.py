# =============================================================================
# eval/common.py —— 评测（Evaluation）模块的公共工具
#
# 作用：给 gen_job_queries.py（生成评测集）和 run_job_search.py（跑评测）
#      提供共享的路径常量、数据加载、去重 key、JSONL 读写等小工具。
# =============================================================================
import asyncio
import json
import re
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

# 读取项目根目录下的 .env（数据库地址、OpenAI Key 等环境变量）。
# 注意：这里用的是相对路径 ".env"，所以必须在项目根目录下运行
#      （例如 `uv run python -m eval.run_job_search`），否则读不到。
load_dotenv(".env")

# ---- 路径常量 ----------------------------------------------------------------
# DATA_DIR：eval/data/ 目录，存放评测集和评测结果
DATA_DIR = Path(__file__).resolve().parent / "data"
# RESUME_DIR：Synthetic Resumes（eval/gen_resumes.py 生成）
RESUME_DIR = DATA_DIR / "resumes"
# JOB_SEARCH_SET：评测集文件，每行一个 JSON（一条查询 + 它对应的“正确答案”职位 id）
JOB_SEARCH_SET = DATA_DIR / "job_search.jsonl"
# RESULTS_MD：人工整理的评测结论文档（跑完评测后把结果表格粘贴进去）
RESULTS_MD = Path(__file__).resolve().parent / "RESULTS.md"


async def load_jobs_async() -> pd.DataFrame:
    """异步地从数据库读出所有职位，返回 pandas DataFrame（每行一个职位）。"""
    # 在函数内部 import：避免仅仅 import eval.common 时就初始化数据库连接
    from db.crud import jobs_to_dataframe
    from db.session import engine

    df = await jobs_to_dataframe()
    # 用完后释放数据库连接池。否则脚本结束时 asyncio 事件循环已经关闭，
    # 连接池还在尝试关闭连接，会报 "Event loop is closed" 之类的警告/错误。
    await engine.dispose()
    return df


def load_jobs() -> pd.DataFrame:
    """同步版本：给不是 async 的代码（如 run_job_search.py）调用。
    asyncio.run 会新建一个事件循环，跑完 load_jobs_async 后再关闭。"""
    return asyncio.run(load_jobs_async())


def norm_key(title: str | None, company: str | None) -> tuple[str, str]:
    """Postings with the same normalised title + company are treated as the same job
    (cross-posted on LinkedIn and Indeed, or reposted)."""
    # 中文说明：
    # 同一个职位常常会在 LinkedIn 和 Indeed 上各发一次，或者被公司重新发布，
    # 在数据库里就变成了多条记录（不同 id）。评测时这些都应该算“正确答案”。
    # 所以把 “标题 + 公司名” 规范化后作为判断“是否同一职位”的 key。
    #
    # 规范化规则 n(s)：
    #   1. None 当作空字符串
    #   2. 全部转小写
    #   3. 把所有“非字母数字”的连续字符替换成一个空格
    #   4. 去掉首尾空格
    # 例如："Sr. Backend Engineer (Go)" -> "sr backend engineer go"
    n = lambda s: re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).strip()
    return n(title), n(company)


def read_jsonl(path: Path) -> list[dict]:
    """读取 JSONL 文件（每行一个 JSON 对象），跳过空行，返回 dict 列表。"""
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    """把 dict 列表写成 JSONL 文件（会覆盖原文件）。"""
    # 如果目录不存在就先创建（parents=True 连同父目录一起建，exist_ok=True 已存在不报错）
    path.parent.mkdir(parents=True, exist_ok=True)
    # ensure_ascii=False：中文/特殊字符按原样写入，而不是 \uXXXX 转义
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
