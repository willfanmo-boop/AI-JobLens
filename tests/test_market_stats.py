"""Fixed Market Analysis statistics on a hand-built jobs table (no DB, no LLM), including the
30-day Expired Job Posting boundary (#29)."""
from datetime import date, datetime, timedelta

import pandas as pd
import pytest

from core.market.skills import resolve, skills_in
from core.market.stats import JobFilter, prepare, run

AS_OF = date(2026, 10, 1)


def _job(i, title, text, *, posted, remote=False, level="senior", location="Toronto, ON, CA",
         company="Acme", job_type="fulltime", source="linkedin", min_amount=None, max_amount=None):
    return {"id": i, "title": title, "chunk_text": text, "description": text, "date_posted": posted,
            "created_at": datetime(2026, 9, 30), "is_remote": remote, "job_level": level,
            "location": location, "company": company, "job_type": job_type, "source": source,
            "min_amount": min_amount, "max_amount": max_amount}


@pytest.fixture(scope="module")
def df():
    rows = [
        _job(1, "Data Engineer", "Python, SQL and Spark. Airflow.", posted=date(2026, 9, 20)),
        _job(2, "Senior Data Engineer", "SQL, dbt, Snowflake.", posted=date(2026, 9, 25), remote=True,
             location="Vancouver, British Columbia, Canada"),
        _job(3, "Backend Developer", "Java, Spring Boot, Kubernetes.", posted=date(2026, 9, 1), level="mid",
             company="Globex", min_amount=100000, max_amount=120000),
        _job(4, "Frontend Developer", "React and TypeScript.", posted=date(2026, 9, 28), remote=True,
             level="entry", job_type="contract", source="indeed"),
        # expired: posted more than 30 days before AS_OF
        _job(5, "Data Engineer", "Python, Spark, Kafka.", posted=date(2026, 6, 1)),
        # no posting date: falls back to created_at (2026-09-30), so active
        _job(6, "ML Engineer", "Python, PyTorch, LLMs.", posted=None, remote=True),
    ]
    return prepare(pd.DataFrame(rows), as_of=AS_OF)


def test_expired_excluded_by_default(df):
    assert run(df, "count", JobFilter()).rows == [{"postings": 5}]
    assert run(df, "count", JobFilter(include_expired=True)).rows == [{"postings": 6}]


def test_a_posting_31_days_old_is_expired_and_one_29_days_old_is_not():
    rows = [_job(1, "A", "x", posted=AS_OF - timedelta(days=31)), _job(2, "B", "x", posted=AS_OF - timedelta(days=29))]
    assert list(prepare(pd.DataFrame(rows), as_of=AS_OF)["is_expired"]) == [True, False]


def test_market_analysis_prompts_state_30_days():
    from core.market.planner import PLANNER_PROMPT
    assert "postings from the last 30 days count" in PLANNER_PROMPT
    assert "older than 30 days" in JobFilter.model_fields["include_expired"].description


def test_filters(df):
    assert run(df, "count", JobFilter(is_remote=True)).rows[0]["postings"] == 3
    assert run(df, "count", JobFilter(title_keywords=["data engineer"])).rows[0]["postings"] == 2
    assert run(df, "count", JobFilter(location="toronto", level="senior")).rows[0]["postings"] == 2
    assert run(df, "count", JobFilter(require_skills=["python"])).rows[0]["postings"] == 2
    assert run(df, "count", JobFilter(job_type="contract", source="indeed")).rows[0]["postings"] == 1
    assert run(df, "count", JobFilter(posted_within_days=5)).rows[0]["postings"] == 2  # #4, #6


def test_top_skills(df):
    r = run(df, "top_skills", JobFilter(title_keywords=["data engineer"]), n=2)
    assert r.rows == [{"skill": "SQL", "postings": 2, "share": 1.0},
                      {"skill": "Airflow", "postings": 1, "share": 0.5}]
    r = run(df, "top_skills", JobFilter(), category="frontend")
    assert [x["skill"] for x in r.rows] == ["React"]


def test_top_skills_compare(df):
    r = run(df, "top_skills", JobFilter(), compare_by="is_remote", n=3)
    py = next(x for x in r.rows if x["skill"] == "Python")
    assert py["not remote (n=2)"] == 0.5 and py["remote (n=3)"] == pytest.approx(1 / 3)


def test_skill_share_measures_instead_of_filtering(df):
    # skills given as a filter on skill_share are measured, not filtered on (would be 100%)
    r = run(df, "skill_share", JobFilter(require_skills=["Python", "k8s", "Cobol"]))
    assert r.rows == [{"skill": "Python", "postings": 2, "share": 0.4},
                      {"skill": "Kubernetes", "postings": 1, "share": 0.2}]
    assert "Cobol" in r.note


def test_breakdown(df):
    r = run(df, "breakdown", JobFilter(), by="city")
    assert r.rows[0] == {"city": "Toronto", "postings": 4, "share": 0.8}
    r = run(df, "breakdown", JobFilter(), by="is_remote")
    assert {x["is_remote"]: x["postings"] for x in r.rows} == {"remote": 3, "not remote": 2}


def test_trend_includes_expired(df):
    r = run(df, "trend", JobFilter())
    assert {x["month"]: x["postings"] for x in r.rows} == {"2026-06": 1, "2026-09": 5}


def test_salary(df):
    r = run(df, "salary", JobFilter(title_keywords=["backend"]))
    assert r.rows[0]["median"] == 110000
    assert "no salary" in run(df, "salary", JobFilter(title_keywords=["frontend"])).note


def test_no_active_match_points_to_expired(df):
    r = run(df, "count", JobFilter(require_skills=["Kafka"]))
    assert r.rows == [{"postings": 0}] and "1 expired" in r.note


@pytest.mark.parametrize("text,expected", [
    ("Python, Go, and Rust", {"Python", "Go", "Rust"}),
    ("Let's go to the office and react to incidents.", set()),
    ("Excel at teamwork. The rest of the team.", set()),
    ("Advanced Excel and REST APIs", {"Excel", "REST APIs"}),
    ("React Native apps", {"React Native"}),
    ("Spring 2027 co-op", set()),
])
def test_skill_matching(text, expected):
    assert skills_in(text) == expected


def test_resolve_aliases():
    assert [resolve(x) for x in ["k8s", "golang", "Postgres", "c++", "nope"]] == \
           ["Kubernetes", "Go", "PostgreSQL", "C++", None]
