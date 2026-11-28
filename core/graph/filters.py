"""Job Filters -> a Milvus filter expression over job_postings.

The expression text is built only from a fixed whitelist of clauses; every value
the user (via the classifier) supplied travels in `filter_params`, so a question
cannot inject expression syntax.

Milvus specifics (checked on v2.6.26, 2026-11-25):
- `like` is case-sensitive, so an all-lowercase or all-caps location is title-cased to match
  the scraped values ("Toronto, ON, CA").
- `\\%` inside a templated `like` value does not escape the wildcard, so `%`, `_`
  (and `\\`, `"`) are removed from the location instead.
"""
from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

_LIKE_UNSAFE = re.compile(r'[%_\\"]')


class JobFilters(BaseModel):
    """Hard constraints on Job Postings stated in the conversation (GLOSSARY: Job Filter)."""
    model_config = ConfigDict(extra="forbid")

    location: str | None = Field(None, description="City or region the user restricts to, e.g. 'Toronto'")
    is_remote: bool | None = Field(None, description="true for remote-only, false for onsite-only, null if unstated")
    level: Literal["entry", "mid", "senior"] | None = Field(None, description="Seniority: entry (junior, new grad, intern), mid, senior (incl. staff/lead)")


def _clean_location(value: str) -> str:
    cleaned = " ".join(_LIKE_UNSAFE.sub("", value).split())
    # all-lowercase or ALL-CAPS; mixed case is kept as typed ("McAllen", "New York")
    return cleaned.title() if cleaned.islower() or cleaned.isupper() else cleaned


def to_milvus_filter(filters: JobFilters | dict | None, cutoff: int) -> tuple[str, dict]:
    """(expression, params) restricting job_postings to non-expired postings
    (`posted_at >= cutoff`, unix seconds) that satisfy `filters`."""
    f = filters if isinstance(filters, JobFilters) else JobFilters.model_validate(filters or {})
    clauses, params = ["posted_at >= {cutoff}"], {"cutoff": cutoff}
    if f.location and (loc := _clean_location(f.location)):
        clauses.append("location like {location}")
        params["location"] = f"%{loc}%"
    if f.is_remote is not None:
        clauses.append("is_remote == {is_remote}")
        params["is_remote"] = f.is_remote
    if f.level is not None:
        clauses.append("level == {level}")
        params["level"] = f.level
    return " and ".join(clauses), params

if __name__ == "__main__":
    from core.graph.state import IntentDecision
    IntentDecision(intent="job_search", search_query="x")                # 情况 A：不传 filters
    IntentDecision(intent="job_search", search_query="x", filters=None)  # 情况 B：显式传 None