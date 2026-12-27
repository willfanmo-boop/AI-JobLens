import logging

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from sqlalchemy.ext.asyncio import AsyncSession

from api.schemas import JobFetchRequest, JobFetchResponse, JobListResponse, JobRecord
from core.job_fetcher import fetch_and_store_jobs
from db.crud import count_jobs, list_jobs
from db.session import get_db

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/jobs", tags=["jobs"])


@router.post("/fetch", response_model=JobFetchResponse)
async def fetch_jobs(request: JobFetchRequest, http_request: Request):
    """Trigger JobSpy scrape → save to MySQL → incrementally index into Milvus."""
    state = http_request.app.state
    try:
        inserted, report = await fetch_and_store_jobs(
            embedder=state.embedder,
            milvus=state.milvus,
            search_term=request.search_term,
            location=request.location,
            site_names=request.site_names,
            results_wanted=request.results_wanted,
            reindex=True,
        )
        return JobFetchResponse(
            inserted=inserted,
            message=(
                f"Fetched {inserted} new jobs; indexed {report.indexed if report else 0}, "
                f"failed {report.failed if report else 0}."
            ),
        )
    except Exception as e:
        logger.exception("Job fetch failed")
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.get("", response_model=JobListResponse)
async def list_jobs_endpoint(
    limit: int = Query(default=20, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    search: str | None = Query(default=None),
    is_remote: bool | None = Query(default=None),
    job_type: str | None = Query(default=None),
    job_level: str | None = Query(default=None),
    db: AsyncSession = Depends(get_db),
):
    """List jobs stored in MySQL with pagination and optional filters."""
    filters = dict(search=search, is_remote=is_remote, job_type=job_type, job_level=job_level)
    total = await count_jobs(db, **filters)
    jobs = await list_jobs(db, limit=limit, offset=offset, **filters)
    return JobListResponse(
        total=total,
        jobs=[JobRecord.model_validate(j) for j in jobs],
    )


