import logging
from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from sqlalchemy.ext.asyncio import AsyncSession

from api.deps import require_admin
from api.schemas import FetchRunStarted, JobListResponse, JobRecord
from db.crud import count_jobs, list_jobs
from db.session import get_db

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/jobs", tags=["jobs"])


@router.post("/fetch", status_code=202, response_model=FetchRunStarted, dependencies=[Depends(require_admin)])
async def fetch_jobs(http_request: Request):
    """Start a manual Fetch Run over the Watched Searches (`config/watched_searches.yaml`) in the background.
    Takes no body. Admin only, 403 otherwise (#33). 409 while a Fetch Run is in progress: the trigger is
    refused, not queued (#34)."""
    if not http_request.app.state.fetch_runner.start(datetime.now(), trigger="manual"):
        raise HTTPException(status_code=409, detail="Fetch Run in progress")
    return FetchRunStarted(message="Fetch Run started")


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


