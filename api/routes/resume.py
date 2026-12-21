import asyncio
import logging
from pathlib import Path
from uuid import uuid4

from fastapi import APIRouter, BackgroundTasks, Depends, File, HTTPException, Request, UploadFile
from sqlalchemy.ext.asyncio import AsyncSession

from api.deps import Identity, get_identity
from core.rag.resume_indexer import owner_id, process_resume
from core.storage import resume_file_key
from db.crud import create_resume, get_latest_resume, get_resume
from db.session import get_db

ALLOWED_TYPES = {
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
}
MAX_BYTES = 10 * 1024 * 1024  # MinerU's token-free endpoint caps files at 10 MB

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/resume", tags=["resume"])


@router.post("/upload", status_code=202)
async def upload_resume(request: Request, background: BackgroundTasks, file: UploadFile = File(...),
                        db: AsyncSession = Depends(get_db), identity: Identity = Depends(get_identity)):
    """Store the Resume File and start processing it in the background.
    Returns immediately with status=processing; poll GET /resume/status.
    The previous Active Resume keeps serving chat until this one is ready."""
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ALLOWED_TYPES and file.content_type not in ALLOWED_TYPES.values():
        raise HTTPException(status_code=400, detail="Unsupported file type: upload a PDF or DOCX")
    suffix = suffix if suffix in ALLOWED_TYPES else next(k for k, v in ALLOWED_TYPES.items() if v == file.content_type)
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="The file is empty")
    if len(content) > MAX_BYTES:
        raise HTTPException(status_code=413, detail="The file is larger than 10 MB")

    filename = file.filename if (file.filename or "").lower().endswith(suffix) else f"resume{suffix}"
    resume_id, owner = str(uuid4()), owner_id(identity)
    # the file name is often the person's name: never logged
    logger.info("Resume upload received: resume=%s type=%s size=%d bytes", resume_id, suffix[1:], len(content))
    key = resume_file_key(owner, resume_id, filename)
    state = request.app.state
    await asyncio.to_thread(state.storage.put, key, content, ALLOWED_TYPES[suffix])
    try:
        await create_resume(db, identity, resume_id, filename, ALLOWED_TYPES[suffix], key)
    except Exception:
        await asyncio.to_thread(state.storage.delete, key)  # no orphaned Resume File
        raise

    background.add_task(process_resume, resume_id, owner, filename, content,
                        embedder=state.embedder, milvus=state.milvus, storage=state.storage)
    return {"resume_id": resume_id, "name": filename, "status": "processing"}


def _summary(r):
    return {"resume_id": r.id, "name": r.name, "status": r.status, "chunks": r.chunks,
            "updated_at": r.updated_at, "error": r.error}


@router.get("/status")
async def resume_status(db: AsyncSession = Depends(get_db), identity: Identity = Depends(get_identity)):
    """Latest upload (top level, any status) plus the Active Resume chat is using.
    { resume_id, name, status, chunks, updated_at, error, active: {...} | null }"""
    latest = await get_latest_resume(identity, db)
    if not latest:
        raise HTTPException(status_code=404, detail="Resume not found")
    active = latest if latest.is_active else await get_resume(identity, db)
    return {**_summary(latest), "active": _summary(active) if active else None}
