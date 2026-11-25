"""Identity Merge: an anonymous visitor registers or logs in (GLOSSARY.md).

- Chat sessions of the anon Identity move to the account.
- Resume: if the account has no Active Resume, the visitor's Active Resume moves to
  the account. Milvus cannot change a partition key, so its Chunks are re-inserted
  under the account's owner_id with their existing vectors (no re-embedding), then the
  anon copies are deleted. Otherwise the account's resume wins and the visitor's
  resumes are deleted.
- Uploads still processing are left under the anon Identity (they finish there and
  are cleaned up with it); merging mid-upload is rare and not worth the race.
"""
from __future__ import annotations

import asyncio
import logging

from pymilvus import MilvusClient
from sqlalchemy import update
from sqlalchemy.ext.asyncio import AsyncSession

from api.deps import Identity
from core.rag.resume_indexer import delete_resume_chunks, owner_id
from core.storage import FileStore, resume_file_key
from core.vectorstore.milvus import RESUME_COLLECTION
from db.crud import delete_resume_rows, get_resume, get_resumes
from db.models import Session

logger = logging.getLogger(__name__)

_CHUNK_FIELDS = ["owner_id", "resume_id", "h1", "h2", "h3", "text", "dense", "sparse"]


def move_resume_chunks(milvus: MilvusClient, src_owner: str, dst_owner: str, resume_id: str,
                       collection: str = RESUME_COLLECTION) -> int:
    rows = milvus.query(collection, filter="owner_id == {o} and resume_id == {r}",
                        filter_params={"o": src_owner, "r": resume_id}, output_fields=_CHUNK_FIELDS)
    if rows:
        milvus.insert(collection, [{**{k: r[k] for k in _CHUNK_FIELDS}, "owner_id": dst_owner} for r in rows])
        delete_resume_chunks(milvus, src_owner, [resume_id], collection)
    return len(rows)


async def merge_identity(db: AsyncSession, anon_id: str, user_id: int, milvus: MilvusClient,
                         storage: FileStore) -> dict:
    anon, user = Identity(user_id=None, anon_id=anon_id), Identity(user_id=user_id, anon_id=None)
    report = {"sessions": 0, "resume": "none"}

    report["sessions"] = (await db.execute(
        update(Session).where(Session.anon_id == anon_id).values(user_id=user_id, anon_id=None))).rowcount
    await db.commit()

    finished = [r for r in await get_resumes(anon, db) if r.status != "processing"]
    if not finished:
        return report
    src, dst = owner_id(anon), owner_id(user)
    anon_active = next((r for r in finished if r.is_active), None)
    move = anon_active if anon_active and await get_resume(user, db) is None else None
    # plain values: ORM objects expire on commit
    drop = [(r.id, r.file_key) for r in finished if r is not move]

    if move is not None:
        move_id, old_key, name = move.id, move.file_key, move.name
        n = await asyncio.to_thread(move_resume_chunks, milvus, src, dst, move_id)
        new_key = resume_file_key(dst, move_id, name) if old_key else None
        if old_key:
            await asyncio.to_thread(storage.copy, old_key, new_key)
        move.user_id, move.anon_id, move.file_key = user_id, None, new_key
        await db.commit()
        if old_key:
            await asyncio.to_thread(storage.delete, old_key)
        report["resume"] = f"moved ({n} chunks)"
    elif anon_active is not None:
        report["resume"] = "account resume kept, visitor resume deleted"

    if drop:
        ids = [rid for rid, _ in drop]
        await asyncio.to_thread(delete_resume_chunks, milvus, src, ids)
        for _, key in drop:
            if key:
                await asyncio.to_thread(storage.delete, key)
        await delete_resume_rows(db, ids)
    logger.info("merged anon %s into user %s: %s", anon_id, user_id, report)
    return report
