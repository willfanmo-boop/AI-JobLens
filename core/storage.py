"""Resume File storage in MinIO (the MinIO that also backs Milvus, see docker-compose.yml).

Key layout: <owner_id>/<resume_id>/<original filename>. The file is deleted together
with its Resume. The minio client is synchronous; callers use asyncio.to_thread.
"""
from __future__ import annotations

import io
import os
import re

from minio import Minio
from minio.deleteobjects import DeleteObject

RESUME_BUCKET = "resume-files"


def get_storage() -> "FileStore":
    return FileStore(
        endpoint=os.getenv("MINIO_ENDPOINT", "localhost:9100"),
        access_key=os.getenv("MINIO_ACCESS_KEY", "minioadmin"),
        secret_key=os.getenv("MINIO_SECRET_KEY", "minioadmin"),
        secure=os.getenv("MINIO_SECURE", "false").lower() == "true",
    )


def resume_file_key(owner_id: str, resume_id: str, filename: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9._ -]+", "_", filename).strip() or "resume"
    return f"{owner_id}/{resume_id}/{safe[:200]}"


class FileStore:
    def __init__(self, endpoint: str, access_key: str, secret_key: str, secure: bool = False,
                 bucket: str = RESUME_BUCKET):
        self.client = Minio(endpoint, access_key=access_key, secret_key=secret_key, secure=secure)
        self.bucket = bucket
        self._bucket_ready = False

    def _ensure_bucket(self) -> None:
        if not self._bucket_ready:
            if not self.client.bucket_exists(self.bucket):
                self.client.make_bucket(self.bucket)
            self._bucket_ready = True

    def put(self, key: str, data: bytes, content_type: str) -> None:
        self._ensure_bucket()
        self.client.put_object(self.bucket, key, io.BytesIO(data), len(data), content_type=content_type)

    def get(self, key: str) -> bytes:
        resp = self.client.get_object(self.bucket, key)
        try:
            return resp.read()
        finally:
            resp.close()
            resp.release_conn()

    def delete(self, key: str) -> None:
        self._ensure_bucket()
        self.client.remove_object(self.bucket, key)

    def copy(self, src_key: str, dst_key: str) -> None:
        from minio.commonconfig import CopySource
        self._ensure_bucket()
        self.client.copy_object(self.bucket, dst_key, CopySource(self.bucket, src_key))

    def delete_prefix(self, prefix: str) -> int:
        self._ensure_bucket()
        objs = [DeleteObject(o.object_name) for o in self.client.list_objects(self.bucket, prefix, recursive=True)]
        errors = list(self.client.remove_objects(self.bucket, objs))
        if errors:
            raise RuntimeError(f"MinIO delete failed: {errors[0]}")
        return len(objs)
