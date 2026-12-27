import re
from dataclasses import dataclass

from fastapi import Header, HTTPException

from core.auth import decode_access_token

_ANON_ID = re.compile(r"[A-Za-z0-9-]{1,36}")


@dataclass
class Identity:
    user_id: int | None
    anon_id: str | None

async def get_identity(
    authorization: str | None = Header(default=None),
    x_anon_id: str | None = Header(default=None, alias="X-Anon-Id"),
) -> Identity:
    if authorization and authorization.startswith("Bearer "):
        token = authorization.removeprefix("Bearer ")
        try:
            user_id = decode_access_token(token)
        except ValueError:
            raise HTTPException(status_code=401, detail="Invalid or expired token") from None
        return Identity(user_id=user_id, anon_id=None)
    if x_anon_id:
        # stored in VARCHAR(36) columns and used in Milvus owner ids / MinIO keys
        if not _ANON_ID.fullmatch(x_anon_id):
            raise HTTPException(status_code=400, detail="Invalid X-Anon-Id")
        return Identity(user_id=None, anon_id=x_anon_id)
    raise HTTPException(status_code=401, detail="Missing Authorization or X-Anon-Id header")    
    
async def get_user_id(authorization: str | None = Header(default=None)) -> int:
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Not authenticated")
    token = authorization.removeprefix("Bearer ")
    try:
        return decode_access_token(token)
    except ValueError:
        raise HTTPException(status_code=401, detail="Invalid or expired token") from None
