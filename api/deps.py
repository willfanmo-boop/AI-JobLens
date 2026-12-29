import re

from fastapi import Depends, Header, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession

from core.auth import decode_access_token
from core.identity import Identity
from db.crud import get_user_by_id
from db.models import User
from db.session import get_db

_ANON_ID = re.compile(r"[A-Za-z0-9-]{1,36}")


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


async def require_admin(identity: Identity = Depends(get_identity), db: AsyncSession = Depends(get_db)) -> User:
    """The signed-in user, when their role is "admin"; 403 for an anonymous Identity or any other user (#33).
    Guards what spends a shared budget, such as starting a Fetch Run. The role is read from MySQL on every
    request (the bearer token carries only the user id), so a grant takes effect at once."""
    user = await get_user_by_id(db, identity.user_id) if identity.user_id is not None else None
    if user is None or user.role != "admin":
        raise HTTPException(status_code=403, detail="Admin only")
    return user
