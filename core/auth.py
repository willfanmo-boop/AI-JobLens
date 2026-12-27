import os
from datetime import UTC, datetime, timedelta

import jwt
from argon2 import PasswordHasher
from argon2.exceptions import VerifyMismatchError
from jwt.exceptions import PyJWTError

ph = PasswordHasher()
SECRET_KEY = os.getenv("JWT_SECRET")
ALGORITHM = "HS256"

def verify_password(plain:str, hashed:str) -> bool:
    try:
        ph.verify(hashed, plain)
        return True
    except VerifyMismatchError:
        return False

def hash_password(password:str) -> str:
    return ph.hash(password)

def create_access_token(user_id:int) -> str:
    payload = {
        "sub": str(user_id),
        "exp": datetime.now(UTC) + timedelta(days=7)
    }
    token = jwt.encode(payload, SECRET_KEY, algorithm=ALGORITHM)
    return token

def decode_access_token(token:str) -> int:
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        return int(payload["sub"])
    except PyJWTError as e:
        raise ValueError("Invalid token") from e


