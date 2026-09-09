from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession
from api.schemas import RegisterRequest, LoginRequest, CheckEmailRequest, CheckEmailResponse, AuthResponse, UserOut
from api.deps import get_user_id
from db.session import get_db
from db.crud import create_user, get_user_by_email, get_user_by_id
from db.models import User
from core.auth import verify_password, create_access_token, decode_access_token, hash_password

router = APIRouter(prefix="/auth", tags=["auth"])

@router.post("/register", response_model=AuthResponse)
async def register(request: RegisterRequest, db: AsyncSession = Depends(get_db)):
    existing = await get_user_by_email(db, request.email)
    if existing:
        raise HTTPException(status_code=409, detail="Email already registered")
    password_hash = hash_password(request.password)
    user = User (
        email = request.email.strip().lower(),
        password_hash = password_hash,
        name = request.name.strip() if request.name else None,
        is_active = True,
        is_verified = False,
        role = "user",
        failed_login_attempts = 0,
        locked_until = None,
        last_login_at = None
    )
    user = await create_user(db, user)
    token = create_access_token(user.id)
    return AuthResponse(   
        access_token=token,
        token_type="bearer",
        user=user
    )

@router.post("/login", response_model=AuthResponse)
async def login(request: LoginRequest, db: AsyncSession = Depends(get_db)):
    user = await get_user_by_email(db, request.email.strip().lower())

    # TODO add check email is verified and not locked
    if not user or not verify_password(request.password, user.password_hash):
        raise HTTPException(status_code=401, detail="Invalid email or password")

    token = create_access_token(user.id)
    return AuthResponse(   
        access_token=token,
        token_type="bearer",
        user=user
    )
    
@router.get("/me",response_model=UserOut)
async def me(user_id: int = Depends(get_user_id), db: AsyncSession = Depends(get_db)):
    user = await get_user_by_id(db, user_id)
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    return user

@router.post("/logout")
async def logout(db: AsyncSession = Depends(get_db)):
    return { "ok": True }

@router.post("/check-email", response_model=CheckEmailResponse)
async def check_email(request: CheckEmailRequest, db: AsyncSession = Depends(get_db)):
    clean_email = request.email.strip().lower()
    user = await get_user_by_email(db, clean_email)
    return CheckEmailResponse(exists = user is not None)
    
    