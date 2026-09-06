from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession
from argon2 import PasswordHasher
from api.schemas import RegisterRequest, LoginRequest, MeRequest, LogoutRequest, CheckEmailRequest, CheckEmailResponse, AuthResponse
from db.session import get_db
from db.crud import get_user_by_email, create_user
from db.models import User
from core.auth import verify_password, create_access_token, decode_access_token

ph = PasswordHasher()
router = APIRouter(prefix="/auth", tags=["auth"])

# register
@router.post("/register")
async def register(request: RegisterRequest, db: AsyncSession = Depends(get_db)):
    existing = await get_user_by_email(db, request.email)
    if existing:
        raise HTTPException(status_code=409, detail="Email already registered")
    password_hash = ph.hash(request.password)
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


# login
@router.post("/login")
async def login(request: LoginRequest, db: AsyncSession = Depends(get_db)):
    user = await get_user_by_email(db, request.email.strip().lower())

    # if not user or not user.is_active or not user.is_verified:
    #     raise HTTPException(status_code=401, detail="Invalid credentials")

    if not user or not verify_password(request.password, user.password_hash):
        raise HTTPException(status_code=401, detail="Invalid email or password")

    token = create_access_token(user.id)
    return AuthResponse(   
        access_token=token,
        token_type="bearer",
        user=user
    )
    


# me 
@router.get("/me")
async def me(request: MeRequest, db: AsyncSession = Depends(get_db)):
    pass

# logout
@router.post("/logout")
async def logout(request: LogoutRequest, db: AsyncSession = Depends(get_db)):
    pass

# check_email
@router.post("/check-email", response_model=CheckEmailResponse)
async def check_email(request: CheckEmailRequest, db: AsyncSession = Depends(get_db)):
    clean_email = request.email.strip().lower()
    user = await get_user_by_email(db, clean_email)
    return CheckEmailResponse(exists = user is not None)
    
    