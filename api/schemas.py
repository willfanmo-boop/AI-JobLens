from pydantic import BaseModel, EmailStr, Field, model_validator
from typing import Optional
from datetime import date, datetime


# ── Chat ──────────────────────────────────────────────────────────────────────

class ChatRequest(BaseModel):
    message: str
    session_id: Optional[str] = None


class ChatResponse(BaseModel):
    response: str
    session_id: str


class MessageRecord(BaseModel):
    role: str      # "human" or "ai"
    content: str


class HistoryResponse(BaseModel):
    session_id: str
    messages: list[MessageRecord]


# ── Sessions ──────────────────────────────────────────────────────────────────────

class SessionRecord(BaseModel):
    session_id: str


# ── Jobs ──────────────────────────────────────────────────────────────────────

class JobFetchRequest(BaseModel):
    search_term: str = "software engineer"
    location: str = "Canada"
    site_names: list[str] = ["linkedin", "indeed"]
    results_wanted: int = 50


class JobFetchResponse(BaseModel):
    inserted: int
    message: str


class JobRecord(BaseModel):
    id: int
    source: str
    job_url: str
    title: str
    company: Optional[str] = None
    location: Optional[str] = None
    is_remote: Optional[bool] = None
    job_type: Optional[str] = None
    job_level: Optional[str] = None
    date_posted: Optional[date] = None
    min_amount: Optional[float] = None
    max_amount: Optional[float] = None
    currency: Optional[str] = None

    model_config = {"from_attributes": True}


class JobListResponse(BaseModel):
    total: int
    jobs: list[JobRecord]

# ── Auth ──────────────────────────────────────────────────────────────────────

class UserOut(BaseModel):
    id: int
    email: EmailStr
    name: Optional[str] = None
    avatar_url: Optional[str] = None
    created_at: datetime
    
    model_config = {"from_attributes": True}

class AuthResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: UserOut


class RegisterRequest(BaseModel):
    email: EmailStr
    password: str = Field(min_length=8, max_length=128)
    name: Optional[str] = None
    @model_validator(mode="after")
    def set_default_name(self):
        if not self.name:
            self.name = self.email.split("@")[0][:50]
        return self

class LoginRequest(BaseModel):
    email: EmailStr
    password: str = Field(min_length=8, max_length=128)

class MeRequest(BaseModel):
    pass

class LogoutRequest(BaseModel):
    pass

class CheckEmailRequest(BaseModel):
    email: str

class CheckEmailResponse(BaseModel):
    exists: bool