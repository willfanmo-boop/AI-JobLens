from datetime import date, datetime

from pydantic import BaseModel, EmailStr, Field, model_validator

# ── Chat ──────────────────────────────────────────────────────────────────────

class ChatRequest(BaseModel):
    message: str
    session_id: str | None = None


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

class FetchRunStarted(BaseModel):
    message: str


class BoardStatusRecord(BaseModel):
    board: str
    last_success: datetime | None  # start of the latest Fetch Run in which the board succeeded
    stale: bool                    # last success more than 24 h ago, or never
    blocked_since: datetime | None  # start of the first Fetch Run of its block streak; null when not blocking
    blocked_fetch_runs: int         # the Fetch Runs in a row in which it answered 429; 0 when not blocking
    paused_until: datetime | None   # when its current Board Pause ends; null when not in one
    board_pause_hours: float | None  # the length of its current Board Pause; null when not in one


class BoardStatusResponse(BaseModel):
    boards: list[BoardStatusRecord]
    in_progress: bool  # a Fetch Run is running


class JobRecord(BaseModel):
    id: int
    source: str
    job_url: str
    title: str
    company: str | None = None
    location: str | None = None
    is_remote: bool | None = None
    job_type: str | None = None
    job_level: str | None = None
    date_posted: date | None = None
    min_amount: float | None = None
    max_amount: float | None = None
    currency: str | None = None

    model_config = {"from_attributes": True}


class JobListResponse(BaseModel):
    total: int
    jobs: list[JobRecord]

# ── Auth ──────────────────────────────────────────────────────────────────────

class UserOut(BaseModel):
    id: int
    email: EmailStr
    name: str | None = None
    avatar_url: str | None = None
    role: str = "user"  # "user" | "admin"; only an admin can start a Fetch Run (#33)
    created_at: datetime
    
    model_config = {"from_attributes": True}

class AuthResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: UserOut

class RegisterRequest(BaseModel):
    email: EmailStr
    password: str = Field(min_length=8, max_length=128)
    name: str | None = None
    @model_validator(mode="after")
    def set_default_name(self):
        if not self.name:
            self.name = self.email.split("@")[0][:50]
        return self

class LoginRequest(BaseModel):
    email: EmailStr
    password: str = Field(min_length=8, max_length=128)


class CheckEmailRequest(BaseModel):
    email: str

class CheckEmailResponse(BaseModel):
    exists: bool