from datetime import date, datetime

from sqlalchemy import (
    Boolean,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass

class Job(Base):
    __tablename__ = "jobs"

    id          : Mapped[int]           = mapped_column(primary_key=True, autoincrement=True)
    source      : Mapped[str]           = mapped_column(String(50))
    job_url     : Mapped[str]           = mapped_column(String(768))
    title       : Mapped[str]           = mapped_column(String(500))
    company     : Mapped[str | None] = mapped_column(String(500),  nullable=True)
    location    : Mapped[str | None] = mapped_column(String(500),  nullable=True)
    is_remote   : Mapped[bool | None]= mapped_column(Boolean,      nullable=True)
    job_type    : Mapped[str | None] = mapped_column(String(100),  nullable=True)
    job_level   : Mapped[str | None] = mapped_column(String(100),  nullable=True)
    date_posted : Mapped[date | None]= mapped_column(Date, nullable=True)
    min_amount  : Mapped[float | None]= mapped_column(Float,       nullable=True)
    max_amount  : Mapped[float | None]= mapped_column(Float,       nullable=True)
    currency    : Mapped[str | None] = mapped_column(String(10),   nullable=True)
    description : Mapped[str | None] = mapped_column(Text,         nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.now)

    # Milvus indexing state: pending -> indexed | failed. Re-set to pending when
    # a re-scrape changes the description. Saved without a description: empty,
    # never indexed until a re-scrape brings one.
    index_status: Mapped[str] = mapped_column(String(16), default="pending", server_default="pending", index=True)
    indexed_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    index_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    # The text of the Job Posting's Chunk as embedded, and how its sections were found
    chunk_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    extraction_method: Mapped[str | None] = mapped_column(String(8), nullable=True)  # rule | llm | raw

    __table_args__ = (UniqueConstraint("job_url", name="uq_job_url"),)


class User(Base):
    __tablename__ = "users"
    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)

    # 登录凭证
    email: Mapped[str] = mapped_column(String(255), nullable=False)                  
    password_hash: Mapped[str] = mapped_column(String(255), nullable=False)          # 存argon2哈希

    # 基本信息
    name: Mapped[str | None] = mapped_column(String(255), nullable=True)
    avatar_url: Mapped[str | None] = mapped_column(String(768), nullable=True)

    # 账号状态
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)    # 封号/禁用开关,不用真删数据
    is_verified: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False) # 邮箱是否已验证
    role: Mapped[str] = mapped_column(String(20), default="user", nullable=False)     # "user" / "admin",预留权限区分
    
    # 登录安全
    failed_login_attempts: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    # 连续失败次数过多时临时锁定到这个时间点
    locked_until: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    last_login_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)

    # 软删除
    deleted_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)

    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.now)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.now, onupdate=datetime.now)

    __table_args__ = (UniqueConstraint("email", name="uq_user_email"),)


class Session(Base):
    __tablename__ = "sessions"
    # 这边直接就用id来代替SessionID了,UUID的大小正好是36位
    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    # 暂时nullable:等/auth接口和登录鉴权接上后再改成必填并回填
    user_id: Mapped[int | None] = mapped_column(ForeignKey("users.id"), nullable=True, index=True)
    anon_id: Mapped[str | None] = mapped_column(String(36), nullable=True, index=True)
    title: Mapped[str] = mapped_column(String(36), nullable=True)
    # MySQL LONGTEXT 这边后续应该是会要改的,改成存储在数据库的形式,Phase1保持简单功能完善为主
    message_json: Mapped[str] = mapped_column(Text(4294967295), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.now)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.now, onupdate=datetime.now)

class Resume(Base):
    __tablename__ = "resumes"
    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    user_id: Mapped[int | None] = mapped_column(ForeignKey("users.id"), nullable=True, index=True)  # 同上,暂时nullable
    anon_id: Mapped[str | None] = mapped_column(String(36), nullable=True, index=True)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    content: Mapped[str] = mapped_column(Text(4294967295), nullable=True)  # Markdown from MinerU
    chunks: Mapped[int] = mapped_column(Integer, default=0)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.now, onupdate=datetime.now)

    # One row per upload (ADR 0003). processing -> ready | failed. Exactly one ready row per
    # Identity is the Active Resume; it only changes once a new upload is fully indexed.
    status: Mapped[str] = mapped_column(String(16), default="processing", server_default="processing")
    is_active: Mapped[bool] = mapped_column(Boolean, default=False, server_default="0", index=True)
    file_key: Mapped[str | None] = mapped_column(String(512), nullable=True)  # Resume File in MinIO
    content_type: Mapped[str | None] = mapped_column(String(128), nullable=True)
    parser: Mapped[str | None] = mapped_column(String(16), nullable=True)  # mineru-precise | mineru-agent | legacy
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.now, server_default=func.now())



class FetchRun(Base):
    """One Fetch Run (#31). When a pair was last tried, last succeeded, its Covered-Up-To and each job
    board's last block are derived from these rows and their pairs, never stored separately (#41)."""
    __tablename__ = "fetch_runs"
    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    started_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, index=True)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)  # NULL: the process stopped mid-run
    trigger: Mapped[str] = mapped_column(String(16), nullable=False)  # scheduled | manual
    # The Job Description backfill (#42), added by scripts/migrate_description_backfill.py on a database made
    # before it: LinkedIn detail pages requested, Job Postings filled, and whether LinkedIn answered 429
    descriptions_tried: Mapped[int] = mapped_column(Integer, nullable=False, default=0, server_default="0")
    descriptions_filled: Mapped[int] = mapped_column(Integer, nullable=False, default=0, server_default="0")
    descriptions_blocked: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False, server_default="0")


class FetchRunPair(Base):
    """One Watched Search × job board within a Fetch Run, recorded as soon as that pair is done."""
    __tablename__ = "fetch_run_pairs"
    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    fetch_run_id: Mapped[int] = mapped_column(ForeignKey("fetch_runs.id"), nullable=False, index=True)
    search_term: Mapped[str] = mapped_column(String(255), nullable=False)
    location: Mapped[str] = mapped_column(String(255), nullable=False)
    board: Mapped[str] = mapped_column(String(32), nullable=False)
    look_back_hours: Mapped[int] = mapped_column(Integer, nullable=False)
    requested: Mapped[int] = mapped_column(Integer, nullable=False)
    returned: Mapped[int] = mapped_column(Integer, nullable=False)
    new: Mapped[int] = mapped_column(Integer, nullable=False)
    changed: Mapped[int] = mapped_column(Integer, nullable=False)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    succeeded: Mapped[bool] = mapped_column(Boolean, nullable=False)
    # #41, added by scripts/migrate_covered_up_to.py on a database made before it
    truncated: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False, server_default="0")
    truncated_at_board_cap: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False, server_default="0")
    moved_covered_up_to: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False, server_default="0")
    blocked: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False, server_default="0")

    __table_args__ = (Index("ix_fetch_run_pairs_pair", "search_term", "location", "board", "succeeded"),)
