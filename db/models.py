from datetime import datetime, date
from typing import Optional
from sqlalchemy import String, Text, Date, Float, Boolean, DateTime, UniqueConstraint, Integer, ForeignKey, func
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass

class Job(Base):
    __tablename__ = "jobs"

    id          : Mapped[int]           = mapped_column(primary_key=True, autoincrement=True)
    source      : Mapped[str]           = mapped_column(String(50))
    job_url     : Mapped[str]           = mapped_column(String(768))
    title       : Mapped[str]           = mapped_column(String(500))
    company     : Mapped[Optional[str]] = mapped_column(String(500),  nullable=True)
    location    : Mapped[Optional[str]] = mapped_column(String(500),  nullable=True)
    is_remote   : Mapped[Optional[bool]]= mapped_column(Boolean,      nullable=True)
    job_type    : Mapped[Optional[str]] = mapped_column(String(100),  nullable=True)
    job_level   : Mapped[Optional[str]] = mapped_column(String(100),  nullable=True)
    date_posted : Mapped[Optional[date]]= mapped_column(Date, nullable=True)
    min_amount  : Mapped[Optional[float]]= mapped_column(Float,       nullable=True)
    max_amount  : Mapped[Optional[float]]= mapped_column(Float,       nullable=True)
    currency    : Mapped[Optional[str]] = mapped_column(String(10),   nullable=True)
    description : Mapped[Optional[str]] = mapped_column(Text,         nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.now)

    # Milvus indexing state: pending -> indexed | failed. Re-set to pending when
    # a re-scrape changes the description.
    index_status: Mapped[str] = mapped_column(String(16), default="pending", server_default="pending", index=True)
    indexed_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    index_error: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    # The text of the Job Posting's Chunk as embedded, and how its sections were found
    chunk_text: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    extraction_method: Mapped[Optional[str]] = mapped_column(String(8), nullable=True)  # rule | llm | raw

    __table_args__ = (UniqueConstraint("job_url", name="uq_job_url"),)


class User(Base):
    __tablename__ = "users"
    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)

    # 登录凭证
    email: Mapped[str] = mapped_column(String(255), nullable=False)                  
    password_hash: Mapped[str] = mapped_column(String(255), nullable=False)          # 存argon2哈希

    # 基本信息
    name: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    avatar_url: Mapped[Optional[str]] = mapped_column(String(768), nullable=True)

    # 账号状态
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)    # 封号/禁用开关,不用真删数据
    is_verified: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False) # 邮箱是否已验证
    role: Mapped[str] = mapped_column(String(20), default="user", nullable=False)     # "user" / "admin",预留权限区分
    
    # 登录安全
    failed_login_attempts: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    locked_until: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True) # 连续失败次数过多时临时锁定到这个时间点
    last_login_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)

    # 软删除
    deleted_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)

    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.now)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.now, onupdate=datetime.now)

    __table_args__ = (UniqueConstraint("email", name="uq_user_email"),)


class Session(Base):
    __tablename__ = "sessions"
    id: Mapped[str] = mapped_column(String(36), primary_key=True)                       # 这边直接就用id来代替SessionID了,UUID的大小正好是36位
    user_id: Mapped[Optional[int]] = mapped_column(ForeignKey("users.id"), nullable=True, index=True)  # 暂时nullable:等/auth接口和登录鉴权接上后再改成必填并回填
    anon_id: Mapped[Optional[str]] = mapped_column(String(36), nullable=True, index=True)
    title: Mapped[str] = mapped_column(String(36), nullable=True)
    message_json: Mapped[str] = mapped_column(Text(4294967295), nullable=True)          # MySQL LONGTEXT 这边后续应该是会要改的,改成存储在数据库的形式,Phase1保持简单功能完善为主
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.now)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.now, onupdate=datetime.now)

class Resume(Base):
    __tablename__ = "resumes"
    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    user_id: Mapped[Optional[int]] = mapped_column(ForeignKey("users.id"), nullable=True, index=True)  # 同上,暂时nullable
    anon_id: Mapped[Optional[str]] = mapped_column(String(36), nullable=True, index=True)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    content: Mapped[str] = mapped_column(Text(4294967295), nullable=True)  # Markdown from MinerU
    chunks: Mapped[int] = mapped_column(Integer, default=0)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.now, onupdate=datetime.now)

    # One row per upload (ADR 0003). processing -> ready | failed. Exactly one ready row per
    # Identity is the Active Resume; it only changes once a new upload is fully indexed.
    status: Mapped[str] = mapped_column(String(16), default="processing", server_default="processing")
    is_active: Mapped[bool] = mapped_column(Boolean, default=False, server_default="0", index=True)
    file_key: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)  # Resume File in MinIO
    content_type: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    parser: Mapped[Optional[str]] = mapped_column(String(16), nullable=True)  # mineru-precise | mineru-agent | legacy
    error: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.now, server_default=func.now())


