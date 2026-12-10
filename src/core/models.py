"""Durable ownership, conversations and ingestion state for OpenPaper."""

from datetime import datetime, timezone
from uuid import uuid4

from sqlalchemy import Boolean, DateTime, ForeignKey, Integer, JSON, String, Text, UniqueConstraint, false
from sqlalchemy.orm import Mapped, mapped_column

from src.core.database import Base


def utc_now() -> datetime:
    """Return an aware timestamp suitable for PostgreSQL timestamptz columns."""
    return datetime.now(timezone.utc)


def new_id() -> str:
    """Use opaque application identifiers independently of filenames and hashes."""
    return str(uuid4())


class User(Base):
    """Map a verified Clerk subject to its private application records."""

    __tablename__ = "users"
    id: Mapped[str] = mapped_column(String(256), primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    query_window_start: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    query_count: Mapped[int] = mapped_column(Integer, default=0)


class Paper(Base):
    """One owner's access record and index namespace for a source PDF.

    Identical PDFs owned by different users deliberately have different vector
    identifiers. Sharing/organization grants are not exposed in this phase.
    """

    __tablename__ = "documents"
    __table_args__ = (
        UniqueConstraint("owner_id", "source_sha256", "collection", name="uq_document_owner_source"),
        UniqueConstraint("collection", "index_document_id", name="uq_document_index"),
    )
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    owner_id: Mapped[str] = mapped_column(ForeignKey("users.id"), index=True)
    source_sha256: Mapped[str] = mapped_column(String(64))
    index_document_id: Mapped[str] = mapped_column(String(64))
    collection: Mapped[str] = mapped_column(String(255))
    file_name: Mapped[str] = mapped_column(String(255))
    bibliographic_metadata: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    status: Mapped[str] = mapped_column(String(24), default="queued")
    deleted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), index=True)
    trash_previous_status: Mapped[str | None] = mapped_column(String(24))
    ingestion_profile: Mapped[str] = mapped_column(String(64))
    expected_chunks: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, onupdate=utc_now)


class Chat(Base):
    """An owned conversation with one reserved generation turn at a time."""

    __tablename__ = "chats"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    owner_id: Mapped[str] = mapped_column(ForeignKey("users.id"), index=True)
    title: Mapped[str] = mapped_column(String(120), default="New chat")
    starred: Mapped[bool] = mapped_column(Boolean, server_default=false())
    title_edited: Mapped[bool] = mapped_column(Boolean, server_default=false())
    pending_request_id: Mapped[str | None] = mapped_column(String(36))
    pending_until: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, onupdate=utc_now)


class Message(Base):
    """Persist user/assistant content and citations, including failed turn state."""

    __tablename__ = "messages"
    __table_args__ = (UniqueConstraint("chat_id", "request_id", "role", name="uq_message_turn_role"),)
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    chat_id: Mapped[str] = mapped_column(ForeignKey("chats.id", ondelete="CASCADE"), index=True)
    request_id: Mapped[str] = mapped_column(String(36))
    role: Mapped[str] = mapped_column(String(16))
    content: Mapped[str] = mapped_column(Text)
    sources: Mapped[list] = mapped_column(JSON, default=list)
    context_snapshot: Mapped[dict] = mapped_column(JSON, default=dict)
    status: Mapped[str] = mapped_column(String(16), default="complete")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


class IngestionJob(Base):
    """Act as both durable job state and a retryable SQL-to-Celery outbox entry."""

    __tablename__ = "ingestion_jobs"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    owner_id: Mapped[str] = mapped_column(ForeignKey("users.id"), index=True)
    document_id: Mapped[str] = mapped_column(ForeignKey("documents.id"), index=True)
    index_document_id: Mapped[str] = mapped_column(String(64))
    pdf_path: Mapped[str] = mapped_column(Text)
    extractor: Mapped[str] = mapped_column(String(16))
    extraction_profile: Mapped[str] = mapped_column(String(64))
    ingestion_profile: Mapped[str] = mapped_column(String(64))
    force: Mapped[bool] = mapped_column(Boolean, default=False)
    status: Mapped[str] = mapped_column(String(24), default="queued", index=True)
    stage: Mapped[str] = mapped_column(String(32), default="queued")
    progress: Mapped[int] = mapped_column(Integer, default=0)
    attempts: Mapped[int] = mapped_column(Integer, default=0)
    message: Mapped[str] = mapped_column(Text, default="Waiting to process")
    result: Mapped[dict | None] = mapped_column(JSON)
    dispatched_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    heartbeat_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    available_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, onupdate=utc_now)


class ResearchRun(Base):
    """Own a bounded graph thread separately from chat and ingestion state."""

    __tablename__ = "research_runs"
    __table_args__ = (UniqueConstraint("owner_id", "request_id", name="uq_research_owner_request"),)
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    owner_id: Mapped[str] = mapped_column(ForeignKey("users.id"), index=True)
    chat_id: Mapped[str] = mapped_column(ForeignKey("chats.id"), index=True)
    request_id: Mapped[str] = mapped_column(String(36))
    request_payload: Mapped[dict] = mapped_column(JSON)
    question: Mapped[str] = mapped_column(Text)
    workflow: Mapped[str] = mapped_column(String(16), default="library")
    flow_state: Mapped[dict] = mapped_column(JSON, default=dict)
    document_scope: Mapped[dict] = mapped_column(JSON)
    history: Mapped[list] = mapped_column(JSON, default=list)
    model: Mapped[str] = mapped_column(String(128))
    status: Mapped[str] = mapped_column(String(24), default="queued")
    cancel_requested: Mapped[bool] = mapped_column(Boolean, default=False)
    model_calls: Mapped[int] = mapped_column(Integer, default=0)
    tool_calls: Mapped[int] = mapped_column(Integer, default=0)
    model_limit: Mapped[int] = mapped_column(Integer)
    tool_limit: Mapped[int] = mapped_column(Integer)
    deadline: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    result: Mapped[dict | None] = mapped_column(JSON)
    message: Mapped[str] = mapped_column(Text, default="Research is ready to start")
    elapsed_ms: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, onupdate=utc_now)


class ResearchToolCall(Base):
    """Correlate tool calls and cache committed outputs across graph replay."""

    __tablename__ = "research_tool_calls"
    __table_args__ = (UniqueConstraint("run_id", "call_id", name="uq_research_tool_call"),)
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    run_id: Mapped[str] = mapped_column(ForeignKey("research_runs.id"), index=True)
    call_id: Mapped[str] = mapped_column(String(160))
    name: Mapped[str] = mapped_column(String(80))
    arguments: Mapped[dict] = mapped_column(JSON)
    status: Mapped[str] = mapped_column(String(16), default="running")
    output: Mapped[dict | None] = mapped_column(JSON)
    elapsed_ms: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


class PublicationImport(Base):
    """One owner's approved exact arXiv version, acquired by an idempotent task."""

    __tablename__ = "publication_imports"
    __table_args__ = (UniqueConstraint("owner_id", "arxiv_id", name="uq_import_owner_version"),)
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    owner_id: Mapped[str] = mapped_column(ForeignKey("users.id"), index=True)
    arxiv_id: Mapped[str] = mapped_column(String(100))
    paper_metadata: Mapped[dict | None] = mapped_column(JSON)
    approved_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    status: Mapped[str] = mapped_column(String(24), default="queued", index=True)
    job_id: Mapped[str | None] = mapped_column(ForeignKey("ingestion_jobs.id"))
    document_id: Mapped[str | None] = mapped_column(ForeignKey("documents.id"))
    extractor: Mapped[str] = mapped_column(String(16))
    ingestion_profile: Mapped[str] = mapped_column(String(64))
    source_path: Mapped[str | None] = mapped_column(Text)
    source_sha256: Mapped[str | None] = mapped_column(String(64))
    attempts: Mapped[int] = mapped_column(Integer, default=0)
    message: Mapped[str] = mapped_column(Text, default="Waiting to download approved paper")
    available_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    dispatched_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    heartbeat_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, onupdate=utc_now)


class PublicationCandidate(Base):
    """Persist discovery metadata and its optional approved import association."""

    __tablename__ = "publication_candidates"
    __table_args__ = (UniqueConstraint("run_id", "arxiv_id", name="uq_candidate_run_version"),
                      UniqueConstraint("run_id", "scholar_id", name="uq_candidate_run_scholar"))
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    run_id: Mapped[str] = mapped_column(ForeignKey("research_runs.id"), index=True)
    arxiv_id: Mapped[str | None] = mapped_column(String(100))
    scholar_id: Mapped[str | None] = mapped_column(String(40))
    discovery_metadata: Mapped[dict | None] = mapped_column(JSON)
    title: Mapped[str] = mapped_column(Text)
    abstract: Mapped[str] = mapped_column(Text)
    authors: Mapped[list] = mapped_column(JSON)
    published: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    updated: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    relevant: Mapped[bool] = mapped_column(Boolean, default=False)
    import_id: Mapped[str | None] = mapped_column(ForeignKey("publication_imports.id"))


class PaperBookmark(Base):
    """Keep a private paper bookmark independent of discovery chat history."""

    __tablename__ = "paper_bookmarks"
    __table_args__ = (UniqueConstraint("owner_id", "source_key", name="uq_bookmark_owner_source"),)
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    owner_id: Mapped[str] = mapped_column(ForeignKey("users.id"), index=True)
    source_key: Mapped[str] = mapped_column(String(112))
    paper_metadata: Mapped[dict] = mapped_column(JSON)
    import_id: Mapped[str | None] = mapped_column(ForeignKey("publication_imports.id"))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
