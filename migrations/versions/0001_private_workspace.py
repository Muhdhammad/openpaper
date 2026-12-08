"""Create owned documents, chat history and durable ingestion jobs.

Revision ID: 0001_private_workspace
Revises: None
"""

from alembic import op
import sqlalchemy as sa

revision = "0001_private_workspace"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Create only application tables; never adopt or alter existing Qdrant data."""
    op.create_table("users",
        sa.Column("id", sa.String(256), primary_key=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("query_window_start", sa.DateTime(timezone=True)),
        sa.Column("query_count", sa.Integer(), nullable=False))
    op.create_table("documents",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("owner_id", sa.String(256), sa.ForeignKey("users.id"), nullable=False),
        sa.Column("source_sha256", sa.String(64), nullable=False),
        sa.Column("index_document_id", sa.String(64), nullable=False),
        sa.Column("collection", sa.String(255), nullable=False),
        sa.Column("file_name", sa.String(255), nullable=False),
        sa.Column("status", sa.String(24), nullable=False),
        sa.Column("ingestion_profile", sa.String(64), nullable=False),
        sa.Column("expected_chunks", sa.Integer(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint("owner_id", "source_sha256", "collection", name="uq_document_owner_source"),
        sa.UniqueConstraint("collection", "index_document_id", name="uq_document_index"))
    op.create_index("ix_documents_owner_id", "documents", ["owner_id"])
    op.create_table("chats",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("owner_id", sa.String(256), sa.ForeignKey("users.id"), nullable=False),
        sa.Column("title", sa.String(120), nullable=False),
        sa.Column("pending_request_id", sa.String(36)),
        sa.Column("pending_until", sa.DateTime(timezone=True)),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False))
    op.create_index("ix_chats_owner_id", "chats", ["owner_id"])
    op.create_table("messages",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("chat_id", sa.String(36), sa.ForeignKey("chats.id", ondelete="CASCADE"), nullable=False),
        sa.Column("request_id", sa.String(36), nullable=False),
        sa.Column("role", sa.String(16), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("sources", sa.JSON(), nullable=False),
        sa.Column("status", sa.String(16), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint("chat_id", "request_id", "role", name="uq_message_turn_role"))
    op.create_index("ix_messages_chat_id", "messages", ["chat_id"])
    op.create_table("ingestion_jobs",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("owner_id", sa.String(256), sa.ForeignKey("users.id"), nullable=False),
        sa.Column("document_id", sa.String(36), sa.ForeignKey("documents.id"), nullable=False),
        sa.Column("index_document_id", sa.String(64), nullable=False),
        sa.Column("pdf_path", sa.Text(), nullable=False),
        sa.Column("extractor", sa.String(16), nullable=False),
        sa.Column("extraction_profile", sa.String(64), nullable=False),
        sa.Column("ingestion_profile", sa.String(64), nullable=False),
        sa.Column("force", sa.Boolean(), nullable=False),
        sa.Column("status", sa.String(24), nullable=False),
        sa.Column("stage", sa.String(32), nullable=False),
        sa.Column("progress", sa.Integer(), nullable=False),
        sa.Column("attempts", sa.Integer(), nullable=False),
        sa.Column("message", sa.Text(), nullable=False),
        sa.Column("result", sa.JSON()),
        sa.Column("dispatched_at", sa.DateTime(timezone=True)),
        sa.Column("heartbeat_at", sa.DateTime(timezone=True)),
        sa.Column("available_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False))
    for column in ("owner_id", "document_id", "status"):
        op.create_index(f"ix_ingestion_jobs_{column}", "ingestion_jobs", [column])


def downgrade() -> None:
    """Remove application records only when an operator explicitly requests rollback."""
    for table in ("ingestion_jobs", "messages", "chats", "documents", "users"):
        op.drop_table(table)
